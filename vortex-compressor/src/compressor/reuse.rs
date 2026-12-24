// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reusing scheme decisions across the chunks of one column.
//!
//! A port to 0.93 of upstream vortex-data/vortex#13439 (stacked on #13435): a stateful compressor
//! learns, at every cascade node, the scheme that last won there and the ratio it achieved. The
//! next chunk replays that scheme at the node instead of searching, and keeps the replay while its
//! ratio stays within a deviation of the baseline and the node has not replayed `challenge_after`
//! times in a row. Otherwise it searches afresh and keeps the smaller of the two outputs. Children
//! learn independently, so a drifting child is searched again while its parent keeps replaying.
//!
//! Upstream also keeps per-scheme state (trained FSST symbol tables) in the same tree. 0.93's
//! [`Scheme`](crate::scheme::Scheme) trait has no state API, so this port keeps decisions only.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::ROOT_SCHEME_ID;
use crate::scheme::SchemeId;

/// How the chunks of a column reuse earlier compression decisions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanReuseOptions {
    /// Allowed reciprocal ratio deviation in `[0.0, 1.0)`.
    max_ratio_deviation: f64,
    /// Number of replays before challenging with a fresh selection, or `None` to challenge only
    /// on ratio drift.
    challenge_after: Option<usize>,
    /// Whether a replay may exceed the baseline ratio by any factor.
    any_better_ratio: bool,
}

impl Default for PlanReuseOptions {
    fn default() -> Self {
        Self {
            max_ratio_deviation: 0.1,
            challenge_after: Some(8),
            any_better_ratio: false,
        }
    }
}

impl PlanReuseOptions {
    /// Creates options with default thresholds (`max_ratio_deviation = 0.1`,
    /// `challenge_after = Some(8)`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the largest allowed reciprocal ratio deviation between a replayed ratio and the
    /// baseline ratio, in `[0.0, 1.0)`.
    ///
    /// A replayed ratio is accepted when it lies within `[baseline * (1 - d), baseline / (1 - d)]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `deviation` is outside `[0.0, 1.0)`.
    pub fn with_max_ratio_deviation(mut self, deviation: f64) -> VortexResult<Self> {
        vortex_ensure!(
            (0.0..1.0).contains(&deviation),
            "max_ratio_deviation must be in [0, 1), got {deviation}"
        );
        self.max_ratio_deviation = deviation;
        Ok(self)
    }

    /// Sets how many consecutive replays a node makes before it is challenged by a fresh
    /// selection, or `None` to challenge only on ratio drift.
    pub fn with_challenge_after(mut self, replays: Option<usize>) -> Self {
        self.challenge_after = replays;
        self
    }

    /// These options with replays that keep a decision at any better ratio, and at a ratio down to
    /// `max_ratio_deviation` below the baseline.
    pub(crate) fn unless_much_worse(self, max_ratio_deviation: f64) -> Self {
        Self {
            max_ratio_deviation: self.max_ratio_deviation.max(max_ratio_deviation),
            any_better_ratio: true,
            ..self
        }
    }

    /// Whether a replay with `ratio` keeps a decision whose baseline ratio is `baseline`.
    pub(crate) fn keeps(&self, ratio: f64, baseline: f64) -> bool {
        (self.any_better_ratio && ratio >= baseline)
            || ratio_within(ratio, baseline, self.max_ratio_deviation)
    }

    /// The largest allowed reciprocal ratio deviation.
    pub fn max_ratio_deviation(&self) -> f64 {
        self.max_ratio_deviation
    }

    /// Replays before a fresh challenge, if bounded.
    pub fn challenge_after(&self) -> Option<usize> {
        self.challenge_after
    }
}

/// The decision recorded at one cascade node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeDecision {
    /// The node was encoded with this scheme.
    Scheme(SchemeId),
    /// No scheme beat the canonical array.
    Unchanged,
}

/// A recorded decision, its measured compression ratio, and baseline merge flags.
#[derive(Debug, Clone)]
pub(crate) struct Planned {
    /// Winning decision at this node.
    pub(crate) decision: NodeDecision,
    /// Compression ratio achieved by `decision`.
    pub(crate) ratio: f64,
    /// This node chose a replacement relative to its snapshot. Kept on each decision so later
    /// replacements in a window survive earlier changes to the same node.
    replanned: bool,
    /// If `true`, refresh the node's baseline ratio and reset its replay counter to zero.
    pub(crate) reset_baseline: bool,
}

/// A node in the learned decision tree.
#[derive(Debug, Clone, Default)]
pub(crate) struct NodePlan {
    /// Monotonic local generation incremented whenever a node replans.
    revision: u64,
    /// Most recently committed decision at this node.
    pub(crate) selected: Option<Planned>,
    /// Number of consecutive replays since the baseline at this node was set or challenged.
    replays: usize,
    /// Learned child plans keyed by `(owning scheme, child index)`.
    children: FxHashMap<(SchemeId, usize), Arc<NodePlan>>,
}

impl NodePlan {
    /// Returns the active decision at this node, if any.
    pub(crate) fn root_decision(&self) -> Option<NodeDecision> {
        self.selected.as_ref().map(|p| p.decision)
    }

    /// Returns the active winning scheme at this node, if any.
    pub(crate) fn root_scheme(&self) -> Option<SchemeId> {
        match self.root_decision()? {
            NodeDecision::Scheme(id) if id != ROOT_SCHEME_ID => Some(id),
            _ => None,
        }
    }

    /// Returns the number of replays since the last baseline update at this node.
    pub(crate) fn replays(&self) -> usize {
        self.replays
    }

    /// Restarts the replay count at this node after a challenge that kept its decision.
    pub(crate) fn restart_replays(&mut self) {
        self.replays = 0;
    }

    /// This node's own decision for later chunks, without its children's. `None` if the node
    /// replayed an earlier decision, or needed none.
    pub(crate) fn into_own_choice(self) -> Option<Self> {
        let selected = self.selected?;
        let chosen = selected.reset_baseline || selected.decision == NodeDecision::Unchanged;
        chosen.then(|| Self {
            selected: Some(selected),
            ..Self::default()
        })
    }

    /// Merges a recorded subtree into this committed plan, in chunk order.
    pub(crate) fn merge(&mut self, incoming: Self, parent_replanned: bool) {
        let Some(selected) = incoming.selected else {
            return;
        };
        // Only replays can be stale. Apply independent replacements in chunk order.
        let replaced = parent_replanned || selected.replanned;
        if !replaced && incoming.revision < self.revision {
            return;
        }
        let is_replan = replaced
            || incoming.revision != self.revision
            || self.root_decision() != Some(selected.decision);

        if is_replan {
            self.revision = incoming.revision.max(self.revision.saturating_add(1));
            self.selected = Some(selected);
            self.replays = 0;
        } else if selected.reset_baseline {
            if let Some(current) = &mut self.selected {
                current.ratio = selected.ratio;
            }
            self.replays = 0;
        } else if self.root_scheme().is_some() {
            self.replays = self.replays.saturating_add(1);
        }

        for (key, child) in incoming.children {
            if let Some(previous) = self.children.get_mut(&key) {
                Arc::make_mut(previous).merge(Arc::unwrap_or_clone(child), is_replan);
            } else {
                self.children.insert(key, child);
            }
        }
    }
}

/// Returns `true` if `ratio` lies within `[baseline * (1 - d), baseline / (1 - d)]`.
fn ratio_within(ratio: f64, baseline: f64, max_deviation: f64) -> bool {
    let keep = 1.0 - max_deviation;
    ratio >= baseline * keep && ratio * keep <= baseline
}

/// Read-only view of committed history at one cascade node.
#[derive(Debug, Clone)]
pub(crate) struct NodeHistory {
    /// Committed plan snapshot at this node, if any.
    snapshot: Option<Arc<NodePlan>>,
    /// Offset within a concurrent window, so `replays()` advances per chunk.
    replays_offset: usize,
}

impl NodeHistory {
    /// Returns the scheme that last won at this cascade node, if any.
    pub(crate) fn last_winner(&self) -> Option<SchemeId> {
        self.snapshot.as_deref()?.root_scheme()
    }

    /// Returns the baseline compression ratio recorded at this node, if any.
    pub(crate) fn baseline_ratio(&self) -> Option<f64> {
        self.snapshot.as_deref()?.selected.as_ref().map(|p| p.ratio)
    }

    /// Returns the number of replays since the last baseline update at this node.
    pub(crate) fn replays(&self) -> usize {
        self.snapshot
            .as_deref()
            .filter(|node| node.root_scheme().is_some())
            .map_or(0, |node| node.replays.saturating_add(self.replays_offset))
    }

    /// Returns `true` if `options` keep the recorded decision for a replay with `ratio`, and
    /// `false` when no baseline ratio has been recorded yet.
    pub(crate) fn keeps(&self, ratio: f64, options: &PlanReuseOptions) -> bool {
        self.baseline_ratio()
            .is_some_and(|baseline| options.keeps(ratio, baseline))
    }
}

/// Mutable tentative recording attached to a [`NodeRecorder`].
#[derive(Debug, Default)]
struct NodeRecording {
    /// Explicitly accepted decision at this node.
    explicit: Option<NodePlan>,
    /// Child recorders created while descending into structural containers or scheme children.
    children: FxHashMap<(SchemeId, usize), Arc<NodeRecorder>>,
}

/// Recording handle for one cascade position during one chunk compression.
#[derive(Debug)]
pub(crate) struct NodeRecorder {
    /// Committed plan snapshot at this position, if any.
    replay: Option<Arc<NodePlan>>,
    /// Window offset for deterministic `replays()` during concurrent windows.
    replays_offset: usize,
    /// Recorded winner or structural children.
    recorded: Mutex<NodeRecording>,
}

impl NodeRecorder {
    /// Creates a root recorder for one chunk compression.
    pub(crate) fn new_root(replay: Option<Arc<NodePlan>>, replays_offset: usize) -> Self {
        Self {
            replay,
            replays_offset,
            recorded: Mutex::default(),
        }
    }

    /// Creates an isolated recorder for a single candidate attempt at this position.
    pub(crate) fn for_attempt(&self) -> Arc<Self> {
        Arc::new(Self {
            replay: self.replay.clone(),
            replays_offset: self.replays_offset,
            recorded: Mutex::default(),
        })
    }

    /// Returns a read-only [`NodeHistory`].
    pub(crate) fn history(&self) -> NodeHistory {
        NodeHistory {
            snapshot: self.replay.clone(),
            replays_offset: self.replays_offset,
        }
    }

    /// Descends into child `(scheme, index)`, attaching a child recorder to `self`.
    pub(crate) fn child(&self, scheme: SchemeId, index: usize) -> Arc<Self> {
        let replay = self
            .replay
            .as_ref()
            .and_then(|node| node.children.get(&(scheme, index)))
            .cloned();
        let child = Arc::new(Self {
            replay,
            replays_offset: self.replays_offset,
            recorded: Mutex::default(),
        });
        self.recorded
            .lock()
            .children
            .insert((scheme, index), Arc::clone(&child));
        child
    }

    /// Records the decision accepted at this node.
    pub(crate) fn set_explicit(&self, plan: NodePlan) {
        self.recorded.lock().explicit = Some(plan);
    }

    /// Consumes an isolated attempt recorder and builds its [`NodePlan`].
    pub(crate) fn into_attempt_recorded(
        self,
        decision: NodeDecision,
        ratio: f64,
        reset_baseline: bool,
        replanned: bool,
    ) -> NodePlan {
        let recording = self.recorded.into_inner();
        let mut plan = NodePlan::default();
        if let NodeDecision::Scheme(id) = decision {
            for ((owner, index), child) in recording.children {
                if owner != id {
                    continue;
                }
                if let Some(child) = Arc::into_inner(child) {
                    let child = child.into_recorded();
                    if child.selected.is_some() {
                        plan.children.insert((owner, index), Arc::new(child));
                    }
                }
            }
        }

        let previous_revision = self.replay.as_ref().map_or(0, |node| node.revision);
        plan.revision = previous_revision.saturating_add(u64::from(replanned));
        plan.selected = Some(Planned {
            decision,
            ratio,
            replanned,
            reset_baseline,
        });
        plan
    }

    /// Consumes this recorder after traversal completes.
    pub(crate) fn into_recorded(self) -> NodePlan {
        let recording = self.recorded.into_inner();
        // A node can both choose a scheme and hold structural children of its own: an
        // extension array is compressed through a scheme and through its storage, and the
        // smaller wins. Keep both, so the storage replays too.
        let (mut plan, explicit) = match recording.explicit {
            Some(explicit) => (explicit, true),
            None => (NodePlan::default(), false),
        };
        for ((owner, index), child) in recording.children {
            if owner != ROOT_SCHEME_ID {
                continue;
            }
            if let Some(child) = Arc::into_inner(child) {
                let child = child.into_recorded();
                if child.selected.is_some() {
                    plan.children.insert((owner, index), Arc::new(child));
                }
            }
        }
        if explicit {
            return plan;
        }
        if plan.children.is_empty() {
            return NodePlan::default();
        }

        plan.revision = self.replay.as_ref().map_or(0, |node| node.revision);
        plan.selected = Some(Planned {
            decision: NodeDecision::Scheme(ROOT_SCHEME_ID),
            ratio: 1.0,
            // A structural node never chooses a scheme. Each field's revision rejects its own
            // stale replays without invalidating sibling updates.
            replanned: false,
            reset_baseline: false,
        });
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: SchemeId = SchemeId { name: "test.a" };
    const B: SchemeId = SchemeId { name: "test.b" };

    fn decided(decision: NodeDecision, ratio: f64, replanned: bool) -> NodePlan {
        let recorder = NodeRecorder::new_root(None, 0);
        recorder.into_attempt_recorded(decision, ratio, replanned, replanned)
    }

    #[test]
    fn ratio_within_is_reciprocal() {
        assert!(ratio_within(2.0, 2.0, 0.1));
        assert!(ratio_within(1.8, 2.0, 0.1));
        assert!(!ratio_within(1.79, 2.0, 0.1));
        // 2.0 / 0.9 = 2.222…
        assert!(ratio_within(2.22, 2.0, 0.1));
        assert!(!ratio_within(2.23, 2.0, 0.1));
    }

    #[test]
    fn a_replay_counts_and_a_replan_resets() {
        let mut plan = decided(NodeDecision::Scheme(A), 2.0, true);
        let snapshot = Arc::new(plan.clone());
        for _ in 0..3 {
            let replay = NodeRecorder::new_root(Some(Arc::clone(&snapshot)), 0)
                .into_attempt_recorded(NodeDecision::Scheme(A), 1.9, false, false);
            plan.merge(replay, false);
        }
        assert_eq!(plan.replays(), 3);
        assert_eq!(plan.root_scheme(), Some(A));

        let replan = NodeRecorder::new_root(Some(Arc::new(plan.clone())), 0).into_attempt_recorded(
            NodeDecision::Scheme(B),
            3.0,
            true,
            true,
        );
        plan.merge(replan, false);
        assert_eq!(plan.replays(), 0);
        assert_eq!(plan.root_scheme(), Some(B));
        assert_eq!(plan.selected.as_ref().map(|p| p.ratio), Some(3.0));
    }

    #[test]
    fn a_stale_replay_after_a_replan_in_the_same_window_is_dropped() {
        let base = Arc::new(decided(NodeDecision::Scheme(A), 2.0, true));
        let mut plan = (*base).clone();
        // Both updates were made against `base`: the first replans, the second replays A.
        let replan = NodeRecorder::new_root(Some(Arc::clone(&base)), 0).into_attempt_recorded(
            NodeDecision::Scheme(B),
            3.0,
            true,
            true,
        );
        let stale = NodeRecorder::new_root(Some(Arc::clone(&base)), 1).into_attempt_recorded(
            NodeDecision::Scheme(A),
            2.0,
            false,
            false,
        );
        plan.merge(replan, false);
        plan.merge(stale, false);
        assert_eq!(plan.root_scheme(), Some(B));
        assert_eq!(plan.replays(), 0);
    }
}
