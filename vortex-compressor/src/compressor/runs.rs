// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sharing the choice of a scheme between the dictionary runs of one column.
//!
//! A dictionary layout writes a column in runs, and the values of each run are one chunk. The
//! ratios of neighbouring runs of log text often differ by more than a
//! [`StatefulCompressor`](super::StatefulCompressor) lets a replay drift, while the same scheme
//! suits them all, and the children of the values depend on each run's values. So the runs share
//! only the scheme of the values themselves, and their children choose afresh in every run.

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;

use super::CascadingCompressor;
use super::reuse::NodePlan;

/// How far the ratio of a run may fall below that of the search it relies on. A much worse ratio
/// is where a scheme that no longer suits the values costs the most bytes.
const MAX_RATIO_LOSS: f64 = 1.0 / 3.0;

/// How many runs in a row rely on an earlier search if the options do not limit replays.
const DEFAULT_REPLAYS: usize = 8;

/// The scheme that a search chose for the values of a dictionary run, and the ratio it reached.
#[derive(Debug, Clone)]
pub struct RunChoice(Arc<NodePlan>);

/// Compresses the values of a column's dictionary runs; see
/// [`CascadingCompressor::run_compressor`].
#[derive(Debug, Clone)]
pub struct RunCompressor {
    /// Replays an earlier choice unless its ratio is much worse.
    compressor: Arc<CascadingCompressor>,
    /// How many runs in a row rely on an earlier search.
    replays: usize,
}

impl CascadingCompressor {
    /// Creates a compressor for the values of a column's dictionary runs, unless plan reuse was
    /// disabled with [`Self::with_plan_reuse(None)`](Self::with_plan_reuse) or its options have
    /// every chunk search.
    ///
    /// Of the plan reuse options, runs take the number of replays, 8 without a limit, and the
    /// ratio deviation where it is larger than the third that runs always allow.
    pub fn run_compressor(&self) -> Option<RunCompressor> {
        let options = self.plan_reuse?;
        let replays = options.challenge_after().unwrap_or(DEFAULT_REPLAYS);
        (replays > 0).then(|| RunCompressor {
            replays,
            compressor: Arc::new(
                self.clone().with_plan_reuse(Some(
                    options
                        .with_challenge_after(None)
                        .unless_much_worse(MAX_RATIO_LOSS),
                )),
            ),
        })
    }
}

impl RunCompressor {
    /// Returns `true` if the column's run number `run` is to search every scheme, for itself and
    /// for the runs after it. Run 0 is.
    pub fn is_due(&self, run: usize) -> bool {
        run.is_multiple_of(self.replays.saturating_add(1))
    }

    /// Compresses the values of a run with the scheme of `earlier`, the choice of an earlier run,
    /// or searches every scheme if there is none. Searches as well if the ratio is much worse than
    /// that of `earlier`, and keeps the smaller result.
    ///
    /// Returns the compressed values, and the run's own choice if it searched.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(
        &self,
        values: &ArrayRef,
        earlier: Option<&RunChoice>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, Option<RunChoice>)> {
        let plan = earlier.map(|choice| Arc::clone(&choice.0));
        let (compressed, recorded) = self.compressor.compress_into_node(values, plan, 0, ctx)?;
        let own = recorded
            .into_own_choice()
            .map(|choice| RunChoice(Arc::new(choice)));
        Ok((compressed, own))
    }
}
