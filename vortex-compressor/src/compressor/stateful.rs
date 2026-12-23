// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Stateful per-column compression with deterministic concurrent snapshots.
//!
//! Ported from upstream vortex-data/vortex#13439. Chunks of a window compress concurrently
//! against one immutable snapshot of the learned decisions, and their updates are committed in
//! chunk order, so the output depends only on the input and not on thread scheduling.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use vortex_array::ArrayRef;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;

use super::CascadingCompressor;
use super::reuse::NodeDecision;
use super::reuse::NodePlan;
use super::reuse::NodeRecorder;
use crate::scheme::CompressorContext;

/// Upper bound on chunks compressed against one snapshot, independent of worker count.
const MAX_SNAPSHOT_CHUNKS: usize = 16;

/// Monotonic instance ID generator so updates from one [`StatefulCompressor`] cannot be committed
/// to another.
static NEXT_COMPRESSOR_ID: AtomicU64 = AtomicU64::new(1);

/// A stateful compressor for a single independent sequence of chunks (such as one column).
///
/// Create a separate `StatefulCompressor` for each independent sequence of chunks. It owns its
/// compressor configuration and the decisions learned at every cascade node.
///
/// Call [`Self::compress`] for sequential compression, or [`Self::snapshot`] and [`Self::commit`]
/// to compress a window of chunks concurrently against one immutable snapshot and apply their
/// updates deterministically in input order.
#[derive(Debug)]
pub struct StatefulCompressor {
    /// Unique ID for validating that committed updates belong to this instance.
    id: u64,
    /// Fixed compressor configuration shared by this instance and its snapshots.
    compressor: Arc<CascadingCompressor>,
    /// Number of chunks committed so far.
    chunks_committed: u64,
    /// Last committed decision tree, if any chunk established one.
    plan: Option<Arc<NodePlan>>,
}

impl CascadingCompressor {
    /// Creates a compressor for an independent column, unless plan reuse was disabled with
    /// [`Self::with_plan_reuse(None)`](Self::with_plan_reuse).
    pub fn stateful(&self) -> Option<StatefulCompressor> {
        self.plan_reuse?;
        Some(StatefulCompressor {
            id: NEXT_COMPRESSOR_ID.fetch_add(1, Ordering::Relaxed),
            compressor: Arc::new(self.clone()),
            chunks_committed: 0,
            plan: None,
        })
    }

    /// Compresses `array` while recording decisions into an isolated root [`NodeRecorder`].
    pub(super) fn compress_into_node(
        &self,
        array: &ArrayRef,
        snapshot: Option<Arc<NodePlan>>,
        replays_offset: usize,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, NodePlan)> {
        let root = Arc::new(NodeRecorder::new_root(snapshot, replays_offset));
        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        let compressed = self.compress_canonical(
            compact,
            CompressorContext::new().with_node(Some(Arc::clone(&root))),
            exec_ctx,
        )?;
        let recorded = Arc::into_inner(root)
            .map(NodeRecorder::into_recorded)
            .unwrap_or_default();
        Ok((compressed, recorded))
    }
}

impl StatefulCompressor {
    /// Compresses the next chunk sequentially.
    ///
    /// A failed compression leaves the compressor unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(&mut self, array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let (output, recorded) =
            self.compressor
                .compress_into_node(array, self.plan.clone(), 0, ctx)?;
        self.apply([recorded]);
        Ok(output)
    }

    /// Freezes an immutable snapshot for compressing chunks concurrently.
    ///
    /// Compress chunks at offsets `0..n` (up to [`CompressorSnapshot::max_chunks`]) on any threads
    /// and pass the resulting [`CompressionUpdate`]s in offset order to [`Self::commit`].
    /// Dropping a snapshot or its updates without calling [`Self::commit`] leaves the compressor
    /// unchanged.
    pub fn snapshot(&self) -> CompressorSnapshot {
        CompressorSnapshot {
            compressor_id: self.id,
            compressor: Arc::clone(&self.compressor),
            plan: self.plan.clone(),
            base_chunk_index: self.chunks_committed,
            max_chunks: self.max_snapshot_chunks(),
        }
    }

    /// Applies updates produced by the latest [`Self::snapshot`] in contiguous offset order
    /// (`0..updates.len()`).
    ///
    /// # Errors
    ///
    /// Returns an error without mutating the compressor if any update came from a different
    /// compressor, came from a stale snapshot, or is out of contiguous `0..n` offset order.
    pub fn commit(
        &mut self,
        updates: impl IntoIterator<Item = CompressionUpdate>,
    ) -> VortexResult<()> {
        let updates: Vec<CompressionUpdate> = updates.into_iter().collect();
        for (expected_offset, update) in updates.iter().enumerate() {
            vortex_ensure!(
                update.compressor_id == self.id,
                "cannot commit update from a different stateful compressor"
            );
            vortex_ensure!(
                update.base_chunk_index == self.chunks_committed,
                "cannot commit update from a stale snapshot (expected chunk {}, got {})",
                self.chunks_committed,
                update.base_chunk_index,
            );
            vortex_ensure!(
                update.offset == expected_offset,
                "cannot commit out-of-order snapshot update (expected offset {}, got {})",
                expected_offset,
                update.offset,
            );
        }

        self.apply(updates.into_iter().map(|update| update.recorded));
        Ok(())
    }

    /// Number of chunks committed so far.
    pub fn chunks_committed(&self) -> u64 {
        self.chunks_committed
    }

    /// Applies committed recordings from one or more chunks in offset order.
    fn apply(&mut self, updates: impl IntoIterator<Item = NodePlan>) {
        for recorded in updates {
            self.chunks_committed = self.chunks_committed.saturating_add(1);
            match recorded.root_decision() {
                Some(NodeDecision::Scheme(_)) => {
                    if let Some(current) = &mut self.plan {
                        Arc::make_mut(current).merge(recorded, false);
                    } else {
                        self.plan = Some(Arc::new(recorded));
                    }
                }
                // A fresh search found nothing smaller than the canonical array: the winner was
                // challenged and nothing replaced it. Restart its replay count, or the next
                // windows stay one chunk wide (see `max_snapshot_chunks`) until a chunk records
                // a scheme, and a tail of such chunks compresses one at a time.
                Some(NodeDecision::Unchanged) => {
                    if let Some(current) = &mut self.plan {
                        Arc::make_mut(current).restart_replays();
                    }
                }
                None => {}
            }
        }
    }

    /// The recommended chunk limit for the next snapshot window: one chunk until a plan exists,
    /// then up to [`MAX_SNAPSHOT_CHUNKS`], ending the window at the chunk whose root is due to be
    /// challenged so the challenge's outcome is committed before the next window replays.
    fn max_snapshot_chunks(&self) -> NonZeroUsize {
        if self.chunks_committed == 0 {
            return NonZeroUsize::MIN;
        }
        let mut limit = MAX_SNAPSHOT_CHUNKS;
        if let Some(plan) = &self.plan
            && plan.root_scheme().is_some()
            && let Some(after) = self
                .compressor
                .plan_reuse()
                .and_then(|options| options.challenge_after())
            && after > 0
        {
            limit = limit.min(after.saturating_sub(plan.replays()).saturating_add(1));
        }
        NonZeroUsize::new(limit).unwrap_or(NonZeroUsize::MIN)
    }
}

/// Immutable snapshot of a [`StatefulCompressor`] for compressing chunks concurrently.
///
/// Clone and share across worker threads, compress chunks at deterministic offsets `0..n` via
/// [`Self::compress`], and pass the returned [`CompressionUpdate`]s in offset order to
/// [`StatefulCompressor::commit`].
#[derive(Debug, Clone)]
pub struct CompressorSnapshot {
    /// Owning compressor ID.
    compressor_id: u64,
    /// Fixed compressor configuration shared by this snapshot.
    compressor: Arc<CascadingCompressor>,
    /// Committed decision tree shared read-only by all chunks in this window.
    plan: Option<Arc<NodePlan>>,
    /// Committed chunk count when this snapshot was taken.
    base_chunk_index: u64,
    /// Recommended maximum number of chunks to compress against this snapshot.
    max_chunks: NonZeroUsize,
}

impl CompressorSnapshot {
    /// Recommended maximum number of chunks to compress against this snapshot before committing.
    pub fn max_chunks(&self) -> NonZeroUsize {
        self.max_chunks
    }

    /// Compresses the chunk at zero-based `offset` within this snapshot window.
    ///
    /// Returns the compressed array and an opaque [`CompressionUpdate`] to pass to
    /// [`StatefulCompressor::commit`] in offset order.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(
        &self,
        offset: usize,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressionUpdate)> {
        let (output, recorded) =
            self.compressor
                .compress_into_node(array, self.plan.clone(), offset, ctx)?;
        let update = CompressionUpdate {
            compressor_id: self.compressor_id,
            base_chunk_index: self.base_chunk_index,
            offset,
            recorded,
        };
        Ok((output, update))
    }
}

/// Opaque per-chunk update produced by [`CompressorSnapshot::compress`] and committed via
/// [`StatefulCompressor::commit`].
#[derive(Debug)]
pub struct CompressionUpdate {
    /// Owning compressor ID.
    compressor_id: u64,
    /// Committed chunk count when the originating snapshot was taken.
    base_chunk_index: u64,
    /// Zero-based chunk offset within the snapshot window.
    offset: usize,
    /// Recorded decisions for this chunk.
    recorded: NodePlan,
}
