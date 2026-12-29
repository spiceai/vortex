// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::Stream;
use futures::StreamExt as _;
use futures::TryStreamExt as _;
use futures::stream;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::dtype::DType;
use vortex_array::stats::Stat;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::CompressionUpdate;
use vortex_btrblocks::CompressorSnapshot;
use vortex_btrblocks::StatefulCompressor;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;
use vortex_utils::parallelism::get_available_parallelism;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

/// Opaque per-chunk state update produced by a [`CompressorSnapshotPlugin`] and committed via
/// [`StatefulCompressorPlugin::commit`].
pub struct CompressorUpdate(Box<dyn Any + Send>);

impl fmt::Debug for CompressorUpdate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompressorUpdate").finish_non_exhaustive()
    }
}

impl CompressorUpdate {
    /// Wraps a plugin-specific state update.
    pub fn new<T: Send + 'static>(update: T) -> Self {
        Self(Box::new(update))
    }

    /// Downcasts a plugin-specific state update, returning an error on type mismatch.
    pub fn downcast<T: Send + 'static>(self) -> VortexResult<T> {
        self.0
            .downcast::<T>()
            .map(|update| *update)
            .map_err(|_| vortex_err!("compressor update type mismatch"))
    }
}

/// Immutable snapshot of a [`StatefulCompressorPlugin`] for compressing chunks concurrently.
pub trait CompressorSnapshotPlugin: Send + Sync + 'static {
    /// Recommended maximum number of chunks to compress against this snapshot before committing.
    fn max_chunks(&self) -> NonZeroUsize;

    /// Compresses the chunk at zero-based `offset` within this snapshot window.
    fn compress(
        &self,
        offset: usize,
        chunk: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressorUpdate)>;
}

/// A stateful per-column compressor supporting deterministic concurrent snapshots.
pub trait StatefulCompressorPlugin: Send + 'static {
    /// Freezes an immutable snapshot for compressing chunks concurrently.
    fn snapshot(&self) -> Arc<dyn CompressorSnapshotPlugin>;

    /// Commits updates produced by the latest [`Self::snapshot`] in contiguous offset order.
    fn commit(&mut self, updates: Vec<CompressorUpdate>) -> VortexResult<()>;
}

/// A boxed compressor function from arrays into compressed arrays.
///
/// Stateless plugins only implement [`Self::compress_chunk`]. Plugins that reuse compression
/// decisions across the chunks of a column can also implement [`Self::stateful`].
pub trait CompressorPlugin: Send + Sync + 'static {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef>;

    /// Creates a stateful compressor for a single column, if supported and enabled.
    ///
    /// Returning `None` compresses every chunk independently. A wrapper must forward this
    /// method to the compressor it wraps: inheriting the default silently drops its reuse.
    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        None
    }

    /// Compresses consecutive chunks of one column, returning one compressed chunk per input.
    ///
    /// The chunks are drawn from the same data, so a compressor may choose its encodings once
    /// and reuse them across the group. The default compresses each chunk on its own.
    ///
    /// A wrapper must forward this method to the compressor it wraps: inheriting the default
    /// silently drops whatever reuse the inner compressor does.
    fn compress_chunks(
        &self,
        chunks: &[ArrayRef],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<ArrayRef>> {
        chunks
            .iter()
            .map(|chunk| self.compress_chunk(chunk, ctx))
            .collect()
    }
}

impl CompressorPlugin for Arc<dyn CompressorPlugin> {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.as_ref().compress_chunk(chunk, ctx)
    }

    fn compress_chunks(
        &self,
        chunks: &[ArrayRef],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<ArrayRef>> {
        self.as_ref().compress_chunks(chunks, ctx)
    }

    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        self.as_ref().stateful()
    }
}

impl<F> CompressorPlugin for F
where
    F: Fn(&ArrayRef, &mut ExecutionCtx) -> VortexResult<ArrayRef> + Send + Sync + 'static,
{
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self(chunk, ctx)
    }
}

impl CompressorSnapshotPlugin for CompressorSnapshot {
    fn max_chunks(&self) -> NonZeroUsize {
        self.max_chunks()
    }

    fn compress(
        &self,
        offset: usize,
        chunk: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressorUpdate)> {
        let (output, update) = self.compress(offset, chunk, ctx)?;
        Ok((output, CompressorUpdate::new(update)))
    }
}

impl StatefulCompressorPlugin for StatefulCompressor {
    fn snapshot(&self) -> Arc<dyn CompressorSnapshotPlugin> {
        Arc::new(self.snapshot())
    }

    fn commit(&mut self, updates: Vec<CompressorUpdate>) -> VortexResult<()> {
        let updates = updates
            .into_iter()
            .map(CompressorUpdate::downcast::<CompressionUpdate>)
            .collect::<VortexResult<Vec<_>>>()?;
        self.commit(updates)
    }
}

impl CompressorPlugin for CascadingCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        self.stateful()
            .map(|stateful| Box::new(stateful) as Box<dyn StatefulCompressorPlugin>)
    }
}

impl CompressorPlugin for BtrBlocksCompressor {
    fn compress_chunk(&self, chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        self.compress(chunk, ctx)
    }

    fn stateful(&self) -> Option<Box<dyn StatefulCompressorPlugin>> {
        self.0
            .stateful()
            .map(|stateful| Box::new(stateful) as Box<dyn StatefulCompressorPlugin>)
    }

    /// Searches for encodings once for the whole group and applies them to every chunk.
    ///
    /// Choosing an encoding compresses a sample once per candidate, and a chunk of at most
    /// 1,024 rows is its own sample, so searching every small chunk costs several full
    /// compressions each. The search runs on the sample the compressor would draw from the
    /// group as one array, so each chunk is encoded as the unsplit group would have been. A
    /// search on the first chunk alone fits only that chunk: when it differs from the rest
    /// (incompressible rows ahead of JSON, say), the rest are encoded to suit it.
    fn compress_chunks(
        &self,
        chunks: &[ArrayRef],
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Vec<ArrayRef>> {
        let [first, ..] = chunks else {
            return Ok(Vec::new());
        };
        if chunks.len() == 1 {
            return Ok(vec![self.compress(first, ctx)?]);
        }
        let group = ChunkedArray::try_new(chunks.to_vec(), first.dtype().clone())?.into_array();
        let plan = self.plan_for(&group, ctx)?;
        chunks
            .iter()
            .map(|chunk| self.compress_with_plan(chunk, &plan, ctx))
            .collect()
    }
}

/// A layout writer that compresses chunks.
///
/// The strategy counts input bytes as pending during compression and compressed bytes as buffered
/// until the child writer takes the chunk. It records each chunk's compression ratio on the
/// [context's backpressure scope](LayoutWriterContext::backpressure) with
/// [`Backpressure::record_ratio`], so the scope can estimate the compressed size of pending input.
///
/// [`Backpressure::record_ratio`]: vortex_io::Backpressure::record_ratio
#[derive(Clone)]
pub struct CompressingStrategy {
    child: Arc<dyn LayoutStrategy>,
    compressor: Arc<dyn CompressorPlugin>,
    stats: Arc<[Stat]>,
    concurrency: usize,
    /// Consecutive chunks are compressed together until they hold this many rows; see
    /// [`Self::with_group_rows`].
    group_rows: usize,
    /// Whether to compress through [`CompressorPlugin::stateful`]; see [`Self::with_stateful`].
    stateful: bool,
}

impl CompressingStrategy {
    /// Create a new compressing layout strategy with the given child strategy and compressor.
    pub fn new<S: LayoutStrategy, C: CompressorPlugin>(child: S, compressor: C) -> Self {
        Self {
            child: Arc::new(child),
            compressor: Arc::new(compressor),
            stats: Stat::all().collect(),
            concurrency: get_available_parallelism().unwrap_or(1),
            group_rows: 0,
            stateful: true,
        }
    }

    /// Configures whether the strategy compresses each column through a stateful compressor
    /// from [`CompressorPlugin::stateful`], when the compressor offers one.
    ///
    /// Defaults to `true`. A stateful compressor reuses the decisions of earlier chunks of the
    /// column (and so does not group chunks; see [`Self::with_group_rows`]). Pass `false` to
    /// compress every chunk independently.
    pub fn with_stateful(mut self, stateful: bool) -> Self {
        self.stateful = stateful;
        self
    }

    /// Compress consecutive chunks together, through [`CompressorPlugin::compress_chunks`],
    /// until a group holds at least `rows` rows.
    ///
    /// A chunk that holds `rows` or more on its own is compressed alone, as without grouping.
    /// The default, 0, compresses every chunk alone.
    ///
    /// Only string and binary columns are grouped: those are the chunks a byte maximum splits
    /// (see `RepartitionStrategy::with_block_size_maximum`). Other chunks smaller than `rows`,
    /// such as the blocks of a wide fixed-size list, stay separate tasks that compress in
    /// parallel.
    pub fn with_group_rows(mut self, rows: usize) -> Self {
        self.group_rows = rows;
        self
    }

    /// Sets the number of chunks compressed concurrently.
    ///
    /// Values less than 1 are clamped to 1. Defaults to the number of available CPU cores.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// Override the set of statistics computed on each chunk before compression.
    /// Defaults to `Stat::all()`.
    pub fn with_stats(mut self, stats: &[Stat]) -> Self {
        self.stats = stats.into();
        self
    }
}

#[async_trait]
impl LayoutStrategy for CompressingStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let compressor = Arc::clone(&self.compressor);
        let stats = Arc::clone(&self.stats);
        let session = session.clone();
        let compute_session = session.clone();
        let backpressure = ctx.backpressure().clone();

        let handle = session.handle();

        if let Some(mut stateful) = self.stateful.then(|| self.compressor.stateful()).flatten() {
            let concurrency = self.concurrency;
            let compressed = try_stream! {
                let mut stream = stream;
                loop {
                    let snapshot = stateful.snapshot();
                    let limit = snapshot.max_chunks().get();
                    let mut updates = Vec::with_capacity(limit);
                    let mut jobs = stream
                        .by_ref()
                        .take(limit)
                        .enumerate()
                        .map(|(offset, chunk)| {
                            let snapshot = Arc::clone(&snapshot);
                            let stats = Arc::clone(&stats);
                            let session = compute_session.clone();
                            let backpressure = backpressure.clone();
                            let pending = chunk.as_ref().ok()
                                .map(|chunk| backpressure.reserve_pending(chunk.array().nbytes()));
                            handle.spawn_cpu(move || {
                                let (id, chunk, defined) = chunk?.into_parts();
                                let mut ctx = session.create_execution_ctx();
                                let size = compute_chunk_stats(&chunk, &stats, &mut ctx)?;
                                let (compressed, update) = snapshot.compress(offset, &chunk, &mut ctx)?;
                                backpressure.record_ratio(size, compressed.nbytes());
                                let buffered = backpressure.reserve_buffered(compressed.nbytes());
                                drop(pending);
                                let output = SequentialChunk::try_new(id, compressed, defined)?;
                                Ok::<_, vortex_error::VortexError>((output, update, buffered))
                            })
                        })
                        .buffered(concurrency);
                    while let Some(result) = jobs.next().await {
                        let (output, update, buffered) = result?;
                        updates.push(update);
                        drop(buffered);
                        yield output;
                    }
                    drop(jobs);
                    let yielded = updates.len();
                    if yielded == 0 {
                        break;
                    }
                    // Chunks of this window compressed against one snapshot; their updates are
                    // applied in chunk order so the output does not depend on scheduling.
                    stateful.commit(updates)?;
                    if yielded < limit {
                        break;
                    }
                }
            };
            return self
                .child
                .write_stream(
                    ctx,
                    segment_sink,
                    SequentialStreamAdapter::new(dtype, Box::pin(compressed)).sendable(),
                    eof,
                    &session,
                )
                .await;
        }

        if self.group_rows > 1 && matches!(dtype, DType::Utf8(_) | DType::Binary(_)) {
            let grouped = group_chunks(stream, self.group_rows, backpressure.clone())
                .map(move |group| {
                    let compressor = Arc::clone(&compressor);
                    let stats = Arc::clone(&stats);
                    let session = compute_session.clone();
                    let backpressure = backpressure.clone();
                    handle.spawn_cpu(move || {
                        let group = group?;
                        let mut ctx = session.create_execution_ctx();
                        let mut metadata = Vec::with_capacity(group.len());
                        let mut chunks = Vec::with_capacity(group.len());
                        for (chunk, pending) in group {
                            let (id, array, defined) = chunk.into_parts();
                            let size = compute_chunk_stats(&array, &stats, &mut ctx)?;
                            metadata.push((id, defined, size, pending));
                            chunks.push(array);
                        }
                        let compressed = compressor.compress_chunks(&chunks, &mut ctx)?;
                        vortex_ensure!(
                            compressed.len() == chunks.len(),
                            "compressor returned {} chunks for {} inputs",
                            compressed.len(),
                            chunks.len()
                        );
                        metadata
                            .into_iter()
                            .zip(compressed)
                            .map(|((id, defined, size, pending), array)| {
                                backpressure.record_ratio(size, array.nbytes());
                                let buffered = backpressure.reserve_buffered(array.nbytes());
                                drop(pending);
                                Ok((SequentialChunk::try_new(id, array, defined)?, buffered))
                            })
                            .collect::<VortexResult<Vec<_>>>()
                    })
                })
                .buffered(self.concurrency)
                .map_ok(|group| stream::iter(group.into_iter().map(|(chunk, _buffered)| Ok(chunk))))
                .try_flatten();

            return self
                .child
                .write_stream(
                    ctx,
                    segment_sink,
                    SequentialStreamAdapter::new(dtype, grouped).sendable(),
                    eof,
                    &session,
                )
                .await;
        }

        let stream = stream
            .map(move |chunk| {
                let compressor = Arc::clone(&compressor);
                let stats = Arc::clone(&stats);
                let session = compute_session.clone();
                let backpressure = backpressure.clone();

                // Count the input as uncompressed until its compressed output is counted.
                let input_reservation = chunk
                    .as_ref()
                    .ok()
                    .map(|chunk| backpressure.reserve_pending(chunk.array().nbytes()));

                handle.spawn_cpu(move || {
                    let (sequence_id, chunk, defined) = chunk?.into_parts();
                    let mut ctx = session.create_execution_ctx();
                    let uncompressed_size = compute_chunk_stats(&chunk, &stats, &mut ctx)?;
                    let compressed = compressor.compress_chunk(&chunk, &mut ctx)?;
                    let compressed_size = compressed.nbytes();
                    backpressure.record_ratio(uncompressed_size, compressed_size);

                    let output_reservation = backpressure.reserve_buffered(compressed_size);
                    drop(input_reservation);
                    Ok((sequence_id, compressed, defined, output_reservation))
                })
            })
            .buffered(self.concurrency)
            .map(|result: VortexResult<_>| {
                // The child counts the chunk when it takes it, so release the compressed bytes
                // here.
                result.and_then(|(sequence_id, compressed, defined, _output_reservation)| {
                    SequentialChunk::try_new(sequence_id, compressed, defined)
                })
            });

        self.child
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, stream).sendable(),
                eof,
                &session,
            )
            .await
    }
}

/// Computes the chunk statistics and returns the exact size used to measure compression.
pub(crate) fn compute_chunk_stats(
    chunk: &ArrayRef,
    stats: &[Stat],
    ctx: &mut ExecutionCtx,
) -> VortexResult<u64> {
    for &stat in stats {
        vortex_aggregates::compute_stat(chunk, stat, ctx)?;
    }
    if UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
        u64::try_from(uncompressed_size_in_bytes(chunk, ctx)?)
            .map_err(|e| vortex_err!("chunk size does not fit in u64: {e}"))
    } else {
        Ok(chunk.nbytes())
    }
}

type PendingChunk = (SequentialChunk, BackpressureReservation);

/// Groups consecutive chunks of `stream` that each hold fewer than `rows` rows, until a group
/// holds at least `rows` rows. A chunk of `rows` or more rows is always a group of its own, so
/// grouping never replays encodings onto a chunk large enough to search on its own. With `rows`
/// of 0 or 1 every chunk is its own group. An error ends the group in progress, which is
/// emitted first.
fn group_chunks(
    stream: SendableSequentialStream,
    rows: usize,
    backpressure: Backpressure,
) -> impl Stream<Item = VortexResult<Vec<PendingChunk>>> + Send {
    type Item = VortexResult<PendingChunk>;
    struct State {
        stream: SendableSequentialStream,
        group: Vec<PendingChunk>,
        backpressure: Backpressure,
        group_rows: usize,
        /// An item read past the end of the group that was emitted, to start the next one.
        carry: Option<Item>,
    }
    stream::unfold(
        State {
            stream,
            group: Vec::new(),
            backpressure,
            group_rows: 0,
            carry: None,
        },
        move |mut state| async move {
            loop {
                let next = match state.carry.take() {
                    Some(item) => Some(item),
                    None => state.stream.next().await.map(|result| {
                        result.map(|chunk| {
                            let pending =
                                state.backpressure.reserve_pending(chunk.array().nbytes());
                            (chunk, pending)
                        })
                    }),
                };
                match next {
                    Some(Ok((chunk, pending))) => {
                        if chunk.array().len() >= rows && !state.group.is_empty() {
                            state.carry = Some(Ok((chunk, pending)));
                            state.group_rows = 0;
                            return Some((Ok(std::mem::take(&mut state.group)), state));
                        }
                        state.group_rows += chunk.array().len();
                        state.group.push((chunk, pending));
                        if state.group_rows >= rows {
                            state.group_rows = 0;
                            return Some((Ok(std::mem::take(&mut state.group)), state));
                        }
                    }
                    Some(Err(err)) => {
                        if state.group.is_empty() {
                            return Some((Err(err), state));
                        }
                        state.carry = Some(Err(err));
                        state.group_rows = 0;
                        return Some((Ok(std::mem::take(&mut state.group)), state));
                    }
                    None if state.group.is_empty() => return None,
                    None => {
                        state.group_rows = 0;
                        return Some((Ok(std::mem::take(&mut state.group)), state));
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use futures::StreamExt;
    use futures::stream;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::ExecutionCtx;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_buffer::Buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_io::Backpressure;
    use vortex_io::runtime::single::block_on;
    use vortex_io::runtime::tokio::TokioRuntime;
    use vortex_io::session::RuntimeSessionExt;

    use crate::LayoutStrategy;
    use crate::LayoutWriterContext;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::compressed::CompressingStrategy;
    use crate::layouts::compressed::CompressorPlugin;
    use crate::layouts::compressed::group_chunks;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::sequence::SequentialChunk;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::test::new_session;

    const CHUNK_LEN: usize = 1024;

    fn constant_compressor(chunk: &ArrayRef, _ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        Ok(ConstantArray::new(7u64, chunk.len()).into_array())
    }

    #[test]
    fn compressing_records_the_ratio_and_releases_reservations() -> VortexResult<()> {
        let chunks = (0..4)
            .map(|_| Buffer::from_iter(0..CHUNK_LEN as u64).into_array())
            .collect::<Vec<_>>();
        let dtype = chunks[0].dtype().clone();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let backpressure = ctx.backpressure().clone();

        let strategy = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            constant_compressor,
        );
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = chunked.to_array_stream().sequenced(ptr);
        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx, segments, stream, eof, &session)
                .await
        })?;

        let input_bytes = (4 * CHUNK_LEN * size_of::<u64>()) as f64;
        assert!(backpressure.compression_ratio() > 0.0);
        assert!(backpressure.compression_ratio() < 64.0 / input_bytes);
        assert_eq!(backpressure.pending_bytes(), 0);
        assert_eq!(backpressure.buffered_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn compressing_completes_with_zero_concurrency() -> VortexResult<()> {
        let src = Buffer::from_iter(0..10u64).into_array();
        let ctx = LayoutWriterContext::new(ArrayContext::empty());
        let strategy = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            constant_compressor,
        )
        .with_concurrency(0);
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let stream = src.to_array_stream().sequenced(ptr);
        let session = new_session().with_handle(TokioRuntime::current());
        let layout = tokio::time::timeout(
            Duration::from_secs(5),
            strategy.write_stream(ctx, segments, stream, eof, &session),
        )
        .await
        .expect("compression write stalled")?;
        assert_eq!(layout.row_count(), 10);
        Ok(())
    }

    fn group_lengths(lengths: &[usize], rows: usize) -> Vec<Vec<usize>> {
        let chunks = lengths
            .iter()
            .map(|&len| PrimitiveArray::from_iter(0..len as i64).into_array())
            .collect::<Vec<_>>();
        let array = ChunkedArray::try_new(chunks, DType::Primitive(PType::I64, NonNullable))
            .vortex_expect("chunked")
            .into_array();
        let (ptr, _eof) = SequenceId::root().split();
        let stream = array.to_array_stream().sequenced(ptr);
        block_on(|_| async move {
            group_chunks(stream, rows, Backpressure::new())
                .map(|group| {
                    group
                        .vortex_expect("group")
                        .iter()
                        .map(|(chunk, _)| chunk.array().len())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .await
        })
    }

    #[test]
    fn small_chunks_group_until_the_row_count_and_large_chunks_stay_alone() {
        assert_eq!(
            group_lengths(&[100, 100, 9000, 50, 8000, 8192, 4096, 4096, 10], 8192),
            vec![
                vec![100, 100],
                vec![9000],
                vec![50, 8000],
                vec![8192],
                vec![4096, 4096],
                vec![10]
            ],
        );
    }

    #[test]
    fn without_a_row_count_every_chunk_is_its_own_group() {
        assert_eq!(
            group_lengths(&[100, 100, 9000], 0),
            vec![vec![100], vec![100], vec![9000]]
        );
    }

    #[test]
    fn an_error_ends_the_group_and_is_emitted_after_it() {
        let dtype = DType::Primitive(PType::I64, NonNullable);
        let (mut ptr, _eof) = SequenceId::root().split();
        let items: Vec<VortexResult<SequentialChunk>> = vec![
            Ok(SequentialChunk::fully_defined(
                ptr.advance(),
                PrimitiveArray::from_iter(0..10_i64).into_array(),
            )),
            Err(vortex_err!("read failed")),
            Ok(SequentialChunk::fully_defined(
                ptr.advance(),
                PrimitiveArray::from_iter(0..10_i64).into_array(),
            )),
        ];
        let stream = SequentialStreamAdapter::new(dtype, stream::iter(items)).sendable();
        let groups = block_on(|_| async move {
            group_chunks(stream, 8192, Backpressure::new())
                .map(|group| group.map(|g| g.len()).map_err(|e| e.to_string()))
                .collect::<Vec<_>>()
                .await
        });
        assert_eq!(groups.len(), 3, "{groups:?}");
        assert_eq!(groups[0], Ok(1));
        assert!(
            groups[1].as_ref().is_err_and(|e| e.contains("read failed")),
            "{groups:?}"
        );
        assert_eq!(groups[2], Ok(1));
    }

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// ~1.5 KB rows of hex digits of random words: no dictionary or symbol table built on
    /// them fits other data.
    fn hex_rows(rows: usize, seed: u64) -> ArrayRef {
        let mut state = seed;
        vortex_array::arrays::VarBinViewArray::from_iter_str((0..rows).map(|_| {
            (0..96)
                .map(|_| format!("{:016x}", next(&mut state)))
                .collect::<String>()
        }))
        .into_array()
    }

    /// ~1.5 KB JSON documents of repeated keys and words with varying numbers.
    fn documents(rows: usize, seed: u64) -> ArrayRef {
        const WORDS: [&str; 8] = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        ];
        let mut state = seed;
        vortex_array::arrays::VarBinViewArray::from_iter_str((0..rows).map(|i| {
            let mut s = format!("{{\"id\":{i},\"items\":[");
            while s.len() < 1_500 {
                let v = next(&mut state);
                s.push_str(&format!(
                    "{{\"k\":\"{}-{}\",\"n\":{},\"t\":\"{} {}\"}},",
                    WORDS[(v % 8) as usize],
                    (v >> 8) % 10_000,
                    (v >> 24) % 1_000_000,
                    WORDS[((v >> 44) % 8) as usize],
                    (v >> 50) % 97
                ));
            }
            s.push_str("]}");
            s
        }))
        .into_array()
    }

    /// A group whose first chunk is unlike the rest is encoded as the unsplit group would be:
    /// the schemes are chosen on a sample of the whole group, not on its first chunk. Here the
    /// first chunk alone picks FSST, and replaying that on the documents instead of the
    /// group's own choice leaves them larger and slower to filter.
    #[test]
    fn a_group_is_encoded_as_its_unsplit_data_would_be() -> VortexResult<()> {
        let mut ctx = crate::test::SESSION.create_execution_ctx();
        let mut chunks = vec![hex_rows(1024, 7)];
        chunks.extend((1..8).map(|i| documents(1024, i)));
        let compressor =
            vortex_btrblocks::BtrBlocksCompressorBuilder::from_session(&crate::test::SESSION)
                .unrestricted()
                .build();

        let unsplit =
            ChunkedArray::try_new(chunks.clone(), chunks[0].dtype().clone())?.into_array();
        let expected = compressor.compress(&unsplit, &mut ctx)?.encoding_id();
        // The premise: the first chunk on its own chooses differently.
        let (first, plan) = compressor.compress_recording(&chunks[0], &mut ctx)?;
        assert_ne!(first.encoding_id(), expected);
        assert_eq!(
            compressor
                .compress_with_plan(&chunks[1], &plan, &mut ctx)?
                .encoding_id(),
            first.encoding_id()
        );

        let grouped = compressor.compress_chunks(&chunks, &mut ctx)?;
        for (compressed, chunk) in grouped.iter().zip(&chunks) {
            assert_eq!(compressed.encoding_id(), expected);
            vortex_array::assert_arrays_eq!(compressed.clone(), chunk.clone(), &mut ctx);
        }
        Ok(())
    }

    /// The case `a_group_is_encoded_as_its_unsplit_data_would_be` guards, through a stateful
    /// compressor instead of grouping: incompressible rows ahead of JSON documents. The JSON
    /// chunks must not keep the encoding the first chunk chose when it fits them worse.
    #[test]
    fn a_stateful_column_does_not_keep_a_first_chunk_choice_that_fits_later_chunks_worse()
    -> VortexResult<()> {
        let mut ctx = crate::test::SESSION.create_execution_ctx();
        let mut chunks = vec![hex_rows(1024, 7)];
        chunks.extend((1..8).map(|i| documents(1024, i)));
        let compressor =
            vortex_btrblocks::BtrBlocksCompressorBuilder::from_session(&crate::test::SESSION)
                .unrestricted()
                .build();
        let mut column = compressor
            .0
            .stateful()
            .vortex_expect("plan reuse is on by default");
        for chunk in &chunks {
            let stateful = column.compress(chunk, &mut ctx)?;
            vortex_array::assert_arrays_eq!(stateful, chunk.clone(), &mut ctx);
            let fresh = compressor.compress(chunk, &mut ctx)?;
            assert!(
                stateful.nbytes() * 100 <= fresh.nbytes() * 105,
                "stateful {} ({}) vs fresh {} ({})",
                stateful.nbytes(),
                stateful.encoding_id(),
                fresh.nbytes(),
                fresh.encoding_id(),
            );
        }
        Ok(())
    }

    /// Passes chunks through uncompressed, recording how many it is handed at a time.
    #[derive(Clone, Default)]
    struct GroupSizes(Arc<parking_lot::Mutex<Vec<usize>>>);

    impl CompressorPlugin for GroupSizes {
        fn compress_chunk(&self, chunk: &ArrayRef, _: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
            self.0.lock().push(1);
            Ok(chunk.clone())
        }

        fn compress_chunks(
            &self,
            chunks: &[ArrayRef],
            _: &mut ExecutionCtx,
        ) -> VortexResult<Vec<ArrayRef>> {
            self.0.lock().push(chunks.len());
            Ok(chunks.to_vec())
        }
    }

    /// Writes `chunks` through a grouping compressor and returns the size of each group.
    fn group_sizes(chunks: Vec<ArrayRef>) -> VortexResult<Vec<usize>> {
        let sizes = GroupSizes::default();
        let strategy = CompressingStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            sizes.clone(),
        )
        .with_group_rows(8192);
        let dtype = chunks[0].dtype().clone();
        let (ptr, eof) = SequenceId::root().split();
        let stream = ChunkedArray::try_new(chunks, dtype)?
            .into_array()
            .to_array_stream()
            .sequenced(ptr);
        let segments = Arc::new(TestSegments::default());
        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    segments,
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;
        let sizes = sizes.0.lock().clone();
        Ok(sizes)
    }

    /// Small string chunks, the pieces a byte maximum splits a block into, are compressed as
    /// one group; small chunks of other types, such as the blocks of a wide fixed-size list,
    /// stay separate tasks so they compress in parallel.
    #[test]
    fn only_string_and_binary_chunks_are_grouped() -> VortexResult<()> {
        let strings = (0..8)
            .map(|i| {
                vortex_array::arrays::VarBinViewArray::from_iter_str(
                    (0..1024).map(|row| format!("{i}-{row}")),
                )
                .into_array()
            })
            .collect();
        assert_eq!(group_sizes(strings)?, vec![8]);

        let ints = (0..8)
            .map(|i| PrimitiveArray::from_iter((0..1024).map(|row| i * 1024 + row)).into_array())
            .collect();
        assert_eq!(group_sizes(ints)?, vec![1; 8]);
        Ok(())
    }
}
