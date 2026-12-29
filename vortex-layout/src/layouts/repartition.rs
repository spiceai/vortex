// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures::StreamExt as _;
use futures::pin_mut;
use smallvec::SmallVec;
use smallvec::smallvec;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::definedness::Definedness;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::dtype::DType;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_session::VortexSession;

use crate::LayoutRef;
use crate::LayoutStrategy;
use crate::LayoutWriterContext;
use crate::segments::SegmentSinkRef;
use crate::sequence::SendableSequentialStream;
use crate::sequence::SequencePointer;
use crate::sequence::SequentialChunk;
use crate::sequence::SequentialStreamAdapter;
use crate::sequence::SequentialStreamExt;

#[derive(Clone)]
pub struct RepartitionWriterOptions {
    /// The minimum uncompressed size in bytes for a block.
    pub block_size_minimum: u64,
    /// The multiple of the number of rows in each block.
    pub block_len_multiple: usize,
    /// Optional target uncompressed size in bytes for a block.
    ///
    /// The repartition writer attempts to produce partitions with this uncompressed size. This is
    /// only a best effort attempt: the partitions may be arbitrarily larger or smaller. Reasons for
    /// this include:
    ///
    /// 1. The size of one element may not perfectly divide the target size, resulting in blocks
    ///    that are either too large or too small.
    ///
    /// 2. Variable length types are expensive to pack due to the need to read each element length.
    ///
    /// 3. View types are expensive to pack due to each view sharing an arbitrary slice of data.
    pub block_size_target: Option<u64>,
    pub canonicalize: bool,
}

impl RepartitionWriterOptions {
    /// Compute the effective block length for a given [`DType`].
    ///
    /// For fixed-width types where [`DType::element_size`] is known and large enough that
    /// `element_size * block_len_multiple` would exceed `block_size_target`, this reduces the
    /// block length so each block stays close to the target byte size.
    fn effective_block_len(&self, dtype: &DType) -> usize {
        let Some(block_size_target) = self.block_size_target else {
            return self.block_len_multiple;
        };
        match dtype.element_size() {
            Some(elem_size) if elem_size > 0 => {
                // `div_ceil` ensures we overshoot the block_size_target; therefore preventing
                // `write_stream` from combining adjacent 0.9 MiB chunks into one 1.8 MiB chunk.
                let max_rows = usize::try_from(block_size_target.div_ceil(elem_size as u64))
                    .unwrap_or(usize::MAX);
                self.block_len_multiple.min(max_rows).max(1)
            }
            _ => self.block_len_multiple,
        }
    }
}

/// Repartition a stream of arrays into blocks.
///
/// Each emitted block (except the last) is at least `block_size_minimum` bytes and contains a
/// multiple of `block_len_multiple` rows.
///
/// The strategy reserves the blocks that it holds as uncompressed bytes, because a repartition
/// comes before compression in the default strategy. It counts them in a new child of its
/// [backpressure](LayoutWriterContext::backpressure) scope, which it also gives to its child strategy. So
/// the blocks that it holds use the compression ratio that the strategies below it measure. It
/// releases the reservation of an emitted block after the child takes the block.
#[derive(Clone)]
pub struct RepartitionStrategy {
    child: Arc<dyn LayoutStrategy>,
    options: RepartitionWriterOptions,
    block_size_maximum: Option<u64>,
}

impl RepartitionStrategy {
    pub fn new<S: LayoutStrategy>(child: S, options: RepartitionWriterOptions) -> Self {
        Self {
            child: Arc::new(child),
            options,
            block_size_maximum: None,
        }
    }

    /// Split a canonical string or binary chunk whose rows reference more than `maximum`
    /// bytes into blocks of at most about `maximum` bytes.
    ///
    /// [`RepartitionWriterOptions::block_size_target`] sizes blocks of fixed-width types by
    /// their element size; a variable-width type has none, so a block of a wide string column
    /// holds `block_len_multiple` rows whatever their width, and a reader that wants one row
    /// reads all of them. A split block holds a power-of-two number of rows, which divides
    /// any power-of-two `block_len_multiple`, so its boundaries line up with the blocks of
    /// every other column. Chunks at or under `maximum` are repartitioned as without it.
    pub fn with_block_size_maximum(mut self, maximum: Option<u64>) -> Self {
        self.block_size_maximum = maximum;
        self
    }
}

/// The row ranges that split `chunk` into blocks each referencing at most `maximum` bytes, or
/// `None` when `chunk` needs no split.
///
/// `chunk` is cut into blocks of `max_rows`, and a block over `maximum` is halved, repeatedly,
/// until each piece fits or holds one row. A block's average row width does not bound its parts:
/// wide rows clustered at one end of it would leave that part over `maximum`. Each piece starts
/// at a multiple of its power-of-two length within its block, so pieces line up with the blocks
/// of other columns wherever their splits agree.
///
/// Only a canonical [`VarBinView`] chunk is measured, by the bytes its rows reference (each
/// view plus the bytes it points at), not by its buffers: rows sliced from a larger array share
/// that array's buffers.
fn split_ranges(chunk: &ArrayRef, maximum: u64, max_rows: usize) -> Option<Vec<Range<usize>>> {
    let views = chunk.as_opt::<VarBinView>()?;
    let len = chunk.len();
    if len <= 1 {
        return None;
    }
    let view_bytes = size_of::<BinaryView>() as u64;
    // `prefix[i]` is the bytes rows `0..i` reference.
    let mut prefix = Vec::with_capacity(len + 1);
    prefix.push(0_u64);
    let mut total = 0_u64;
    for view in views.views().iter() {
        total += u64::from(view.len()) + view_bytes;
        prefix.push(total);
    }
    if total <= maximum {
        return None;
    }

    let mut ranges = Vec::new();
    let mut pending = Vec::new();
    let block = max_rows.max(1);
    for start in (0..len).step_by(block) {
        pending.push(start..(start + block).min(len));
        while let Some(range) = pending.pop() {
            if range.len() <= 1 || prefix[range.end] - prefix[range.start] <= maximum {
                ranges.push(range);
                continue;
            }
            // The first half is a power of two, so the second starts at a multiple of it.
            let mid = range.start + range.len().next_power_of_two() / 2;
            pending.push(mid..range.end);
            pending.push(range.start..mid);
        }
    }
    (ranges.len() > 1).then_some(ranges)
}

/// `block` as it is, or its pieces from [`split_ranges`] when it is over `maximum`. Coalescing
/// merges blocks that are each under the maximum into one that need not be.
fn under_maximum(
    block: ArrayRef,
    defined: Definedness,
    maximum: Option<u64>,
    max_rows: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<SmallVec<[(ArrayRef, Definedness); 1]>> {
    match maximum.and_then(|maximum| split_ranges(&block, maximum, max_rows)) {
        Some(ranges) => ranges
            .into_iter()
            .map(|range| {
                let piece_defined = defined.slice(range.clone());
                Ok((split_piece(&block, range, ctx)?, piece_defined))
            })
            .collect(),
        None => Ok(smallvec![(block, defined)]),
    }
}

/// Rows `range` of the [`VarBinView`] `block`, holding only the bytes those rows reference.
///
/// A slice shares its parent's data buffers, and a buffer is written whole, so a piece passed
/// on as a slice would store every other piece's bytes too unless the compressor compacts it.
/// Compaction slices a buffer the piece uses contiguously, so this rarely copies.
fn split_piece(
    block: &ArrayRef,
    range: Range<usize>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let piece = block.slice(range)?.execute::<VarBinViewArray>(ctx)?;
    Ok(piece.compact_with_threshold(1.0, ctx)?.into_array())
}

#[async_trait]
impl LayoutStrategy for RepartitionStrategy {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        segment_sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        // TODO(os): spawn stream below like:
        // canon_stream = stream.map(async {to_canonical}).map(spawn).buffered(parallelism)
        let dtype = stream.dtype().clone();
        let stream = if self.options.canonicalize {
            let canonicalize_session = session.clone();
            SequentialStreamAdapter::new(
                dtype.clone(),
                stream.map(move |chunk| {
                    let (sequence_id, chunk, defined) = chunk?.into_parts();
                    let mut ctx = canonicalize_session.create_execution_ctx();
                    let canonical = chunk.execute::<Canonical>(&mut ctx)?.into_array();
                    SequentialChunk::try_new(sequence_id, canonical, defined)
                }),
            )
            .sendable()
        } else {
            stream
        };

        let dtype_clone = dtype.clone();
        let options = self.options.clone();

        // For fixed-width types with large per-element sizes, reduce the block_len_multiple
        // so that each block targets block_size_target bytes rather than producing oversized
        // segments.
        let block_len = options.effective_block_len(&dtype);
        let block_size_minimum = options.block_size_minimum;
        let block_size_maximum = self.block_size_maximum;
        let repartition_session = session.clone();
        let ctx = ctx.with_child_scope();
        let backpressure = ctx.backpressure().clone();

        let repartitioned_stream = try_stream! {
            let canonical_stream = stream.peekable();
            pin_mut!(canonical_stream);

            let mut ctx = repartition_session.create_execution_ctx();
            let mut chunks = ChunksBuffer::new(block_size_minimum, block_len, backpressure);
            while let Some(chunk) = canonical_stream.as_mut().next().await {
                let (sequence_id, chunk, defined) = chunk?.into_parts();
                let mut sequence_pointer = sequence_id.descend();
                if let Some(ranges) = block_size_maximum
                    .and_then(|maximum| split_ranges(&chunk, maximum, block_len))
                {
                    // Pending rows precede the split chunk, even when they fill a partial block.
                    let (pending, reservations) = chunks.take_all();
                    if !pending.is_empty() {
                        let (arrays, masks): (Vec<_>, Vec<_>) = pending.into_iter().unzip();
                        let pending = ChunkedArray::try_new(arrays, dtype_clone.clone())?;
                        let pending = pending.into_array().execute::<Canonical>(&mut ctx)?.into_array();
                        let masks = Definedness::concat(masks.iter())?;
                        for (block, mask) in under_maximum(pending, masks, block_size_maximum, block_len, &mut ctx)? {
                            yield SequentialChunk::try_new(sequence_pointer.advance(), block, mask)?;
                        }
                    }
                    drop(reservations);
                    let reservation = chunks.backpressure.reserve_pending(exact_size(&chunk, &mut ctx)?);
                    for range in ranges {
                        let mask = defined.slice(range.clone());
                        let piece = split_piece(&chunk, range, &mut ctx)?;
                        yield SequentialChunk::try_new(sequence_pointer.advance(), piece, mask)?;
                    }
                    drop(reservation);
                    continue;
                }
                let mut offset = 0;
                while offset < chunk.len() {
                    let end = (offset + block_len).min(chunk.len());
                    let sliced = chunk.slice(offset..end)?;
                    chunks.push_back(sliced, defined.slice(offset..end), &mut ctx)?;
                    offset = end;

                    if chunks.have_enough() {
                        let (output, reservations) = chunks.collect_exact_blocks(&mut ctx)?;
                        let (output_chunks, output_defined): (Vec<_>, Vec<_>) =
                            output.into_iter().unzip();
                        assert!(!output_chunks.is_empty());
                        let chunked =
                            ChunkedArray::try_new(output_chunks, dtype_clone.clone())?;
                        if !chunked.is_empty() {
                            let canonical = chunked.into_array().execute::<Canonical>(&mut ctx)?.into_array();
                            let defined = Definedness::concat(output_defined.iter())?;
                            for (block, mask) in under_maximum(canonical, defined, block_size_maximum, block_len, &mut ctx)? {
                                yield SequentialChunk::try_new(sequence_pointer.advance(), block, mask)?;
                            }
                        }

                        // The stream resumes when the child asks for the next block, so the
                        // child counts the emitted block before these reservations release it.
                        drop(reservations);
                    }
                }
                if canonical_stream.as_mut().peek().await.is_none() {
                    let (output, reservations) = chunks.take_all();
                    let (output_chunks, flush_defined): (Vec<_>, Vec<_>) = output.into_iter().unzip();
                    let to_flush = ChunkedArray::try_new(output_chunks, dtype_clone.clone())?;
                    if !to_flush.is_empty() {
                        let canonical = to_flush.into_array().execute::<Canonical>(&mut ctx)?.into_array();
                        let defined = Definedness::concat(flush_defined.iter())?;
                        for (block, mask) in under_maximum(canonical, defined, block_size_maximum, block_len, &mut ctx)? {
                            yield SequentialChunk::try_new(sequence_pointer.advance(), block, mask)?;
                        }
                    }

                    drop(reservations);
                }
            }
        };

        self.child
            .write_stream(
                ctx,
                segment_sink,
                SequentialStreamAdapter::new(dtype, repartitioned_stream).sendable(),
                eof,
                session,
            )
            .await
    }
}

/// Whole blocks removed from [`ChunksBuffer`], paired with their byte reservations.
type ExactBlocks = (Vec<(ArrayRef, Definedness)>, Vec<BackpressureReservation>);

/// Buffers blocks until they hold enough rows and bytes to emit.
///
/// Bytes are the exact uncompressed size of each block, not the buffers it holds: a view array
/// read from Arrow points into whole decompressed pages, which `nbytes()` would count in full.
struct ChunksBuffer {
    /// Each entry stores the chunk, the definedness on its rows, and a reservation of the size
    /// snapshot taken at push time.
    /// This avoids accounting mismatches when interior-mutable arrays (e.g. `SharedArray`)
    /// change their reported size after being pushed.
    data: VecDeque<(ArrayRef, Definedness, BackpressureReservation)>,
    row_count: usize,
    nbytes: u64,
    block_size_minimum: u64,
    block_len_multiple: usize,
    backpressure: Backpressure,
}

impl ChunksBuffer {
    fn new(block_size_minimum: u64, block_len_multiple: usize, backpressure: Backpressure) -> Self {
        Self {
            data: Default::default(),
            row_count: 0,
            nbytes: 0,
            block_size_minimum,
            block_len_multiple,
            backpressure,
        }
    }

    fn have_enough(&self) -> bool {
        self.nbytes >= self.block_size_minimum && self.row_count >= self.block_len_multiple
    }

    /// Removes the leading whole blocks, and returns them with the reservations of their bytes.
    ///
    /// A chunk that is split counts in full in the returned reservations, and its remainder gets
    /// a new reservation. So the bytes are counted twice until the caller drops the returned
    /// reservations, but they are never not counted.
    fn collect_exact_blocks(&mut self, ctx: &mut ExecutionCtx) -> VortexResult<ExactBlocks> {
        let nblocks = self.row_count / self.block_len_multiple;
        let mut res = Vec::with_capacity(self.data.len());
        let mut reservations = Vec::with_capacity(self.data.len());
        let mut remaining = nblocks * self.block_len_multiple;
        while remaining > 0 {
            let (chunk, defined, reservation) = self
                .pop_front()
                .vortex_expect("must have at least one chunk");
            reservations.push(reservation);
            let len = chunk.len();

            if len > remaining {
                let left = chunk.slice(0..remaining)?;
                let right = chunk.slice(remaining..len)?;
                self.push_front(right, defined.slice(remaining..len), ctx)?;
                res.push((left, defined.slice(0..remaining)));
                remaining = 0;
            } else {
                res.push((chunk, defined));
                remaining -= len;
            }
        }
        Ok((res, reservations))
    }

    fn push_back(
        &mut self,
        chunk: ArrayRef,
        defined: Definedness,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let nb = exact_size(&chunk, ctx)?;
        self.row_count += chunk.len();
        self.nbytes += nb;
        self.data
            .push_back((chunk, defined, self.backpressure.reserve_pending(nb)));
        Ok(())
    }

    fn push_front(
        &mut self,
        chunk: ArrayRef,
        defined: Definedness,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        let nb = exact_size(&chunk, ctx)?;
        self.row_count += chunk.len();
        self.nbytes += nb;
        self.data
            .push_front((chunk, defined, self.backpressure.reserve_pending(nb)));
        Ok(())
    }

    /// Drains even a partial block, keeping its byte reservations until the child takes it.
    fn take_all(&mut self) -> ExactBlocks {
        self.row_count = 0;
        self.nbytes = 0;
        self.data
            .drain(..)
            .map(|(array, defined, reservation)| ((array, defined), reservation))
            .unzip()
    }

    fn pop_front(&mut self) -> Option<(ArrayRef, Definedness, BackpressureReservation)> {
        let res = self.data.pop_front();
        if let Some((chunk, _, reservation)) = res.as_ref() {
            self.row_count -= chunk.len();
            self.nbytes -= reservation.bytes();
        }
        res
    }
}

/// The bytes a block's rows reference, or the bytes it holds for a dtype that cannot be
/// measured, such as variant.
fn exact_size(chunk: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<u64> {
    if !UncompressedSizeInBytes::supports_dtype(chunk.dtype()) {
        return Ok(chunk.nbytes());
    }
    let size = uncompressed_size_in_bytes(chunk, ctx)?;
    u64::try_from(size).map_err(|e| vortex_err!("block size does not fit in u64: {e}"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::VariantArray;
    use vortex_array::arrays::varbinview::BinaryView;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::root;
    use vortex_io::Backpressure;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::*;
    use crate::LayoutStrategy;
    use crate::arrays::shared::Shared;
    use crate::layouts::chunked::writer::ChunkedLayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    const ONE_MEG: u64 = 1 << 20;

    #[test]
    fn effective_block_len_variable_width() {
        // Utf8 has no known element_size, so block_len_multiple is unchanged.
        let dtype = DType::Utf8(NonNullable);
        let options = RepartitionWriterOptions {
            block_size_minimum: 0,
            block_len_multiple: 8192,
            block_size_target: Some(ONE_MEG),
            canonicalize: false,
        };
        assert_eq!(options.effective_block_len(&dtype), 8192);
    }

    #[test]
    fn effective_block_len_very_large_elements() {
        // FixedSizeList(f64, 1_000_000) = 8_000_000 bytes/element.
        // 1 MiB / 8_000_000 = 0, clamped to max(1) = 1.
        let dtype = DType::FixedSizeList(
            Arc::new(DType::Primitive(PType::F64, NonNullable)),
            1_000_000,
            NonNullable,
        );
        let options = RepartitionWriterOptions {
            block_size_minimum: 0,
            block_len_multiple: 8192,
            block_size_target: Some(ONE_MEG),
            canonicalize: false,
        };
        assert_eq!(options.effective_block_len(&dtype), 1);
    }

    #[test]
    fn repartition_large_element_type_produces_small_blocks() -> VortexResult<()> {
        // Create a FixedSizeList(f64, 1000) array with 1000 lists.
        // Each list is 8000 bytes, so 1000 lists = 8 MiB total.
        // With block_size_target = 1 MiB, effective block_len = 132.
        // We expect the repartition to produce blocks of 132 rows each.
        let list_size: u32 = 1000;
        let num_lists: usize = 1000;
        let total_elements = list_size as usize * num_lists;

        let elements = PrimitiveArray::from_iter((0..total_elements).map(|i| i as f64));
        let fsl = FixedSizeListArray::new(
            elements.into_array(),
            list_size,
            Validity::NonNullable,
            num_lists,
        );

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();

        let child = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
        let strategy = RepartitionStrategy::new(
            child,
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 8192,
                block_size_target: Some(ONE_MEG),
                canonicalize: false,
            },
        );

        let stream = fsl.into_array().to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        // The layout should be a ChunkedLayout with multiple children.
        // With 1000 rows and effective block_len = 132:
        //   - 7 full blocks of 132 rows = 924 rows
        //   - 1 remainder block of 76 rows
        //   - Total: 8 blocks, 1000 rows
        assert_eq!(layout.row_count(), num_lists as u64);

        // All non-last children should have 132 rows.
        let nchildren = layout.nchildren();
        assert!(nchildren > 1, "expected multiple chunks, got {nchildren}");

        for i in 0..nchildren - 1 {
            let child = layout.slot(i)?.vortex_expect("chunk slot present");
            assert_eq!(
                child.row_count(),
                132,
                "chunk {i} has {} rows, expected 132",
                child.row_count()
            );
        }

        // Last child gets the remainder.
        let last = layout
            .slot(nchildren - 1)?
            .vortex_expect("chunk slot present");
        assert_eq!(last.row_count(), 1000 - 132 * (nchildren as u64 - 1));

        Ok(())
    }

    #[test]
    fn repartition_merges_differently_shredded_variants() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let core = ConstantArray::new(Scalar::variant(Scalar::from(0i32)), 1).into_array();
            let first = VariantArray::try_new(core.clone(), Some(buffer![10i32].into_array()))?;
            let second = VariantArray::try_new(core, Some(buffer![20i64].into_array()))?;
            let input = ChunkedArray::try_new(
                vec![first.into_array(), second.into_array()],
                DType::Variant(NonNullable),
            )?;
            // The flat writer accepts exactly one block, so these rows must be combined.
            let strategy = RepartitionStrategy::new(
                FlatLayoutStrategy::default(),
                RepartitionWriterOptions {
                    block_size_minimum: 0,
                    block_len_multiple: 2,
                    block_size_target: None,
                    canonicalize: false,
                },
            );
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    input.into_array().to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            assert_eq!(layout.row_count(), 2);

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(&(0..2), &expr, MaskFuture::new_true(2))?
                .await?;
            let mut ctx = session.create_execution_ctx();
            let expected = [Scalar::from(10i32), Scalar::from(20i64)];
            for (row, value) in expected.into_iter().enumerate() {
                assert_eq!(
                    result.execute_scalar(row, &mut ctx)?,
                    Scalar::variant(value)
                );
            }
            Ok(())
        })
    }

    #[test]
    fn repartition_small_element_type_unchanged() -> VortexResult<()> {
        // For f64 (8 bytes/element), effective block_len stays at 8192.
        // With 10000 elements and block_size_minimum=0, we get one block of 8192
        // and one remainder of 1808.
        let num_elements: usize = 10000;
        let elements = PrimitiveArray::from_iter((0..num_elements).map(|i| i as f64));

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();

        let child = ChunkedLayoutStrategy::new(FlatLayoutStrategy::default());
        let strategy = RepartitionStrategy::new(
            child,
            RepartitionWriterOptions {
                block_size_minimum: 0,
                block_len_multiple: 8192,
                block_size_target: Some(ONE_MEG),
                canonicalize: false,
            },
        );

        let stream = elements.into_array().to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        assert_eq!(layout.row_count(), num_elements as u64);
        assert_eq!(layout.nchildren(), 2);
        assert_eq!(
            layout
                .slot(0)?
                .vortex_expect("chunk slot present")
                .row_count(),
            8192
        );
        assert_eq!(
            layout
                .slot(1)?
                .vortex_expect("chunk slot present")
                .row_count(),
            1808
        );

        Ok(())
    }

    /// View blocks sharing a buffer far larger than the bytes they reference must still coalesce
    /// up to `block_size_minimum`.
    #[test]
    fn repartition_coalesces_view_blocks_sharing_a_large_buffer() -> VortexResult<()> {
        const VALUE_LEN: usize = 27;
        const ROWS_PER_CHUNK: usize = 8192;
        const NUM_CHUNKS: usize = 10;

        // One 2 MiB buffer shared by every chunk, of which each row references 27 bytes.
        let page = ByteBuffer::from(vec![b'x'; 2 << 20]);
        let value = [b'x'; VALUE_LEN];
        let dtype = DType::Utf8(NonNullable);
        let chunks = (0..NUM_CHUNKS)
            .map(|_| {
                let views = (0..ROWS_PER_CHUNK)
                    .map(|row| {
                        BinaryView::make_view(&value, 0, u32::try_from(row * VALUE_LEN).unwrap())
                    })
                    .collect::<Buffer<BinaryView>>();
                // SAFETY: every view points at `VALUE_LEN` bytes inside the shared page.
                unsafe {
                    VarBinViewArray::new_unchecked(
                        views,
                        Arc::from([page.clone()]),
                        dtype.clone(),
                        Validity::NonNullable,
                    )
                }
                .into_array()
            })
            .collect::<Vec<_>>();
        let chunked = ChunkedArray::try_new(chunks, dtype)?.into_array();

        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: ONE_MEG,
                block_len_multiple: ROWS_PER_CHUNK,
                block_size_target: None,
                canonicalize: false,
            },
        );

        let stream = chunked.to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(
                    ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    stream,
                    eof,
                    &session,
                )
                .await
        })?;

        // Each chunk references 8192 * (16 + 27) bytes, about 344 KiB, so three chunks make the
        // 1 MiB minimum: blocks of 3, 3, 3 chunks and a 1-chunk tail.
        assert_eq!(layout.row_count(), (NUM_CHUNKS * ROWS_PER_CHUNK) as u64);
        assert_eq!(layout.nchildren(), 4);
        for i in 0..3 {
            let child = layout.slot(i)?.vortex_expect("chunk slot present");
            assert_eq!(child.row_count(), (3 * ROWS_PER_CHUNK) as u64);
        }
        Ok(())
    }

    #[test]
    fn chunks_buffer_reserves_held_bytes() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let tracker = Backpressure::new();
        let mut buf = ChunksBuffer::new(0, 6, tracker.clone());

        buf.push_back(
            buffer![1u64, 2, 3, 4].into_array(),
            Definedness::new_true(4),
            &mut ctx,
        )?;
        buf.push_back(
            buffer![5u64, 6, 7, 8].into_array(),
            Definedness::new_true(4),
            &mut ctx,
        )?;
        assert_eq!(tracker.pending_bytes(), 64);

        // The split chunk counts in full until the caller drops the returned reservations, and
        // its remainder has its own reservation.
        let (blocks, reservations) = buf.collect_exact_blocks(&mut ctx)?;
        assert_eq!(
            blocks.iter().map(|(block, _)| block.len()).sum::<usize>(),
            6
        );
        assert_eq!(tracker.pending_bytes(), 80);

        drop(reservations);
        assert_eq!(tracker.pending_bytes(), 16);

        drop(buf);
        assert_eq!(tracker.pending_bytes(), 0);
        Ok(())
    }

    /// Regression test: `SharedArray` slices sharing an `Arc<Mutex<SharedState>>` can
    /// transition from Source to Cached when any one of them is canonicalized. This caused
    /// `pop_front` to panic with `attempt to subtract with overflow` because the buffer's
    /// running `nbytes` total was accumulated with the smaller Source-era values while
    /// `pop_front` subtracted the larger Cached-era values.
    #[test]
    fn chunks_buffer_pop_front_no_panic_after_shared_execution() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let n = 20_000usize;
        let block_len = 10_000usize;

        let constant = ConstantArray::new(42i64, n);
        let shared = Shared::new(constant.into_array());
        let shared_handle = shared.clone();
        let arr = shared.into_array();

        let s1 = arr.slice(0..block_len)?;
        let s2 = arr.slice(block_len..n)?;

        let mut buf = ChunksBuffer::new(0, block_len, Backpressure::new());
        let (d1, d2) = (
            Definedness::new_true(s1.len()),
            Definedness::new_true(s2.len()),
        );
        buf.push_back(s1, d1, &mut ctx)?;
        buf.push_back(s2, d2, &mut ctx)?;

        let _output = buf.pop_front().unwrap();

        // Transition SharedState from Source to Cached for ALL slices sharing this Arc.
        use crate::arrays::shared::SharedArrayExt;
        let _canonical =
            shared_handle.get_or_compute(|source| source.clone().execute::<Canonical>(&mut ctx))?;

        // Before the fix this panicked with "attempt to subtract with overflow".
        let _s2 = buf.pop_front().unwrap();
        assert_eq!(buf.nbytes, 0);
        assert_eq!(buf.row_count, 0);

        Ok(())
    }

    /// Writes `array` through a coalescing repartition with a block size maximum and returns
    /// the row count of each block written.
    fn block_rows_with_maximum(array: ArrayRef, maximum: Option<u64>) -> VortexResult<Vec<u64>> {
        let ctx = ArrayContext::empty();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let strategy = RepartitionStrategy::new(
            ChunkedLayoutStrategy::new(FlatLayoutStrategy::default()),
            RepartitionWriterOptions {
                block_size_minimum: ONE_MEG,
                block_len_multiple: 8192,
                block_size_target: Some(ONE_MEG),
                canonicalize: true,
            },
        )
        .with_block_size_maximum(maximum);
        let stream = array.to_array_stream().sequenced(ptr);
        let layout = block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            strategy
                .write_stream(ctx.into(), segments, stream, eof, &session)
                .await
        })?;
        if layout.nchildren() == 0 {
            // A single block is written as that block's own layout.
            return Ok(vec![layout.row_count()]);
        }
        (0..layout.nchildren())
            .map(|i| {
                Ok(layout
                    .slot(i)?
                    .vortex_expect("chunk slot present")
                    .row_count())
            })
            .collect()
    }

    fn strings(rows: usize, width: usize) -> ArrayRef {
        VarBinViewArray::from_iter_str((0..rows).map(|row| format!("{row:0width$}"))).into_array()
    }

    #[test]
    fn a_block_size_maximum_splits_wide_strings_into_power_of_two_blocks() -> VortexResult<()> {
        // 16,384 rows of 1,000 bytes reference 1,016 bytes each (with their views): an 8,192-row
        // block is ~8 MiB, so a 1 MiB maximum fits 1,032 rows, rounded down to 1,024.
        let rows = block_rows_with_maximum(strings(16_384, 1000), Some(ONE_MEG))?;
        assert_eq!(rows, vec![1024; 16]);
        Ok(())
    }

    #[test]
    fn byte_limited_pieces_keep_their_rows_definedness() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let defined = Definedness::try_new(
            Mask::from_iter([true, false, false, true, true, true, false, false]),
            Mask::new_true(8),
        )?;
        let pieces = under_maximum(strings(8, 100), defined.clone(), Some(240), 8, &mut ctx)?;
        assert_eq!(pieces.len(), 4);
        for (i, (piece, mask)) in pieces.into_iter().enumerate() {
            assert_eq!(piece.len(), 2);
            assert_eq!(mask, defined.slice(i * 2..i * 2 + 2));
        }
        Ok(())
    }

    #[test]
    fn without_a_maximum_wide_strings_keep_the_row_multiple() -> VortexResult<()> {
        let rows = block_rows_with_maximum(strings(16_384, 1000), None)?;
        assert_eq!(rows, vec![8192, 8192]);
        Ok(())
    }

    #[test]
    fn narrow_strings_under_the_maximum_coalesce_as_without_it() -> VortexResult<()> {
        // 20-byte strings reference 8192 * 36 bytes, about 288 KiB, per 8,192-row block, far
        // under the maximum, so the blocks are whatever coalescing makes of them without it.
        let without = block_rows_with_maximum(strings(65_536, 20), None)?;
        let with = block_rows_with_maximum(strings(65_536, 20), Some(4 * ONE_MEG))?;
        assert_eq!(with, without);
        assert_eq!(with.iter().sum::<u64>(), 65_536);
        Ok(())
    }

    fn lengths(ranges: Option<Vec<Range<usize>>>) -> Option<Vec<usize>> {
        ranges.map(|ranges| ranges.iter().map(ExactSizeIterator::len).collect())
    }

    #[test]
    fn split_ranges_measures_referenced_bytes_not_buffers() {
        // Rows sliced from a larger array share its buffers; only the bytes they point at count.
        let wide = strings(8192, 1000);
        let slice = wide.slice(0..64).vortex_expect("slice");
        assert_eq!(
            split_ranges(&slice, ONE_MEG, 8192),
            None,
            "64 rows reference ~64 KiB"
        );
        assert_eq!(
            lengths(split_ranges(&wide, ONE_MEG, 8192)),
            Some(vec![1024; 8])
        );
        // A maximum smaller than one row still yields blocks of one row.
        assert_eq!(lengths(split_ranges(&wide, 100, 8192)), Some(vec![1; 8192]));
        // Non-string chunks are never split.
        let ints = PrimitiveArray::from_iter(0..8192_i64).into_array();
        assert_eq!(split_ranges(&ints, 1, 8192), None);
    }

    #[test]
    fn clustered_wide_rows_are_split_until_every_block_fits() -> VortexResult<()> {
        // 256 rows of 100,000 bytes, then 7,936 rows of 100: the block's average row fits a
        // 1,024-row block under 4 MiB, but its first 1,024 rows reference ~25 MiB.
        let widths: Vec<usize> = (0..8192)
            .map(|i| if i < 256 { 100_000 } else { 100 })
            .collect();
        let array = VarBinViewArray::from_iter_str(widths.iter().map(|&width| "x".repeat(width)))
            .into_array();
        let maximum = 4 * ONE_MEG;
        let rows = block_rows_with_maximum(array, Some(maximum))?;

        assert_eq!(rows.iter().sum::<u64>(), 8192);
        let mut start = 0;
        for &n in &rows {
            let n = usize::try_from(n).vortex_expect("rows fit usize");
            let referenced: usize = widths[start..start + n]
                .iter()
                .map(|w| w + size_of::<BinaryView>())
                .sum();
            assert!(
                n == 1 || referenced as u64 <= maximum,
                "block of {n} rows at {start} references {referenced} bytes: {rows:?}"
            );
            start += n;
        }
        Ok(())
    }

    #[test]
    fn coalesced_blocks_stay_under_the_maximum() -> VortexResult<()> {
        // Two separately allocated 8,192-row chunks, each under 4 MiB: 100-byte rows (~0.9 MiB,
        // under the 1 MiB coalescing minimum) and 480-byte rows (~3.9 MiB). Coalescing the first
        // with the second would make a ~4.8 MiB block.
        let widths: Vec<usize> = (0..16_384)
            .map(|i| if i < 8192 { 100 } else { 480 })
            .collect();
        let chunk = |range: Range<usize>| {
            VarBinViewArray::from_iter_str(widths[range].iter().map(|&w| "x".repeat(w)))
                .into_array()
        };
        let dtype = chunk(0..1).dtype().clone();
        let array =
            ChunkedArray::try_new(vec![chunk(0..8192), chunk(8192..16_384)], dtype)?.into_array();
        let maximum = 4 * ONE_MEG;
        let rows = block_rows_with_maximum(array, Some(maximum))?;

        assert_eq!(rows.iter().sum::<u64>(), 16_384);
        let mut start = 0;
        for &n in &rows {
            let n = usize::try_from(n).vortex_expect("rows fit usize");
            let referenced: usize = widths[start..start + n]
                .iter()
                .map(|w| w + size_of::<BinaryView>())
                .sum();
            assert!(
                n == 1 || referenced as u64 <= maximum,
                "block of {n} rows at {start} references {referenced} bytes: {rows:?}"
            );
            start += n;
        }
        Ok(())
    }

    /// Blocks cut across input chunks keep the definedness on each of their rows.
    #[test]
    fn exact_blocks_carry_the_definedness_on_their_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut buf = ChunksBuffer::new(0, 3, Backpressure::new());
        buf.push_back(
            buffer![1i32, 2].into_array(),
            Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?,
            &mut ctx,
        )?;
        buf.push_back(
            buffer![3i32, 4, 5, 6].into_array(),
            Definedness::try_new(
                Mask::from_iter([false, true, true, false]),
                Mask::new_true(4),
            )?,
            &mut ctx,
        )?;

        let (blocks, _reservations) = buf.collect_exact_blocks(&mut ctx)?;
        let defined_masks: Vec<_> = blocks.iter().map(|(_, defined)| defined.clone()).collect();
        assert_eq!(
            Definedness::concat(defined_masks.iter())?,
            Definedness::try_new(
                Mask::from_iter([true, false, false, true, true, false]),
                Mask::new_true(6),
            )?
        );
        assert!(
            blocks
                .iter()
                .all(|(block, defined)| block.len() == defined.len())
        );
        Ok(())
    }

    /// A split chunk with mixed definedness gives each part the definedness of its rows, and the
    /// remainder that stays in the buffer holds its own reservation.
    #[test]
    fn split_chunk_keeps_definedness_and_reserves_remainder() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let tracker = Backpressure::new();
        let mut buf = ChunksBuffer::new(0, 4, tracker.clone());
        buf.push_back(
            buffer![1i32, 2].into_array(),
            Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?,
            &mut ctx,
        )?;
        buf.push_back(
            buffer![3i32, 4, 5, 6].into_array(),
            Definedness::try_new(
                Mask::from_iter([false, true, true, false]),
                Mask::new_true(4),
            )?,
            &mut ctx,
        )?;
        assert_eq!(tracker.pending_bytes(), 24);

        let (blocks, reservations) = buf.collect_exact_blocks(&mut ctx)?;
        let defined_masks: Vec<_> = blocks.iter().map(|(_, defined)| defined.clone()).collect();
        assert_eq!(
            Definedness::concat(defined_masks.iter())?,
            Definedness::try_new(
                Mask::from_iter([true, false, false, true]),
                Mask::new_true(4),
            )?
        );
        assert_eq!(tracker.pending_bytes(), 32);

        drop(reservations);
        assert_eq!(tracker.pending_bytes(), 8);

        let (remainder, defined, reservation) = buf
            .pop_front()
            .vortex_expect("remainder stays in the buffer");
        assert_arrays_eq!(remainder, buffer![5i32, 6].into_array(), &mut ctx);
        assert_eq!(
            defined,
            Definedness::try_new(Mask::from_iter([true, false]), Mask::new_true(2))?
        );

        drop(reservation);
        assert_eq!(tracker.pending_bytes(), 0);
        Ok(())
    }
}
