// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;

use futures::FutureExt;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::serde::SerializedArray;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_functions::variant_get::decode_for_repeated_extraction;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::layouts::WeakArrayFuture;
use crate::layouts::WeakArraySlot;
use crate::layouts::flat::FlatLayout;
use crate::reader::LayoutReader;
use crate::reader::RowSplits;
use crate::reader::SplitRange;
use crate::segments::SegmentSource;
use crate::segments::mark_pending_wait;

/// The threshold of mask density below which we will evaluate the expression only over the
/// selected rows, and above which we evaluate the expression over all rows and then select
/// after.
// TODO(ngates): more experimentation is needed, and this should probably be dynamic based on the
//  actual expression? Perhaps all expressions are given a selection mask to decide for themselves?
const EXPR_EVAL_THRESHOLD: f64 = 0.2;

static DECODE_ONCE: LazyLock<bool> =
    LazyLock::new(|| std::env::var("SPICED_TEST_TEXT_DECODE_ONCE").is_ok_and(|value| value == "1"));
static NARROW: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("SPICED_TEST_NARROW_TO_SELECTED").is_ok_and(|value| value == "1")
});

struct DecodedText {
    range: Range<usize>,
    array: ArrayRef,
}

impl DecodedText {
    fn slice_if_covered(&self, range: &Range<usize>) -> VortexResult<Option<ArrayRef>> {
        if range.start < self.range.start || range.end > self.range.end {
            return Ok(None);
        }
        self.array
            .slice(range.start - self.range.start..range.end - self.range.start)
            .map(Some)
    }
}

pub struct FlatReader {
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    inner: Arc<FlatReaderInner>,
    array: WeakArraySlot,
}

/// The layout and session that evaluations borrow through one per-reader `Arc`. The session,
/// array context and dtype are shared across a file's readers, so cloning them per evaluation
/// would contend on their reference counts across scan threads.
struct FlatReaderInner {
    layout: FlatLayout,
    session: VortexSession,
    narrow: bool,
    // The scan's reader owns at most one range, even when several filters share the block.
    decoded: Option<Box<Mutex<Option<DecodedText>>>>,
}

impl FlatReaderInner {
    fn filter_slice(&self, array: ArrayRef, range: Range<usize>) -> VortexResult<ArrayRef> {
        if let Some(slot) = &self.decoded
            && array.encoding_id().as_ref() == "vortex.zstd"
        {
            // Serialize misses so concurrent filters can reuse the same decode.
            let mut cached = slot.lock();
            if let Some(text) = cached.as_ref()
                && let Some(slice) = text.slice_if_covered(&range)?
            {
                return Ok(slice);
            }
            *cached = None;
            let decoded = array
                .slice(range.clone())?
                .execute::<Canonical>(&mut self.session.create_execution_ctx())?
                .into_array();
            *cached = Some(DecodedText {
                range,
                array: decoded.clone(),
            });
            return Ok(decoded);
        }

        if range.start > 0 || range.end < array.len() {
            array.slice(range)
        } else {
            Ok(array)
        }
    }
}

impl FlatReader {
    pub(crate) fn new(
        layout: FlatLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self::with_options(layout, name, segment_source, session, *DECODE_ONCE, *NARROW)
    }

    fn with_options(
        layout: FlatLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        decode_once: bool,
        narrow: bool,
    ) -> Self {
        Self {
            name,
            segment_source,
            inner: Arc::new(FlatReaderInner {
                decoded: (decode_once && layout.dtype().is_utf8()).then(Box::default),
                // Decode once also narrows the span to keep the cached range small.
                narrow: narrow || decode_once,
                layout,
                session,
            }),
            array: WeakArraySlot::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_array_live(&self) -> bool {
        self.array.is_live()
    }

    /// Return a future for the decoded array, registering the segment early when appropriate.
    fn array_future(&self, mask: &MaskFuture) -> WeakArrayFuture {
        self.array.get_or_init(|| {
            let row_count = usize::try_from(self.inner.layout.row_count())
                .vortex_expect("row count must fit in usize");

            let id = self.inner.layout.segment_id();
            let defer_request = match mask.peek() {
                Some(mask) => mask.all_false(),
                // A pending filter can eliminate a Variant's residual payload. Keep other
                // columns eligible to coalesce with the filter's reads.
                None => self.inner.layout.dtype().is_variant(),
            };
            let segment_fut = if defer_request {
                let source = Arc::clone(&self.segment_source);
                async move { source.request(id).await }.boxed()
            } else {
                self.segment_source.request(id)
            };

            let inner = Arc::clone(&self.inner);
            async move {
                let segment = segment_fut.await?;
                let layout = &inner.layout;
                let parts = if let Some(array_tree) = layout.array_tree() {
                    // Use the pre-stored flatbuffer from layout metadata combined with segment buffers.
                    SerializedArray::from_flatbuffer_and_segment(array_tree.clone(), segment)?
                } else {
                    // Parse the flatbuffer from the segment itself.
                    SerializedArray::try_from(segment)?
                };
                parts
                    .decode(
                        layout.dtype(),
                        row_count,
                        layout.array_ctx(),
                        &inner.session,
                    )
                    .map_err(Arc::new)
            }
            .boxed()
        })
    }
}

impl LayoutReader for FlatReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.inner.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.inner.layout.row_count()
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.inner.layout.row_count())?;
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        if mask.peek().is_some_and(Mask::all_false) {
            return Ok(mask);
        }
        let name = Arc::clone(&self.name);
        let array = self.array_future(&mask);
        let expr = expr.clone();
        let inner = Arc::clone(&self.inner);

        Ok(MaskFuture::new(mask.len(), async move {
            let mask = mask.await?;
            if mask.all_false() {
                return Ok(mask);
            }
            let array = mark_pending_wait(array).await?;

            // Slice the array based on the row mask.
            let full_len = mask.len();
            let (skip, mask, row_range) = if inner.narrow && !mask.all_true() {
                let first = mask.first().vortex_expect("nonempty selection");
                let end = mask.last().vortex_expect("nonempty selection") + 1;
                (
                    first,
                    mask.slice(first..end),
                    row_range.start + first..row_range.start + end,
                )
            } else {
                (0, mask, row_range)
            };
            let mut array = inner.filter_slice(array, row_range)?;

            let mask_density = mask.density();
            let sparse = mask_density < EXPR_EVAL_THRESHOLD;
            let mut ctx = inner.session.create_execution_ctx();
            // Filtering Variant rows before decoding bounds repeated path extraction by the
            // surviving payload. Other encodings can push the expression into the full array.
            let prefilter = sparse && array.dtype().is_variant();
            if prefilter {
                array = array.filter(mask.clone())?;
            }
            let array =
                decode_for_repeated_extraction(array, &expr, &mut ctx)?.apply_bound(&expr)?;
            let array = if sparse && !prefilter {
                array.filter(mask.clone())?
            } else {
                array
            };
            let result = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;
            let array_mask = if sparse {
                mask.intersect_by_rank(&result)
            } else {
                mask.bitand(&result)
            };

            trace!(
                "Flat mask evaluation {} - {} (mask = {}) => {}",
                name,
                expr,
                mask_density,
                array_mask.density(),
            );

            if array_mask.len() == full_len {
                return Ok(array_mask);
            }
            let trailing = full_len - skip - array_mask.len();
            Ok(Mask::from_iter([
                Mask::new_false(skip),
                array_mask,
                Mask::new_false(trailing),
            ]))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        if mask.peek().is_some_and(Mask::all_false) {
            let dtype = expr.dtype().clone();
            return Ok(
                async move { Canonical::try_empty(&dtype).map(IntoArray::into_array) }.boxed(),
            );
        }
        let name = Arc::clone(&self.name);
        let array = self.array_future(&mask);
        let expr = expr.clone();
        let inner = Arc::clone(&self.inner);

        Ok(async move {
            trace!("Flat array evaluation {} - {}", name, expr);

            // Wait for the mask first: a chunk without selected rows needs no decode.
            let mut mask = mask.await?;
            if mask.all_false() {
                return Canonical::try_empty(expr.dtype()).map(IntoArray::into_array);
            }

            let mut array = mark_pending_wait(array).await?;

            // Slice the array based on the row mask.
            if let Some(slot) = &inner.decoded
                && let Some(text) = slot.lock().as_ref()
                && let (Some(first), Some(last)) = (mask.first(), mask.last())
                && let Some(slice) =
                    text.slice_if_covered(&(row_range.start + first..row_range.start + last + 1))?
            {
                array = slice;
                mask = mask.slice(first..=last);
            } else if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            // First apply the filter to the array.
            // NOTE(ngates): we *must* filter first before applying the expression, as the
            // expression may depend on the filtered rows being removed e.g.
            //  `CAST(a, u8) WHERE a < 256`
            if !mask.all_true() {
                array = array.filter(mask)?;
            }

            array = decode_for_repeated_extraction(
                array,
                &expr,
                &mut inner.session.create_execution_ctx(),
            )?;

            // Evaluate the projection expression.
            array = array.apply_bound(&expr)?;

            Ok(array)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod test {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use futures::TryStreamExt;
    use futures::channel::oneshot;
    use futures::future::BoxFuture;
    use futures::future::Shared;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::checked_add;
    use vortex_expr::gt;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::not_eq;
    use vortex_expr::root;
    use vortex_functions::expr::byte_length;
    use vortex_functions::expr::like;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;
    use vortex_zstd::Zstd;

    use super::FlatReader;
    use crate::LayoutReader;
    use crate::LayoutReaderRef;
    use crate::LayoutStrategy;
    use crate::layouts::flat::Flat;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::scan::split_gate::GatedSplit;
    use crate::scan::split_gate::SplitGate;
    use crate::segments::CountingSegmentSource;
    use crate::segments::SegmentFuture;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::segments::WaitMarkedSegmentSource;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    #[derive(Clone)]
    struct CountedSegments {
        inner: TestSegments,
        requests: Arc<AtomicUsize>,
    }

    impl SegmentSource for CountedSegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.requests.fetch_add(1, Ordering::Relaxed);
            self.inner.request(id)
        }
    }

    #[derive(Clone, Copy)]
    enum RegressedQueryPattern {
        ProjectionOnly,
        FilterOnly,
        FilteredProjection,
        ComputedProjection,
        StringFilteredProjection,
        StringFilteredComputedProjection,
    }

    async fn counted_flat_reader(
        session: &VortexSession,
        array: ArrayRef,
        requests: Arc<AtomicUsize>,
    ) -> VortexResult<LayoutReaderRef> {
        let array_ctx = ArrayContext::empty();
        let segments = TestSegments::default();
        let source: Arc<dyn SegmentSource> = Arc::new(CountedSegments {
            inner: segments.clone(),
            requests,
        });

        let (ptr, eof) = SequenceId::root().split();
        let layout = FlatLayoutStrategy::default()
            .write_stream(
                array_ctx.into(),
                Arc::new(segments),
                array.to_array_stream().sequenced(ptr),
                eof,
                session,
            )
            .await?;

        layout.new_reader("".into(), source, session, &Default::default())
    }

    async fn text_reader(
        session: &VortexSession,
        decode_once: bool,
        narrow: bool,
    ) -> VortexResult<FlatReader> {
        vortex_zstd::initialize(session);
        let strings = VarBinViewArray::from_iter_nullable_str([
            Some("outside"),
            Some("red"),
            Some("red blue"),
            None,
            Some("blue"),
            Some("red"),
            Some("other"),
            Some("blue red"),
        ]);
        let array = Zstd::from_var_bin_view_without_dict(
            &strings,
            3,
            2,
            &mut session.create_execution_ctx(),
        )?
        .into_array();
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let layout = FlatLayoutStrategy::default()
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                array.to_array_stream().sequenced(ptr),
                eof,
                session,
            )
            .await?;
        Ok(FlatReader::with_options(
            layout.as_::<Flat>().clone(),
            "".into(),
            segments,
            session.clone(),
            decode_once,
            narrow,
        ))
    }

    #[rstest]
    #[case::original(false, false)]
    #[case::narrow(false, true)]
    #[case::reuse(true, false)]
    fn text_conditions_and_projection(
        #[case] decode_once: bool,
        #[case] narrow: bool,
    ) -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let reader = text_reader(&session, decode_once, narrow).await?;
            let red = like(root(), lit("%red%")).bind(reader.dtype())?;
            let blue = like(root(), lit("%blue%")).bind(reader.dtype())?;
            let selected = Mask::from_indices(8, [1, 2, 3, 4, 5, 6]);
            let filter =
                |expr, mask| reader.filter_evaluation(&(0..8), expr, MaskFuture::ready(mask));
            let first = filter(&red, selected.clone())?.await?;
            assert_eq!(first, Mask::from_indices(8, [1, 2, 5]));
            let both = filter(&blue, first.clone())?.await?;
            assert_eq!(both, Mask::from_indices(8, [2]));
            let either = &first | &filter(&blue, selected)?.await?;
            assert_eq!(either, Mask::from_indices(8, [1, 2, 4, 5]));
            let projected = reader
                .projection_evaluation(
                    &(0..8),
                    &root().bind(reader.dtype())?,
                    MaskFuture::ready(first),
                )?
                .await?;
            let expected = VarBinViewArray::from_iter_nullable_str([
                Some("red"),
                Some("red blue"),
                Some("red"),
            ]);
            assert_arrays_eq!(projected, expected, &mut session.create_execution_ctx());
            assert_eq!(filter(&red, Mask::new_false(8))?.await?, Mask::new_false(8));
            Ok(())
        })
    }

    #[test]
    fn narrow_preserves_mask_positions() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let reader = text_reader(&session, false, true).await?;
            let expr = like(root(), lit("%")).bind(reader.dtype())?;
            for mask in [
                Mask::new_false(4),
                Mask::from_indices(4, [0]),
                Mask::from_indices(4, [3]),
                Mask::new_true(4),
            ] {
                let result = reader
                    .filter_evaluation(&(4..8), &expr, MaskFuture::ready(mask.clone()))?
                    .await?;
                assert_eq!(result, mask);
            }
            Ok(())
        })
    }

    #[test]
    fn concurrent_text_filters_keep_their_own_rows() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let reader = text_reader(&session, true, false).await?;
            let red = like(root(), lit("%red%")).bind(reader.dtype())?;
            let blue = like(root(), lit("%blue%")).bind(reader.dtype())?;
            let left = reader.filter_evaluation(&(0..4), &red, MaskFuture::new_true(4))?;
            let right = reader.filter_evaluation(&(4..8), &blue, MaskFuture::new_true(4))?;
            let barrier = Barrier::new(2);
            let run = |future| {
                barrier.wait();
                futures::executor::block_on(future)
            };
            let (left, right) = std::thread::scope(|scope| {
                let a = scope.spawn(|| run(left));
                let b = scope.spawn(|| run(right));
                (a.join().unwrap(), b.join().unwrap())
            });
            assert_eq!(left?, Mask::from_indices(4, [1, 2]));
            assert_eq!(right?, Mask::from_indices(4, [0, 3]));
            Ok(())
        })
    }

    #[test]
    fn cached_text_is_replaced_and_released_with_scan() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let reader = Arc::new(text_reader(&session, true, false).await?);
            let red = like(root(), lit("%red%")).bind(reader.dtype())?;
            let slot = reader.inner.decoded.as_ref().unwrap();
            let mut ranges = Vec::new();
            for indices in [[0, 3], [4, 7]] {
                reader
                    .filter_evaluation(
                        &(0..8),
                        &red,
                        MaskFuture::ready(Mask::from_indices(8, indices)),
                    )?
                    .await?;
                let cached = slot.lock();
                let text = cached.as_ref().unwrap();
                assert_eq!(text.range, indices[0]..indices[1] + 1);
                ranges.push(text.array.downgrade());
                assert_eq!(ranges.iter().filter(|r| r.upgrade().is_some()).count(), 1);
            }
            reader
                .filter_evaluation(&(5..7), &red, MaskFuture::new_true(2))?
                .await?;
            assert!(ranges[1].upgrade().is_some());

            let weak = Arc::downgrade(&reader);
            let stream = ScanBuilder::new(session, reader)
                .with_filter(red)
                .with_row_range(4..8)
                .into_stream()?;
            let results = stream.try_collect::<Vec<_>>().await?;
            assert_eq!(results[0].len(), 2);
            drop(results);
            assert!(weak.upgrade().is_none());
            assert!(ranges[1].upgrade().is_none());
            Ok(())
        })
    }

    /// Holds every segment read until the test releases them, standing in for a remote store.
    struct HeldSegments {
        inner: TestSegments,
        requests: Arc<AtomicUsize>,
        released: Shared<oneshot::Receiver<()>>,
    }

    impl SegmentSource for HeldSegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.requests.fetch_add(1, Ordering::Relaxed);
            let released = self.released.clone();
            let read = self.inner.request(id);
            async move {
                released
                    .await
                    .map_err(|_| vortex_err!("the held read was never released"))?;
                read.await
            }
            .boxed()
        }
    }

    /// A reader of `array` over a wait-marked source, as an opened file has, whose reads are
    /// counted in `requests` and stay pending until the returned sender fires.
    async fn held_flat_reader(
        session: &VortexSession,
        array: ArrayRef,
        requests: Arc<AtomicUsize>,
    ) -> VortexResult<(LayoutReaderRef, oneshot::Sender<()>)> {
        let segments = TestSegments::default();
        let (release, released) = oneshot::channel();
        let source: Arc<dyn SegmentSource> = Arc::new(WaitMarkedSegmentSource::new(HeldSegments {
            inner: segments.clone(),
            requests,
            released: released.shared(),
        }));

        let (ptr, eof) = SequenceId::root().split();
        let layout = FlatLayoutStrategy::default()
            .write_stream(
                ArrayContext::empty().into(),
                Arc::new(segments),
                array.to_array_stream().sequenced(ptr),
                eof,
                session,
            )
            .await?;

        let reader = layout.new_reader("".into(), source, session, &Default::default())?;
        Ok((reader, release))
    }

    /// Two splits that wait on the segment of one flat array each give their decode permit
    /// away, in a filter and in a projection alike, so that a third split can run meanwhile.
    #[rstest]
    #[case::projection(false)]
    #[case::filter(true)]
    fn splits_pending_on_one_flat_array_each_lend_their_decode_permit(
        #[case] filter: bool,
    ) -> VortexResult<()> {
        block_on(|handle| async move {
            let session = new_session().with_handle(handle);
            let requests = Arc::new(AtomicUsize::new(0));
            let (reader, release) = held_flat_reader(
                &session,
                buffer![10, 20, 30, 40].into_array(),
                Arc::clone(&requests),
            )
            .await?;
            let read = |rows: Range<u64>| -> VortexResult<BoxFuture<'static, VortexResult<()>>> {
                let mask = MaskFuture::new_true(usize::try_from(rows.end - rows.start)?);
                Ok(if filter {
                    let expr = gt(root(), lit(15)).bind(reader.dtype())?;
                    reader
                        .filter_evaluation(&rows, &expr, mask)?
                        .map(|mask| mask.map(drop))
                        .boxed()
                } else {
                    let expr = root().bind(reader.dtype())?;
                    reader
                        .projection_evaluation(&rows, &expr, mask)?
                        .map(|array| array.map(drop))
                        .boxed()
                })
            };

            let gate = SplitGate::new(1);
            let mut first = Box::pin(GatedSplit::new(read(0..2)?, Arc::clone(&gate)));
            let mut second = Box::pin(GatedSplit::new(read(2..4)?, Arc::clone(&gate)));
            assert!(futures::poll!(first.as_mut()).is_pending());
            assert!(futures::poll!(second.as_mut()).is_pending());
            assert_eq!(
                requests.load(Ordering::Relaxed),
                1,
                "both splits must wait on one read of the array's segment"
            );

            let third = GatedSplit::new(async {}, Arc::clone(&gate)).now_or_never();
            assert!(
                third.is_some(),
                "both splits waiting on the array must have lent the permit"
            );
            drop(third);

            release
                .send(())
                .map_err(|()| vortex_err!("the held reads were dropped"))?;
            for split in [first, second] {
                let (rows, permit) = split.await;
                rows?;
                drop(permit);
            }
            Ok(())
        })
    }

    #[rstest]
    #[case::ready_bool(DType::Bool(Nullability::Nullable), true, true, 0)]
    #[case::pending_bool(DType::Bool(Nullability::Nullable), false, false, 2)]
    #[case::shared_pending_bool(DType::Bool(Nullability::Nullable), false, true, 1)]
    #[case::pending_variant(DType::Variant(Nullability::Nullable), false, true, 0)]
    fn empty_mask_segment_requests(
        #[case] dtype: DType,
        #[case] ready: bool,
        #[case] share_reader: bool,
        #[case] expected_requests: usize,
    ) -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let segments = Arc::new(CountingSegmentSource::new(
                Arc::new(TestSegments::default()),
            ));
            let layout = FlatLayout::new(4, dtype, SegmentId::from(0), ReadContext::new([]));
            let layout = layout.into_layout();
            let reader = layout.new_reader(
                "".into(),
                Arc::<CountingSegmentSource>::clone(&segments),
                &session,
                &Default::default(),
            )?;
            let mask = if ready {
                MaskFuture::ready(Mask::new_false(4))
            } else {
                MaskFuture::new(4, async { Ok(Mask::new_false(4)) })
            };
            let predicate = is_not_null(root()).bind(reader.dtype())?;
            let filter = reader.filter_evaluation(&(0..4), &predicate, mask.clone())?;
            let root = root().bind(reader.dtype())?;
            let projection_reader = if share_reader {
                Arc::clone(&reader)
            } else {
                layout.new_reader(
                    "".into(),
                    Arc::<CountingSegmentSource>::clone(&segments),
                    &session,
                    &Default::default(),
                )?
            };
            let projection = projection_reader.projection_evaluation(&(0..4), &root, mask)?;
            assert_eq!(segments.requests(), expected_requests);
            assert!(filter.await?.all_false());
            let projected = projection.await?;
            assert_eq!(projected.dtype(), reader.dtype());
            assert!(projected.is_empty());
            assert_eq!(segments.requests(), expected_requests);
            Ok(())
        })
    }

    #[test]
    fn flat_identity() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;

            assert_eq!(
                format!("{}", layout),
                "vortex.flat(i32?, rows=5, segments=[0])"
            );

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into()?),
                )?
                .await?;

            assert_arrays_eq!(result, array, &mut ctx);

            Ok(())
        })
    }

    #[rstest]
    #[case::clickbench_q3_q7_q9_q10_projection_only(RegressedQueryPattern::ProjectionOnly)]
    #[case::clickbench_q2_tpcds_q88_q96_filter_only(RegressedQueryPattern::FilterOnly)]
    #[case::tpcds_q19_q33_q56_numeric_filter_projection(RegressedQueryPattern::FilteredProjection)]
    #[case::clickbench_q19_tpcds_q50_q79_computed_projection(
        RegressedQueryPattern::ComputedProjection
    )]
    #[case::clickbench_q11_q25_string_filter_projection(
        RegressedQueryPattern::StringFilteredProjection
    )]
    #[case::clickbench_q29_tpcds_q34_q46_q68_string_computed_filter_projection(
        RegressedQueryPattern::StringFilteredComputedProjection
    )]
    fn flat_subrange_regressed_query_patterns_reuse_segment_request(
        #[case] pattern: RegressedQueryPattern,
    ) -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let requests = Arc::new(AtomicUsize::new(0));

            match pattern {
                RegressedQueryPattern::ProjectionOnly => {
                    let reader = counted_flat_reader(
                        &session,
                        buffer![1, 2, 3, 4, 5, 6].into_array(),
                        Arc::clone(&requests),
                    )
                    .await?;
                    let projection = root().bind(reader.dtype())?;
                    let first = reader.projection_evaluation(
                        &(0..3),
                        &projection,
                        MaskFuture::new_true(3),
                    )?;
                    let second = reader.projection_evaluation(
                        &(3..6),
                        &projection,
                        MaskFuture::new_true(3),
                    )?;

                    let (first, second): (VortexResult<ArrayRef>, VortexResult<ArrayRef>) =
                        futures::join!(first, second);
                    assert_arrays_eq!(first?, buffer![1, 2, 3].into_array(), &mut ctx);
                    assert_arrays_eq!(second?, buffer![4, 5, 6].into_array(), &mut ctx);
                }
                RegressedQueryPattern::FilterOnly => {
                    let reader = counted_flat_reader(
                        &session,
                        buffer![0, 1, 2, 0, 4, 5].into_array(),
                        Arc::clone(&requests),
                    )
                    .await?;
                    let filter = not_eq(root(), lit(0_i32)).bind(reader.dtype())?;
                    let first =
                        reader.filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))?;
                    let second =
                        reader.filter_evaluation(&(3..6), &filter, MaskFuture::new_true(3))?;

                    let (first, second) = futures::join!(first, second);
                    assert_eq!(first?.true_count(), 2);
                    assert_eq!(second?.true_count(), 2);
                }
                RegressedQueryPattern::FilteredProjection => {
                    let reader = counted_flat_reader(
                        &session,
                        buffer![0, 1, 2, 3, 0, 5].into_array(),
                        Arc::clone(&requests),
                    )
                    .await?;
                    let filter = gt(root(), lit(1_i32)).bind(reader.dtype())?;
                    let projection = root().bind(reader.dtype())?;
                    let first_mask =
                        reader.filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))?;
                    let second_mask =
                        reader.filter_evaluation(&(3..6), &filter, MaskFuture::new_true(3))?;
                    let first = reader.projection_evaluation(&(0..3), &projection, first_mask)?;
                    let second = reader.projection_evaluation(&(3..6), &projection, second_mask)?;

                    let (first, second): (VortexResult<ArrayRef>, VortexResult<ArrayRef>) =
                        futures::join!(first, second);
                    assert_arrays_eq!(first?, buffer![2].into_array(), &mut ctx);
                    assert_arrays_eq!(second?, buffer![3, 5].into_array(), &mut ctx);
                }
                RegressedQueryPattern::ComputedProjection => {
                    let projection = checked_add(root(), lit(10_i32));
                    let source = buffer![1, 2, 3, 4, 5, 6].into_array();
                    let expected = source.clone().apply(&projection)?;
                    let reader =
                        counted_flat_reader(&session, source, Arc::clone(&requests)).await?;
                    let projection = projection.bind(reader.dtype())?;
                    let first = reader.projection_evaluation(
                        &(0..3),
                        &projection,
                        MaskFuture::new_true(3),
                    )?;
                    let second = reader.projection_evaluation(
                        &(3..6),
                        &projection,
                        MaskFuture::new_true(3),
                    )?;

                    let (first, second): (VortexResult<ArrayRef>, VortexResult<ArrayRef>) =
                        futures::join!(first, second);
                    assert_arrays_eq!(first?, expected.slice(0..3)?, &mut ctx);
                    assert_arrays_eq!(second?, expected.slice(3..6)?, &mut ctx);
                }
                RegressedQueryPattern::StringFilteredProjection => {
                    let filter = not_eq(root(), lit(Scalar::utf8("", Nullability::Nullable)));
                    let source = VarBinArray::from_iter(
                        [
                            Some(""),
                            Some("abc"),
                            Some("de"),
                            Some(""),
                            Some("fghi"),
                            Some("j"),
                        ],
                        DType::Utf8(Nullability::Nullable),
                    )
                    .into_array();
                    let first_expected = source
                        .slice(0..3)?
                        .filter(Mask::from_iter([false, true, true]))?;
                    let second_expected = source
                        .slice(3..6)?
                        .filter(Mask::from_iter([false, true, true]))?;
                    let reader =
                        counted_flat_reader(&session, source, Arc::clone(&requests)).await?;
                    let filter = filter.bind(reader.dtype())?;
                    let projection = root().bind(reader.dtype())?;
                    let first_mask =
                        reader.filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))?;
                    let second_mask =
                        reader.filter_evaluation(&(3..6), &filter, MaskFuture::new_true(3))?;
                    let first = reader.projection_evaluation(&(0..3), &projection, first_mask)?;
                    let second = reader.projection_evaluation(&(3..6), &projection, second_mask)?;

                    let (first, second): (VortexResult<ArrayRef>, VortexResult<ArrayRef>) =
                        futures::join!(first, second);
                    assert_arrays_eq!(first?, first_expected, &mut ctx);
                    assert_arrays_eq!(second?, second_expected, &mut ctx);
                }
                RegressedQueryPattern::StringFilteredComputedProjection => {
                    let projection = byte_length(root());
                    let filter = not_eq(root(), lit(Scalar::utf8("", Nullability::Nullable)));
                    let source = VarBinArray::from_iter(
                        [
                            Some(""),
                            Some("abc"),
                            Some("de"),
                            Some(""),
                            Some("fghi"),
                            Some("j"),
                        ],
                        DType::Utf8(Nullability::Nullable),
                    )
                    .into_array();
                    let first_expected = source
                        .slice(0..3)?
                        .filter(Mask::from_iter([false, true, true]))?
                        .apply(&projection)?;
                    let second_expected = source
                        .slice(3..6)?
                        .filter(Mask::from_iter([false, true, true]))?
                        .apply(&projection)?;
                    let reader =
                        counted_flat_reader(&session, source, Arc::clone(&requests)).await?;
                    let filter = filter.bind(reader.dtype())?;
                    let projection = projection.bind(reader.dtype())?;
                    let first_mask =
                        reader.filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))?;
                    let second_mask =
                        reader.filter_evaluation(&(3..6), &filter, MaskFuture::new_true(3))?;
                    let first = reader.projection_evaluation(&(0..3), &projection, first_mask)?;
                    let second = reader.projection_evaluation(&(3..6), &projection, second_mask)?;

                    let (first, second): (VortexResult<ArrayRef>, VortexResult<ArrayRef>) =
                        futures::join!(first, second);
                    assert_arrays_eq!(first?, first_expected, &mut ctx);
                    assert_arrays_eq!(second?, second_expected, &mut ctx);
                }
            }

            assert_eq!(requests.load(Ordering::Relaxed), 1);

            Ok(())
        })
    }

    #[test]
    fn flat_expr() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();

            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = gt(root(), lit(3i32)).bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = BoolArray::from_iter([false, false, false, true, true].map(Some));
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[test]
    fn flat_unaligned_row_mask() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(&(2..4), &expr, MaskFuture::new_true(2))
                .unwrap()
                .await
                .unwrap();

            let expected = PrimitiveArray::new(buffer![3i32, 4], Validity::AllValid).into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[test]
    fn flat_reader_releases_decoded_array_after_active_reads_drop() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let requests = Arc::new(AtomicUsize::new(0));
            let reader = counted_flat_reader(
                &session,
                buffer![10, 20, 30, 40].into_array(),
                Arc::clone(&requests),
            )
            .await?;
            let projection = root().bind(reader.dtype())?;
            let flat = reader
                .as_any()
                .downcast_ref::<FlatReader>()
                .vortex_expect("reader must be FlatReader");

            // Full-range read returns the decoded array directly; the weak slot stays live while
            // held and serves an overlapping read without re-requesting the segment.
            let first = reader
                .projection_evaluation(&(0..4), &projection, MaskFuture::new_true(4))?
                .await?;
            assert_eq!(requests.load(Ordering::Relaxed), 1);
            assert!(
                flat.array.is_live(),
                "FlatReader must keep sharing the live decoded array while a caller holds it"
            );

            let second = reader
                .projection_evaluation(&(0..4), &projection, MaskFuture::new_true(4))?
                .await?;
            assert_eq!(requests.load(Ordering::Relaxed), 1);
            assert!(ArrayRef::ptr_eq(&first, &second));
            assert_arrays_eq!(first, buffer![10, 20, 30, 40].into_array(), &mut ctx);
            assert_arrays_eq!(second, buffer![10, 20, 30, 40].into_array(), &mut ctx);
            drop((first, second));

            assert!(
                !flat.array.is_live(),
                "FlatReader must not retain a strong reference after active reads drop"
            );

            // Concurrent subrange reads after drop still share a single segment request and
            // release once dropped.
            let a = reader.projection_evaluation(&(0..2), &projection, MaskFuture::new_true(2))?;
            let b = reader.projection_evaluation(&(2..4), &projection, MaskFuture::new_true(2))?;
            let (a, b) = futures::join!(a, b);
            assert_arrays_eq!(a?, buffer![10, 20].into_array(), &mut ctx);
            assert_arrays_eq!(b?, buffer![30, 40].into_array(), &mut ctx);
            assert_eq!(requests.load(Ordering::Relaxed), 2);
            assert!(
                !flat.array.is_live(),
                "FlatReader must release its weak slot once concurrent reads drop"
            );
            Ok(())
        })
    }

    #[test]
    fn flat_reader_recovers_after_error_and_cancellation() -> VortexResult<()> {
        struct FlakySegments {
            inner: Arc<TestSegments>,
            attempts: Arc<AtomicUsize>,
        }
        impl SegmentSource for FlakySegments {
            fn request(&self, id: SegmentId) -> SegmentFuture {
                let n = self.attempts.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    Box::pin(async { Err(vortex_err!("transient read failure")) })
                } else {
                    self.inner.request(id)
                }
            }
        }

        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array = buffer![1, 2, 3, 4].into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;
            let attempts = Arc::new(AtomicUsize::new(0));
            let flaky: Arc<dyn SegmentSource> = Arc::new(FlakySegments {
                inner: segments,
                attempts: Arc::clone(&attempts),
            });
            let reader = layout.new_reader("".into(), flaky, &session, &Default::default())?;
            let projection = root().bind(reader.dtype())?;

            // First read fails transiently; error must not be cached permanently.
            let err = reader
                .projection_evaluation(&(0..4), &projection, MaskFuture::new_true(4))?
                .await;
            assert!(err.is_err());

            // Dropping an unpolled read (cancellation) must not wedge subsequent reads.
            let cancelled =
                reader.projection_evaluation(&(0..4), &projection, MaskFuture::new_true(4))?;
            drop(cancelled);

            // Follow-up read succeeds cleanly.
            let recovered = reader
                .projection_evaluation(&(0..4), &projection, MaskFuture::new_true(4))?
                .await?;
            assert_arrays_eq!(recovered, buffer![1, 2, 3, 4].into_array(), &mut ctx);
            assert!(attempts.load(Ordering::Relaxed) >= 2);
            Ok(())
        })
    }
}
