// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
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
}

impl FlatReader {
    pub(crate) fn new(
        layout: FlatLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            name,
            segment_source,
            inner: Arc::new(FlatReaderInner { layout, session }),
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
            let mut array = mark_pending_wait(array).await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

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

            Ok(array_mask)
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
            let mask = mask.await?;
            if mask.all_false() {
                return Canonical::try_empty(expr.dtype()).map(IntoArray::into_array);
            }

            let mut array = mark_pending_wait(array).await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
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
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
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
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;
    use vortex_session::registry::ReadContext;

    use super::FlatReader;
    use crate::LayoutReaderRef;
    use crate::LayoutStrategy;
    use crate::layouts::flat::FlatLayout;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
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
