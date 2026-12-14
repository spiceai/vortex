// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Split scanning task implementation.

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use bit_vec::BitVec;
use futures::FutureExt;
use futures::future::BoxFuture;
use vortex_array::ArrayRef;
use vortex_array::MaskFuture;
use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_scan::row_mask::RowMask;

use crate::LayoutReaderRef;
use crate::layouts::FilterArrayPin;
use crate::scan::filter::FilterExpr;

/// A future resolving to the projected rows of one split, or `None` when it selects no rows.
pub(crate) type SplitFuture = BoxFuture<'static, VortexResult<Option<ArrayRef>>>;

/// Logic for executing a single split reading task.
/// N.B. read_mask should be evaluated against all_false() before calling this
/// method to avoid creating an empty task.
///
/// # Task execution flow
///
/// First, the task's row range (split) is intersected with the global file row-range requested,
/// if any.
///
/// The intersected row range is then further reduced via expression-based pruning. After pruning
/// has eliminated more blocks, the full filter is executed over the remainder of the split.
///
/// This mask is then provided to the reader to perform a filtered projection over the split data,
/// yielding the projected array (or `None` when the split selects no rows).
pub(crate) fn split_exec(ctx: &TaskContext, read_mask: RowMask) -> VortexResult<SplitFuture> {
    let row_range = read_mask.row_range();
    let row_mask = read_mask.mask().clone();

    let Some(filter) = ctx.filter.as_ref() else {
        return split_projection(ctx, &row_range, row_mask);
    };
    let filter_pin = FilterArrayPin::new();
    let filter_mask = build_filter_mask(
        &ctx.reader,
        filter,
        &row_range,
        row_mask,
        filter_pin.clone(),
    );

    // Construct the projection before the filter has run so the reader can prefetch its I/O.
    let projection =
        ctx.reader
            .projection_evaluation(&row_range, &ctx.projection, filter_mask.clone())?;
    Ok(async move {
        if filter_mask.await?.all_false() {
            return Ok(None);
        }
        let result = projection.await.map(Some);
        drop(filter_pin);
        result
    }
    .boxed())
}

/// Project the rows selected by an already-evaluated `mask`.
pub(crate) fn split_projection(
    ctx: &TaskContext,
    row_range: &Range<u64>,
    mask: Mask,
) -> VortexResult<SplitFuture> {
    if mask.all_false() {
        return Ok(futures::future::ready(Ok(None)).boxed());
    }
    let projection =
        ctx.reader
            .projection_evaluation(row_range, &ctx.projection, MaskFuture::ready(mask))?;
    Ok(projection.map(|array| array.map(Some)).boxed())
}

/// Build the filtered mask for a split.
///
/// The pruning and filter evaluations are constructed OUTSIDE the returned future on purpose:
/// registering these row ranges eagerly is a hint to the IO system that we want to start
/// prefetching the IO for this split.
fn build_filter_mask(
    reader: &LayoutReaderRef,
    filter: &Arc<FilterExpr>,
    row_range: &Range<u64>,
    row_mask: Mask,
    filter_pin: FilterArrayPin,
) -> MaskFuture {
    let reader = Arc::clone(reader);
    let filter = Arc::clone(filter);
    let filter_row_range = row_range.clone();
    MaskFuture::new(row_mask.len(), async move {
        let mut mask = row_mask;
        let mut dynamic_versions = vec![None; filter.conjuncts().len()];

        // TODO(ngates): we could use FuturedUnordered to intersect the masks in parallel.
        for (idx, conjunct) in filter.conjuncts().iter().enumerate() {
            if mask.all_false() {
                return Ok(mask);
            }

            // Store the latest version of the dynamic expression prior to pruning.
            // We will re-run the pruning later if the version has changed in the meantime.
            dynamic_versions[idx] = filter.dynamic_updates(idx).map(|du| du.version());

            let conjunct_mask = reader
                .pruning_evaluation(&filter_row_range, conjunct, mask.clone())?
                .await?;
            mask = mask.bitand(&conjunct_mask);
        }

        // Now we loop through the conjuncts in the preferred order and evaluate them.
        let mut remaining = BitVec::from_elem(filter.conjuncts().len(), true);
        while let Some(idx) = filter.next_conjunct(&remaining) {
            remaining.set(idx, false);
            if mask.all_false() {
                return Ok(mask);
            }

            let conjunct = &filter.conjuncts()[idx];

            // If the dynamic expression has changed since pruning, re-run the pruning.
            // Store the dynamic update once to avoid TOCTOU race condition.
            let current_version = filter.dynamic_updates(idx).map(|du| du.version());
            if let Some(dv) = current_version
                && dynamic_versions[idx].is_none_or(|v| v < dv)
            {
                // The dynamic expression has changed, re-run the pruning.
                dynamic_versions[idx] = Some(dv);
                let conjunct_mask = reader
                    .pruning_evaluation(&filter_row_range, conjunct, mask.clone())?
                    .await?;
                mask = mask.bitand(&conjunct_mask);
            }
            if mask.all_false() {
                return Ok(mask);
            }

            let input_true_count = mask.true_count();
            let conjunct_mask = filter_pin
                .record(reader.filter_evaluation(
                    &filter_row_range,
                    conjunct,
                    MaskFuture::ready(mask),
                )?)
                .await?;
            filter.report_selectivity(
                idx,
                conditional_selectivity(input_true_count, conjunct_mask.true_count()),
            );

            // Filter evaluations return a mask already intersected with the input mask.
            mask = conjunct_mask;
        }

        Ok(mask)
    })
}

fn conditional_selectivity(input_true_count: usize, output_true_count: usize) -> f64 {
    debug_assert!(input_true_count > 0);
    debug_assert!(output_true_count <= input_true_count);
    output_true_count as f64 / input_true_count as f64
}

/// Information needed to execute a single split task.
///
/// Row selection is evaluated before creating a split task so it's not included.
pub(crate) struct TaskContext {
    /// The shared filter expression.
    pub(crate) filter: Option<Arc<FilterExpr>>,
    /// The layout reader.
    pub(crate) reader: LayoutReaderRef,
    /// The projection expression to apply to gather the scanned rows.
    pub(crate) projection: BoundExpression,
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::TryStreamExt;
    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldMask;
    use vortex_array::dtype::Nullability;
    use vortex_array::expr::BoundExpression;
    use vortex_array::expr::and;
    use vortex_array::expr::col;
    use vortex_array::expr::eq;
    use vortex_array::expr::gt;
    use vortex_array::expr::lit;
    use vortex_array::expr::lt;
    use vortex_array::expr::root;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;

    use super::conditional_selectivity;
    use crate::ArrayFuture;
    use crate::LayoutReader;
    use crate::LayoutReaderRef;
    use crate::LayoutStrategy;
    use crate::RowSplits;
    use crate::SplitRange;
    use crate::layouts::FilterArrayPin;
    use crate::layouts::dict::writer::DictLayoutOptions;
    use crate::layouts::dict::writer::DictStrategy;
    use crate::layouts::flat::FlatReader;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::layouts::struct_::writer::StructStrategy;
    use crate::scan::scan_builder::ScanBuilder;
    use crate::segments::SegmentFuture;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    struct CountingSegments {
        inner: Arc<TestSegments>,
        requests: Arc<AtomicUsize>,
    }

    impl SegmentSource for CountingSegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.requests.fetch_add(1, Ordering::Relaxed);
            self.inner.request(id)
        }
    }

    struct DeferredProjectionReader {
        inner: LayoutReaderRef,
    }

    impl LayoutReader for DeferredProjectionReader {
        fn name(&self) -> &Arc<str> {
            self.inner.name()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn dtype(&self) -> &DType {
            self.inner.dtype()
        }

        fn row_count(&self) -> u64 {
            self.inner.row_count()
        }

        fn register_splits(
            &self,
            field_mask: &[FieldMask],
            split_range: &SplitRange,
            splits: &mut RowSplits,
        ) -> VortexResult<()> {
            self.inner.register_splits(field_mask, split_range, splits)
        }

        fn pruning_evaluation(
            &self,
            row_range: &Range<u64>,
            expr: &BoundExpression,
            mask: Mask,
        ) -> VortexResult<MaskFuture> {
            self.inner.pruning_evaluation(row_range, expr, mask)
        }

        fn filter_evaluation(
            &self,
            row_range: &Range<u64>,
            expr: &BoundExpression,
            mask: MaskFuture,
        ) -> VortexResult<MaskFuture> {
            self.inner.filter_evaluation(row_range, expr, mask)
        }

        fn projection_evaluation(
            &self,
            row_range: &Range<u64>,
            expr: &BoundExpression,
            mask: MaskFuture,
        ) -> VortexResult<ArrayFuture> {
            let inner = Arc::clone(&self.inner);
            let row_range = row_range.clone();
            let expr = expr.clone();
            Ok(Box::pin(async move {
                let mask = mask.await?;
                inner
                    .projection_evaluation(&row_range, &expr, MaskFuture::ready(mask))?
                    .await
            }))
        }
    }

    #[test]
    fn selectivity_is_relative_to_the_input_mask() {
        assert_eq!(conditional_selectivity(20, 5), 0.25);
    }

    #[test]
    fn deferred_projection_reuses_filtered_flat_segment_and_releases_after_split()
    -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            let table = StructArray::try_new(
                ["id", "v"].into(),
                vec![
                    buffer![1i32, 2, 3, 4, 5].into_array(),
                    buffer![10i32, 20, 30, 20, 50].into_array(),
                ],
                5,
                Validity::NonNullable,
            )?
            .into_array();

            let layout = StructStrategy::new(
                Arc::new(FlatLayoutStrategy::default()),
                Arc::new(FlatLayoutStrategy::default()),
            )
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                table.to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await?;

            let requests = Arc::new(AtomicUsize::new(0));
            let source: Arc<dyn SegmentSource> = Arc::new(CountingSegments {
                inner: Arc::clone(&segments),
                requests: Arc::clone(&requests),
            });
            let reader =
                layout.new_reader("table".into(), source, &session, &Default::default())?;
            let deferred: LayoutReaderRef = Arc::new(DeferredProjectionReader {
                inner: Arc::clone(&reader),
            });

            // Filter on `v` and project both `id` and `v`: each column segment must be fetched
            // once even though `DeferredProjectionReader` defers projection setup past the filter.
            let filter = eq(col("v"), lit(20i32)).bind(deferred.dtype())?;
            let projection = root().bind(deferred.dtype())?;
            let batches: Vec<_> = ScanBuilder::new(session.clone(), Arc::clone(&deferred))
                .with_filter(filter)
                .with_projection(projection.clone())
                .into_stream()?
                .try_collect()
                .await?;
            assert_eq!(batches.len(), 1);
            let expected = StructArray::try_new(
                ["id", "v"].into(),
                vec![
                    buffer![2i32, 4].into_array(),
                    buffer![20i32, 20].into_array(),
                ],
                2,
                Validity::NonNullable,
            )?
            .into_array();
            assert_arrays_eq!(batches[0], expected, &mut ctx);
            assert_eq!(
                requests.load(Ordering::Relaxed),
                2,
                "filtered+projected column `v` must be read once, plus `id` once"
            );
            drop(batches);

            // A follow-up scan must re-request `v`, proving the pin released after the split.
            let no_match = eq(col("v"), lit(999i32)).bind(deferred.dtype())?;
            let empty: Vec<_> = ScanBuilder::new(session.clone(), Arc::clone(&deferred))
                .with_filter(no_match)
                .with_projection(projection)
                .into_stream()?
                .try_collect()
                .await?;
            assert!(empty.is_empty());
            assert_eq!(
                requests.load(Ordering::Relaxed),
                3,
                "rejected split must re-fetch only `v` (proving release) and skip `id`"
            );
            Ok(())
        })
    }

    #[test]
    fn multi_conjunct_filter_reuses_same_flat_segment() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            let table = StructArray::try_new(
                ["id", "v"].into(),
                vec![
                    buffer![1i32, 2, 3, 4, 5].into_array(),
                    buffer![10i32, 20, 30, 40, 50].into_array(),
                ],
                5,
                Validity::NonNullable,
            )?
            .into_array();

            let layout = StructStrategy::new(
                Arc::new(FlatLayoutStrategy::default()),
                Arc::new(FlatLayoutStrategy::default()),
            )
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                table.to_array_stream().sequenced(ptr),
                eof,
                &session,
            )
            .await?;

            let requests = Arc::new(AtomicUsize::new(0));
            let source: Arc<dyn SegmentSource> = Arc::new(CountingSegments {
                inner: Arc::clone(&segments),
                requests: Arc::clone(&requests),
            });
            let reader =
                layout.new_reader("table".into(), source, &session, &Default::default())?;
            let deferred: LayoutReaderRef = Arc::new(DeferredProjectionReader { inner: reader });

            let filter =
                and(gt(col("v"), lit(10i32)), lt(col("v"), lit(40i32))).bind(deferred.dtype())?;
            let projection = root().bind(deferred.dtype())?;
            let batches: Vec<_> = ScanBuilder::new(session.clone(), deferred)
                .with_filter(filter)
                .with_projection(projection)
                .into_stream()?
                .try_collect()
                .await?;
            assert_eq!(batches.len(), 1);
            let expected = StructArray::try_new(
                ["id", "v"].into(),
                vec![
                    buffer![2i32, 3].into_array(),
                    buffer![20i32, 30].into_array(),
                ],
                2,
                Validity::NonNullable,
            )?
            .into_array();
            assert_arrays_eq!(batches[0], expected, &mut ctx);
            assert_eq!(
                requests.load(Ordering::Relaxed),
                2,
                "two conjuncts on `v` plus projecting `v` must fetch `v` once and `id` once"
            );
            Ok(())
        })
    }

    #[test]
    fn deferred_projection_reuses_filtered_dict_segments_and_releases_after_split()
    -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();

            let source = VarBinArray::from_iter(
                (0..16)
                    .flat_map(|_| ["alpha", "beta", "gamma", "delta"])
                    .map(Some),
                DType::Utf8(Nullability::NonNullable),
            )
            .into_array();
            let strategy = DictStrategy::new(
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                FlatLayoutStrategy::default(),
                DictLayoutOptions::default(),
                Arc::new(
                    BtrBlocksCompressorBuilder::from_session(&session)
                        .unrestricted()
                        .build(),
                ),
            );
            let layout = strategy
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments),
                    source.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;

            let requests = Arc::new(AtomicUsize::new(0));
            let counting: Arc<dyn SegmentSource> = Arc::new(CountingSegments {
                inner: Arc::clone(&segments),
                requests: Arc::clone(&requests),
            });
            let reader =
                layout.new_reader("dict".into(), counting, &session, &Default::default())?;
            let deferred: LayoutReaderRef = Arc::new(DeferredProjectionReader {
                inner: Arc::clone(&reader),
            });

            let filter = eq(root(), lit("beta")).bind(deferred.dtype())?;
            let projection = root().bind(deferred.dtype())?;
            let batches: Vec<_> = ScanBuilder::new(session.clone(), Arc::clone(&deferred))
                .with_filter(filter)
                .with_projection(projection.clone())
                .into_stream()?
                .try_collect()
                .await?;
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].len(), 16);
            let expected = VarBinArray::from_iter(
                std::iter::repeat_n(Some("beta"), 16),
                DType::Utf8(Nullability::NonNullable),
            )
            .into_array();
            assert_arrays_eq!(batches[0], expected, &mut ctx);
            assert_eq!(
                requests.load(Ordering::Relaxed),
                2,
                "filtered+projected DictReader must fetch values and codes once each"
            );
            drop(batches);

            // Subsequent scan re-fetches both segments, proving release after the split.
            let filter2 = eq(root(), lit("gamma")).bind(deferred.dtype())?;
            let batches2: Vec<_> = ScanBuilder::new(session.clone(), deferred)
                .with_filter(filter2)
                .with_projection(projection)
                .into_stream()?
                .try_collect()
                .await?;
            assert_eq!(batches2.len(), 1);
            assert_eq!(batches2[0].len(), 16);
            assert_eq!(requests.load(Ordering::Relaxed), 4);
            Ok(())
        })
    }

    #[test]
    fn filter_array_pin_only_retains_recorded_filter_columns_until_dropped() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let segments_v = Arc::new(TestSegments::default());
            let segments_id = Arc::new(TestSegments::default());
            let (ptr_v, eof_v) = SequenceId::root().split();
            let (ptr_id, eof_id) = SequenceId::root().split();

            let layout_v = FlatLayoutStrategy::default()
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments_v),
                    buffer![10i32, 20, 30, 40]
                        .into_array()
                        .to_array_stream()
                        .sequenced(ptr_v),
                    eof_v,
                    &session,
                )
                .await?;
            let layout_id = FlatLayoutStrategy::default()
                .write_stream(
                    ArrayContext::empty().into(),
                    Arc::<TestSegments>::clone(&segments_id),
                    buffer![1i32, 2, 3, 4]
                        .into_array()
                        .to_array_stream()
                        .sequenced(ptr_id),
                    eof_id,
                    &session,
                )
                .await?;

            let req_v = Arc::new(AtomicUsize::new(0));
            let req_id = Arc::new(AtomicUsize::new(0));
            let reader_v = layout_v.new_reader(
                "v".into(),
                Arc::new(CountingSegments {
                    inner: segments_v,
                    requests: Arc::clone(&req_v),
                }),
                &session,
                &Default::default(),
            )?;
            let reader_id = layout_id.new_reader(
                "id".into(),
                Arc::new(CountingSegments {
                    inner: segments_id,
                    requests: Arc::clone(&req_id),
                }),
                &session,
                &Default::default(),
            )?;
            let flat_v = reader_v
                .as_any()
                .downcast_ref::<FlatReader>()
                .vortex_expect("FlatReader");
            let flat_id = reader_id
                .as_any()
                .downcast_ref::<FlatReader>()
                .vortex_expect("FlatReader");

            let pin = FilterArrayPin::new();
            let pred = gt(root(), lit(15i32)).bind(reader_v.dtype())?;
            let mask = pin
                .record(reader_v.filter_evaluation(&(0..4), &pred, MaskFuture::new_true(4))?)
                .await?;
            assert_eq!(req_v.load(Ordering::Relaxed), 1);
            assert!(
                flat_v.is_array_live(),
                "filtered column must stay live while FilterArrayPin is held"
            );

            // Projection runs outside `pin.record(...)`: `v` reuses its pinned array while
            // output-only `id` is not added to `pin`.
            let proj_v = reader_v
                .projection_evaluation(
                    &(0..4),
                    &root().bind(reader_v.dtype())?,
                    MaskFuture::ready(mask.clone()),
                )?
                .await?;
            let proj_id = reader_id
                .projection_evaluation(
                    &(0..4),
                    &root().bind(reader_id.dtype())?,
                    MaskFuture::ready(mask),
                )?
                .await?;
            assert_eq!(req_v.load(Ordering::Relaxed), 1);
            assert_eq!(req_id.load(Ordering::Relaxed), 1);
            drop((proj_v, proj_id));

            assert!(
                !flat_id.is_array_live(),
                "output-only projected column must not be retained by FilterArrayPin"
            );
            assert!(
                flat_v.is_array_live(),
                "filtered column stays pinned until FilterArrayPin drops"
            );

            drop(pin);
            assert!(
                !flat_v.is_array_live(),
                "filtered column must release immediately when FilterArrayPin drops"
            );
            Ok(())
        })
    }
}
