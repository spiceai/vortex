// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use futures::FutureExt;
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
use vortex_array::dtype::PType;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_buffer::buffer;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::and;
use vortex_expr::col;
use vortex_expr::eq;
use vortex_expr::gt;
use vortex_expr::lit;
use vortex_expr::lt;
use vortex_expr::root;
use vortex_functions::expr::dynamic;
use vortex_io::runtime::single::block_on;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_scan::row_mask::RowMask;

use super::TaskContext;
use super::conditional_selectivity;
use super::split_exec;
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
use crate::scan::filter::FilterExpr;
use crate::scan::metrics::ScanRecorder;
use crate::scan::metrics::ScanUsage;
use crate::scan::scan_builder::ScanBuilder;
use crate::scan::test::SCAN_SESSION;
use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;
use crate::segments::TestSegments;
use crate::sequence::SequenceId;
use crate::sequence::SequentialArrayStreamExt;
use crate::test::new_session;

struct DeferredReader {
    name: Arc<str>,
    dtype: DType,
    bound: Arc<AtomicI32>,
    pruning_calls: AtomicUsize,
    file_pruning_calls: AtomicUsize,
    file_pruning_update: Option<i32>,
    pending: bool,
}

impl LayoutReader for DeferredReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn row_count(&self) -> u64 {
        1
    }

    fn can_prune_file(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        self.file_pruning_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(value) = self.file_pruning_update {
            self.bound.store(value, Ordering::Relaxed);
            return Ok(true);
        }
        Ok(false)
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        _split_range: &SplitRange,
        _splits: &mut RowSplits,
    ) -> VortexResult<()> {
        unreachable!("these tests construct split tasks directly")
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        self.pruning_calls.fetch_add(1, Ordering::Relaxed);
        if self.pending {
            return Ok(MaskFuture::new(mask.len(), futures::future::pending()));
        }
        let reject = self.bound.load(Ordering::Relaxed) > 100;
        let bound = Arc::clone(&self.bound);
        Ok(MaskFuture::new(mask.len(), async move {
            bound.store(200, Ordering::Relaxed);
            Ok(if reject {
                Mask::new_false(mask.len())
            } else {
                mask
            })
        }))
    }

    fn filter_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        _mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        unreachable!("statistics reject the updated predicate")
    }

    fn projection_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        _mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        Ok(Box::pin(futures::future::pending()))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Returns `value > bound`, where `bound` starts at 50, and a reader that shares `bound`.
fn dynamic_fixture(
    pending: bool,
    file_pruning_update: Option<i32>,
) -> VortexResult<(BoundExpression, DeferredReader)> {
    let bound = Arc::new(AtomicI32::new(50));
    let value = Arc::clone(&bound);
    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let predicate = dynamic(
        CompareOperator::Gt,
        move || Some(value.load(Ordering::Relaxed).into()),
        dtype.clone(),
        true,
        root(),
    )
    .bind(&dtype)?;
    let reader = DeferredReader {
        name: Arc::from("deferred"),
        dtype,
        bound,
        pruning_calls: AtomicUsize::new(0),
        file_pruning_calls: AtomicUsize::new(0),
        file_pruning_update,
        pending,
    };
    Ok((predicate, reader))
}

#[rstest::rstest]
#[case::dynamic_update(false, 1, 2)]
#[case::cancellation(true, 0, 1)]
fn scan_counters_after_deferred_pruning(
    #[case] pending: bool,
    #[case] pruned: u64,
    #[case] pruning_calls: usize,
) -> VortexResult<()> {
    let (predicate, reader) = dynamic_fixture(pending, None)?;
    let reader = Arc::new(reader);
    let usage = Arc::new(ScanUsage::default());
    let ctx = Arc::new(TaskContext {
        filter: Some(Arc::new(FilterExpr::new(predicate))),
        reader: Arc::<DeferredReader>::clone(&reader),
        projection: BoundExpression::new_root(reader.dtype.clone()),
        session: SCAN_SESSION.clone(),
        recorder: ScanRecorder::new(Some(Arc::clone(&usage)), None),
    });
    let task = split_exec(&ctx, RowMask::new(0, Mask::new_true(1)))?;
    assert_eq!(usage.snapshot().splits_attempted, 0);
    if pending {
        assert!(task.now_or_never().is_none());
    } else {
        assert!(futures::executor::block_on(task)?.is_none());
    }
    assert_eq!(usage.snapshot().splits_attempted, 1);
    assert_eq!(usage.snapshot().splits_pruned, pruned);
    assert_eq!(usage.snapshot().splits_empty_after_predicate, 0);
    assert_eq!(reader.pruning_calls.load(Ordering::Relaxed), pruning_calls);
    assert_eq!(
        reader.file_pruning_calls.load(Ordering::Relaxed),
        pruning_calls
    );
    Ok(())
}

#[test]
fn selectivity_is_relative_to_the_input_mask() {
    assert_eq!(conditional_selectivity(20, 5), 0.25);
}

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
fn deferred_projection_reuses_filtered_flat_segment_and_releases_after_split() -> VortexResult<()> {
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
        let reader = layout.new_reader("table".into(), source, &session, &Default::default())?;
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
        let reader = layout.new_reader("table".into(), source, &session, &Default::default())?;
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
fn deferred_projection_reuses_filtered_dict_segments_and_releases_after_split() -> VortexResult<()>
{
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
        let reader = layout.new_reader("dict".into(), counting, &session, &Default::default())?;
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
