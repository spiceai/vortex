// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp;
use std::iter;
use std::ops::Range;
use std::sync::Arc;
use std::task::Poll;

use futures::Future;
use futures::FutureExt;
use futures::Stream;
use futures::StreamExt;
use futures::future;
use futures::future::BoxFuture;
use futures::ready;
use futures::stream;
use futures::stream::BoxStream;
use itertools::Either;
use itertools::Itertools;
use vortex_array::ArrayRef;
use vortex_array::dtype::DType;
use vortex_array::expr::BoundExpression;
use vortex_array::iter::ArrayIterator;
use vortex_array::iter::ArrayIteratorAdapter;
use vortex_array::stream::ArrayStream;
use vortex_array::stream::ArrayStreamAdapter;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::session::RuntimeSessionExt;
use vortex_scan::row_mask::RowMask;
use vortex_scan::selection::Selection;
use vortex_session::VortexSession;

use crate::LayoutReaderRef;
use crate::scan::filter::FilterExpr;
use crate::scan::limit::RowLimit;
use crate::scan::limit::ScanLimit;
use crate::scan::scan_builder::SplitConcurrency;
use crate::scan::split_gate::DecodePermit;
use crate::scan::split_gate::GatedSplit;
use crate::scan::split_gate::SplitGate;
use crate::scan::splits::Splits;
use crate::scan::tasks::SplitFuture;
use crate::scan::tasks::TaskContext;
use crate::scan::tasks::split_exec;
use crate::scan::tasks::split_projection;

/// A projected subset (by indices, range, and filter) of rows from a Vortex data source.
///
/// The method of this struct enable, possibly concurrent, scanning of multiple row ranges of this
/// data source.
pub struct RepeatedScan<A> {
    session: VortexSession,
    layout_reader: LayoutReaderRef,
    projection: BoundExpression,
    filter: Option<BoundExpression>,
    ordered: bool,
    /// Optionally read a subset of the rows in the file.
    row_range: Option<Range<u64>>,
    /// The selection mask to apply to the selected row range.
    selection: Selection,
    /// The natural splits of the file.
    splits: Splits,
    /// How many splits to make progress on concurrently.
    concurrency: SplitConcurrency,
    /// Splits allowed in flight beyond `concurrency`, see
    /// [`ScanBuilder::with_split_io_overlap`](crate::scan::scan_builder::ScanBuilder::with_split_io_overlap).
    max_splits_in_flight: Option<usize>,
    /// Function to apply to each [`ArrayRef`] within the spawned split tasks.
    map_fn: MapFn<A>,
    /// Maximal number of rows to read (after filtering).
    limit: Option<ScanLimit>,
    /// The dtype of the projected arrays.
    dtype: DType,
}

/// A function applied to each projected split array.
type MapFn<A> = Arc<dyn Fn(ArrayRef) -> VortexResult<A> + Send + Sync>;

impl RepeatedScan<ArrayRef> {
    pub fn execute_array_iter<B: BlockingRuntime>(
        &self,
        row_range: Option<Range<u64>>,
        runtime: &B,
    ) -> VortexResult<impl ArrayIterator + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream(row_range)?;
        let iter = runtime.block_on_stream(stream);
        Ok(ArrayIteratorAdapter::new(dtype, iter))
    }

    pub fn execute_array_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<impl ArrayStream + Send + 'static> {
        let dtype = self.dtype.clone();
        let stream = self.execute_stream(row_range)?;
        Ok(ArrayStreamAdapter::new(dtype, stream))
    }
}

impl<A: 'static + Send> RepeatedScan<A> {
    /// Create split futures for an executor that schedules its own scan work.
    ///
    /// No tasks are spawned. Each future returns the mapped split, or `None` when its split is
    /// filtered out. The futures may be polled independently in any order.
    ///
    /// Scans with row limits must use [`Self::execute_stream`] so the scan can coordinate the
    /// limit across splits.
    ///
    /// Every split's reads are registered when its future is built, so the configured
    /// concurrency does not bound this. Prefer [`Self::execute_stream`], which builds the same
    /// tasks lazily so that the concurrency bounds how many splits have reads in flight.
    pub fn execute(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<Vec<BoxFuture<'static, VortexResult<Option<A>>>>> {
        if self.limit.is_some() {
            vortex_bail!("Split futures do not support row limits; use a scan stream or iterator");
        }

        let ctx = self.task_context();
        self.split_masks(row_range)
            .map(|row_mask| Ok(map_split(split_exec(&ctx, row_mask)?, &self.map_fn)))
            .collect()
    }

    pub fn dtype(&self) -> &DType {
        &self.dtype
    }

    /// Constructor just to allow `scan_builder` to create a `RepeatedScan`.
    #[expect(
        clippy::too_many_arguments,
        reason = "all arguments are needed for scan construction"
    )]
    pub(crate) fn new(
        session: VortexSession,
        layout_reader: LayoutReaderRef,
        projection: BoundExpression,
        filter: Option<BoundExpression>,
        ordered: bool,
        row_range: Option<Range<u64>>,
        selection: Selection,
        splits: Splits,
        concurrency: SplitConcurrency,
        max_splits_in_flight: Option<usize>,
        map_fn: MapFn<A>,
        limit: Option<ScanLimit>,
        dtype: DType,
    ) -> Self {
        Self {
            session,
            layout_reader,
            projection,
            filter,
            ordered,
            row_range,
            selection,
            splits,
            concurrency,
            max_splits_in_flight,
            map_fn,
            limit,
            dtype,
        }
    }

    fn task_context(&self) -> Arc<TaskContext> {
        Arc::new(TaskContext {
            filter: self
                .filter
                .clone()
                .map(|filter| Arc::new(FilterExpr::new(filter))),
            reader: Arc::clone(&self.layout_reader),
            projection: self.projection.clone(),
        })
    }

    fn split_ranges(&self, row_range: Option<Range<u64>>) -> Vec<Range<u64>> {
        let selection_range: Option<Range<u64>> = match &self.selection {
            Selection::IncludeByIndex(buf) if !buf.is_empty() => {
                Some(buf[0]..buf[buf.len() - 1] + 1)
            }
            Selection::IncludeRoaring(roaring) if !roaring.is_empty() => {
                Some(roaring.min().vortex_expect("empty")..roaring.max().vortex_expect("empty") + 1)
            }
            _ => None,
        };
        let row_range = intersect_ranges(self.row_range.as_ref(), row_range);
        let row_range = intersect_ranges(row_range.as_ref(), selection_range);

        match &self.splits {
            Splits::Natural(vec) => {
                debug_assert!(vec.is_sorted());
                let splits_iter = match row_range {
                    None => Either::Left(vec.iter().copied()),
                    Some(range) => {
                        if range.is_empty() {
                            return Vec::new();
                        }
                        let lo = vec.partition_point(|&x| x <= range.start);
                        let hi = vec.partition_point(|&x| x < range.end);
                        Either::Right(
                            iter::once(range.start)
                                .chain(vec[lo..hi].iter().copied())
                                .chain(iter::once(range.end)),
                        )
                    }
                };

                splits_iter
                    .tuple_windows()
                    .map(|(start, end)| start..end)
                    .collect()
            }
            Splits::Ranges(ranges) => match row_range {
                None => ranges.to_vec(),
                Some(range) => {
                    if range.is_empty() {
                        return Vec::new();
                    }
                    ranges
                        .iter()
                        .filter_map(move |r| {
                            let start = cmp::max(r.start, range.start);
                            let end = cmp::min(r.end, range.end);
                            (start < end).then_some(start..end)
                        })
                        .collect()
                }
            },
        }
    }

    /// The non-empty row masks of the splits within `row_range`, in split order.
    fn split_masks(&self, row_range: Option<Range<u64>>) -> impl Iterator<Item = RowMask> + '_ {
        self.split_ranges(row_range)
            .into_iter()
            .filter(|range| range.start < range.end)
            .map(|range| self.selection.row_mask(&range))
            .filter(|row_mask| !row_mask.mask().all_false())
    }

    /// Execute the scan over `row_range` as a stream of the mapped split arrays.
    ///
    /// The stream ends after yielding its first error.
    pub fn execute_stream(
        &self,
        row_range: Option<Range<u64>>,
    ) -> VortexResult<BoxStream<'static, VortexResult<A>>> {
        let concurrency = self.concurrency.effective();
        let handle = self.session.handle();
        let ordered = self.ordered;
        let ctx = self.task_context();

        // Only an unordered scan can overlap I/O: see `ScanBuilder::with_split_io_overlap`.
        let gate = match self.max_splits_in_flight {
            Some(max) if !ordered && max > concurrency => Some((SplitGate::new(concurrency), max)),
            _ => None,
        };

        let map_fn = &self.map_fn;

        let arrays = match self.limit.as_ref().map(ScanLimit::budget) {
            // With a filter, a split's output row count is unknown until its filter has run.
            // Splits therefore filter and project ahead of the consumer, and the rows they
            // return are taken from the limit as they are emitted, discarding the excess. Split
            // tasks are built lazily so that no new splits start once the budget is spent. The
            // map function needs the trimmed arrays, so it runs in a second stage of CPU tasks.
            Some(limit) if ctx.filter.is_some() => {
                let gate = limit.clone();
                let selection = self.selection.clone();
                let split_handle = handle.clone();
                let tasks = stream::iter(self.split_ranges(row_range))
                    .take_while(move |_| future::ready(!gate.is_exhausted()))
                    .map(move |row_range| {
                        let ctx = Arc::clone(&ctx);
                        let selection = selection.clone();
                        split_handle.spawn_nested(move |handle| async move {
                            let task = handle
                                .spawn_cpu(move || {
                                    let row_mask = selection.row_mask(&row_range);
                                    if row_mask.mask().all_false() {
                                        return Ok(None);
                                    }
                                    split_exec(&ctx, row_mask).map(Some)
                                })
                                .await?;
                            match task {
                                Some(task) => task.await,
                                None => Ok(None),
                            }
                        })
                    });
                let map_fn = Arc::clone(map_fn);
                let arrays = buffer(tasks, ordered, concurrency)
                    .filter_map(|array| future::ready(array.transpose()))
                    .boxed();
                let mapped = limit_rows(arrays, limit).map(move |array| {
                    let map_fn = Arc::clone(&map_fn);
                    handle.spawn_cpu(move || map_fn(array?))
                });
                buffer(mapped, ordered, concurrency)
            }
            limit => {
                // Split tasks are built lazily, one at a time as the buffer below admits them,
                // and each in its own task rather than on the caller's poll. Constructing a task
                // registers its reads with the I/O system, so building every task up front
                // would register every split's reads before the first is polled, and the
                // configured concurrency would bound execution but not the reads in flight.
                // Construction can also walk the layout, which must not block the poller.
                //
                // Without a filter, selected row counts are exact, so a limit is reserved here,
                // on the poll and in split order, before the split's task is spawned. That is
                // mask arithmetic only.
                let selection = self.selection.clone();
                let mut ranges = self.split_ranges(row_range).into_iter();
                let work = iter::from_fn(move || {
                    loop {
                        let range = ranges.next()?;
                        if range.start >= range.end {
                            continue;
                        }
                        let row_mask = selection.row_mask(&range);
                        if row_mask.mask().all_false() {
                            continue;
                        }
                        return match &limit {
                            Some(limit) if limit.is_exhausted() => None,
                            Some(limit) => {
                                let mask = limit.limit(row_mask.mask().clone());
                                Some(SplitWork::Projection(row_mask.row_range(), mask))
                            }
                            None => Some(SplitWork::Exec(row_mask)),
                        };
                    }
                });
                let map_fn = Arc::clone(map_fn);
                let split_gate = gate.as_ref().map(|(gate, _)| Arc::clone(gate));
                let tasks = stream::iter(work).map(move |work| {
                    let ctx = Arc::clone(&ctx);
                    let map_fn = Arc::clone(&map_fn);
                    // Build the split inside its admitted task so its reads register only once
                    // admitted; a separate `spawn_cpu` is a second task on the same Tokio pool.
                    let split = async move {
                        let task = match work {
                            SplitWork::Exec(row_mask) => split_exec(&ctx, row_mask),
                            SplitWork::Projection(row_range, mask) => {
                                split_projection(&ctx, &row_range, mask)
                            }
                        }?;
                        map_split(task, &map_fn).await
                    };
                    match &split_gate {
                        Some(gate) => handle
                            .spawn(GatedSplit::new(split, Arc::clone(gate)))
                            .boxed(),
                        None => handle
                            .spawn(split.map(|output| (output, None::<DecodePermit>)))
                            .boxed(),
                    }
                });
                let in_flight = gate.as_ref().map_or(concurrency, |(_, max)| *max);
                // The permit of a finished split travels with its output and is dropped when the
                // output leaves the stream.
                buffer(tasks, ordered, in_flight)
                    .filter_map(|(array, permit)| {
                        drop(permit);
                        future::ready(array.transpose())
                    })
                    .boxed()
            }
        };

        Ok(stop_on_error(arrays))
    }
}

/// What one split of an unfiltered or limit-free scan has to do once it is admitted.
enum SplitWork {
    /// Filter (if any) and project the rows of the mask.
    Exec(RowMask),
    /// Project exactly the rows of a mask whose limit was already reserved.
    Projection(Range<u64>, vortex_mask::Mask),
}

/// Apply `map_fn` to a split's array within the split's task.
fn map_split<A: 'static + Send>(
    task: SplitFuture,
    map_fn: &MapFn<A>,
) -> BoxFuture<'static, VortexResult<Option<A>>> {
    let map_fn = Arc::clone(map_fn);
    task.map(move |array| array?.map(|array| map_fn(array)).transpose())
        .boxed()
}

/// Trim arrays to the budget and drop upstream work as soon as it is exhausted.
fn limit_rows(
    arrays: BoxStream<'static, VortexResult<ArrayRef>>,
    limit: RowLimit,
) -> BoxStream<'static, VortexResult<ArrayRef>> {
    let mut arrays = Some(arrays);
    stream::poll_fn(move |cx| {
        loop {
            if limit.is_exhausted() {
                arrays = None;
            }
            let Some(stream) = arrays.as_mut() else {
                return Poll::Ready(None);
            };
            let array = match ready!(stream.poll_next_unpin(cx)) {
                Some(Ok(array)) => array,
                end => {
                    arrays = None;
                    return Poll::Ready(end);
                }
            };
            let granted = limit.take(array.len());
            if limit.is_exhausted() {
                arrays = None;
            }
            if granted != 0 {
                return Poll::Ready(Some(if granted < array.len() {
                    array.slice(0..granted)
                } else {
                    Ok(array)
                }));
            }
        }
    })
    .boxed()
}

/// Yield the first error and drop upstream without polling it again.
fn stop_on_error<T: Send + 'static>(
    stream: BoxStream<'static, VortexResult<T>>,
) -> BoxStream<'static, VortexResult<T>> {
    let mut stream = Some(stream);
    stream::poll_fn(move |cx| {
        let Some(input) = stream.as_mut() else {
            return Poll::Ready(None);
        };
        let item = ready!(input.poll_next_unpin(cx));
        if !matches!(item, Some(Ok(_))) {
            stream = None;
        }
        Poll::Ready(item)
    })
    .boxed()
}

/// Run up to `concurrency` futures of `tasks` at once, in order when `ordered` is set.
fn buffer<T: Send + 'static>(
    tasks: impl Stream<Item = impl Future<Output = T> + Send + 'static> + Send + 'static,
    ordered: bool,
    concurrency: usize,
) -> BoxStream<'static, T> {
    if ordered {
        tasks.buffered(concurrency).boxed()
    } else {
        tasks.buffer_unordered(concurrency).boxed()
    }
}

fn intersect_ranges(left: Option<&Range<u64>>, right: Option<Range<u64>>) -> Option<Range<u64>> {
    match (left, right) {
        (None, None) => None,
        (None, Some(r)) => Some(r),
        (Some(l), None) => Some(l.clone()),
        (Some(l), Some(r)) => Some(cmp::max(l.start, r.start)..cmp::min(l.end, r.end)),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::task::Poll;

    use futures::FutureExt;
    use futures::StreamExt;
    use futures::future::BoxFuture;
    use futures::stream;
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_io::runtime::AbortHandleRef;
    use vortex_io::runtime::Executor;

    use super::limit_rows;
    use super::stop_on_error;
    use crate::scan::limit::RowLimit;

    #[rstest]
    #[case::whole_array(4)]
    #[case::trimmed_array(2)]
    fn limit_ends_before_pending_work(#[case] rows: usize) -> VortexResult<()> {
        let array = PrimitiveArray::from_iter(0..4i32).into_array();
        let alive = Arc::new(());
        let dropped = Arc::downgrade(&alive);
        let pending = stream::poll_fn(move |_| {
            let _ = &alive;
            Poll::Pending
        });
        let arrays = stream::iter([Ok(array)]).chain(pending).boxed();
        let mut limited = limit_rows(arrays, RowLimit::new(rows as u64));

        let array = limited
            .next()
            .now_or_never()
            .expect("ready")
            .expect("array")?;
        assert_eq!(array.len(), rows);
        assert!(dropped.upgrade().is_none());
        assert!(matches!(limited.next().now_or_never(), Some(None)));
        Ok(())
    }

    #[test]
    fn exhausted_shared_limit_ends_before_pending_work() {
        let limit = RowLimit::new(1);
        let mut limited = limit_rows(stream::pending().boxed(), limit.clone());
        assert!(limited.next().now_or_never().is_none());

        assert_eq!(limit.take(1), 1);
        assert!(matches!(limited.next().now_or_never(), Some(None)));
    }

    #[test]
    fn zero_limit_does_not_poll_input() {
        let arrays = stream::poll_fn(|_| panic!("zero limit must not poll input")).boxed();
        let mut limited = limit_rows(arrays, RowLimit::new(0));
        assert!(matches!(limited.next().now_or_never(), Some(None)));
    }

    #[test]
    fn error_ends_before_pending_work() {
        let arrays = stream::iter([Err::<(), _>(vortex_err!("scan failed"))])
            .chain(stream::pending())
            .boxed();
        let mut stream = stop_on_error(arrays);

        assert!(matches!(stream.next().now_or_never(), Some(Some(Err(_)))));
        assert!(matches!(stream.next().now_or_never(), Some(None)));
    }

    /// The configured concurrency must bound the splits whose reads have been registered, so
    /// split tasks have to be constructed lazily under the buffer rather than all up front.
    /// `1` is genuinely serial.
    #[rstest]
    #[case::serial(1, true)]
    #[case::serial_unordered(1, false)]
    #[case::bounded(3, true)]
    #[case::bounded_unordered(3, false)]
    fn absolute_concurrency_bounds_registered_splits(
        #[case] concurrency: usize,
        #[case] ordered: bool,
    ) -> VortexResult<()> {
        use vortex_array::VortexSessionExecute;
        use vortex_io::runtime::BlockingRuntime;
        use vortex_io::runtime::single::SingleThreadRuntime;

        use crate::scan::scan_builder::ScanBuilder;
        use crate::scan::test::SCAN_SESSION;
        use crate::scan::test::SplitProbe;
        use crate::scan::test::TestLayoutReader;
        use crate::scan::test::assert_bounded_scan;
        use crate::scan::test::session_with_handle;

        const ROW_COUNT: usize = 8;

        let mut ctx = SCAN_SESSION.create_execution_ctx();
        let probe = Arc::new(SplitProbe::default());
        let reader = Arc::new(
            TestLayoutReader::new(ROW_COUNT as u64)
                .with_split_size(1)
                .with_split_probe(Arc::clone(&probe)),
        );

        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());

        let scan = ScanBuilder::new(session, reader)
            .with_absolute_concurrency(concurrency)
            .with_ordered(ordered)
            .prepare()?;

        let mut values = Vec::new();
        for (yielded, chunk) in runtime
            .block_on_stream(scan.execute_stream(None)?)
            .enumerate()
        {
            let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
            values.extend(prim.into_buffer::<i32>().iter().copied());

            let admitted = yielded + 1 + concurrency;
            assert!(
                probe.registered() <= admitted,
                "{} splits registered after {} yielded, expected at most {admitted}",
                probe.registered(),
                yielded + 1,
            );
        }

        if !ordered {
            values.sort_unstable();
        }
        assert_bounded_scan(&values, ROW_COUNT, &probe, concurrency);

        Ok(())
    }

    /// A split is built under its decode permit and gives the permit back only while it waits
    /// on marked segment I/O. Splits that never wait therefore stay within the scan's
    /// concurrency even with a wider I/O overlap, ordered or not, and every row is returned once.
    /// The overlap itself is covered by `split_gate::tests`.
    #[rstest]
    #[case::unordered(false)]
    #[case::ordered(true)]
    fn split_io_overlap_without_io_waits_keeps_splits_within_the_concurrency(
        #[case] ordered: bool,
    ) -> VortexResult<()> {
        use vortex_array::VortexSessionExecute;
        use vortex_io::runtime::BlockingRuntime;
        use vortex_io::runtime::single::SingleThreadRuntime;

        use crate::scan::scan_builder::ScanBuilder;
        use crate::scan::test::SCAN_SESSION;
        use crate::scan::test::SplitProbe;
        use crate::scan::test::TestLayoutReader;
        use crate::scan::test::assert_bounded_scan;
        use crate::scan::test::session_with_handle;

        const ROW_COUNT: usize = 8;

        let mut ctx = SCAN_SESSION.create_execution_ctx();
        let probe = Arc::new(SplitProbe::default());
        let reader = Arc::new(
            TestLayoutReader::new(ROW_COUNT as u64)
                .with_split_size(1)
                .with_split_probe(Arc::clone(&probe)),
        );

        let runtime = SingleThreadRuntime::default();
        let session = session_with_handle(runtime.handle());

        let scan = ScanBuilder::new(session, reader)
            .with_absolute_concurrency(2)
            .with_split_io_overlap(6)
            .with_ordered(ordered)
            .prepare()?;

        let mut values = Vec::new();
        for chunk in runtime.block_on_stream(scan.execute_stream(None)?) {
            let prim = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
            values.extend(prim.into_buffer::<i32>().iter().copied());
        }

        if !ordered {
            values.sort_unstable();
        }
        assert_bounded_scan(&values, ROW_COUNT, &probe, 2);

        Ok(())
    }

    /// Scans whose splits each wait on one segment read that the test completes by hand.
    mod held_reads {
        use std::iter;
        use std::sync::Arc;
        use std::task::Poll;

        use futures::StreamExt;
        use futures::stream::BoxStream;
        use parking_lot::Mutex;
        use vortex_array::ArrayRef;
        use vortex_error::VortexResult;
        use vortex_error::vortex_bail;
        use vortex_io::runtime::BlockingRuntime;
        use vortex_io::runtime::single::SingleThreadRuntime;

        use crate::scan::repeated_scan::RepeatedScan;
        use crate::scan::scan_builder::ScanBuilder;
        use crate::scan::test::HeldSegmentSource;
        use crate::scan::test::TestLayoutReader;
        use crate::scan::test::collect_scan_values;
        use crate::scan::test::run_spawned_tasks_until;
        use crate::scan::test::session_with_handle;

        /// The reads a scan has requested, and one entry for each split that has decoded.
        type Progress = (HeldSegmentSource, Arc<Mutex<Vec<usize>>>);

        /// A scan of eight one-row splits with two decode permits and an I/O overlap of four
        /// splits. Split `n` reads segment `n` and decodes once that read completes.
        fn held_read_scan(
            runtime: &SingleThreadRuntime,
            ordered: bool,
        ) -> VortexResult<(RepeatedScan<ArrayRef>, Progress)> {
            let reads = HeldSegmentSource::default();
            let decoded = Arc::new(Mutex::new(Vec::new()));
            let reader = Arc::new(
                TestLayoutReader::new(8)
                    .with_split_size(1)
                    .with_held_reads(reads.clone())
                    .with_projection_masks(Arc::clone(&decoded)),
            );
            let scan = ScanBuilder::new(session_with_handle(runtime.handle()), reader)
                .with_absolute_concurrency(2)
                .with_split_io_overlap(4)
                .with_ordered(ordered)
                .prepare()?;
            Ok((scan, (reads, decoded)))
        }

        /// Polls `stream` once, as a consumer that takes an output only if one is ready.
        fn poll_next(
            runtime: &SingleThreadRuntime,
            stream: &mut BoxStream<'static, VortexResult<ArrayRef>>,
        ) -> Poll<Option<VortexResult<ArrayRef>>> {
            runtime.block_on(async { futures::poll!(stream.next()) })
        }

        /// Takes the output that must be ready on `stream`.
        fn take_ready(
            runtime: &SingleThreadRuntime,
            stream: &mut BoxStream<'static, VortexResult<ArrayRef>>,
        ) -> VortexResult<ArrayRef> {
            match poll_next(runtime, stream) {
                Poll::Ready(Some(array)) => array,
                Poll::Ready(None) => vortex_bail!("the stream ended"),
                Poll::Pending => vortex_bail!("a finished split's output must be ready"),
            }
        }

        /// With an I/O overlap, an unordered scan keeps more splits waiting on reads than it has
        /// decode permits, and no more than the overlap. A finished split keeps its permit until
        /// its output leaves the stream, and taking an output lets the next split decode.
        #[test]
        fn split_io_overlap_reads_ahead_of_the_decode_permits() -> VortexResult<()> {
            let runtime = SingleThreadRuntime::default();
            let (scan, (reads, decoded)) = held_read_scan(&runtime, false)?;
            let mut stream = scan.execute_stream(None)?;

            // No read completes: four splits wait on their reads, two more than the permits.
            assert!(poll_next(&runtime, &mut stream).is_pending());
            run_spawned_tasks_until(&runtime, "four reads requested", || reads.requested() == 4);
            assert_eq!(
                reads.requested(),
                4,
                "the overlap bounds the splits in flight"
            );
            assert_eq!(reads.held(), 4);
            assert_eq!(decoded.lock().len(), 0);

            // Three reads complete while the consumer takes nothing. Two splits decode and their
            // outputs keep both permits, so the third split has its data and cannot decode.
            for segment in 0..3 {
                reads.release(segment);
            }
            run_spawned_tasks_until(&runtime, "two splits decoded", || decoded.lock().len() == 2);
            assert_eq!(decoded.lock().len(), 2, "a finished split keeps its permit");
            assert_eq!(
                reads.requested(),
                4,
                "a paused consumer admits no further split"
            );

            // Taking one output returns its permit, and the third split decodes.
            let first = take_ready(&runtime, &mut stream)?;
            run_spawned_tasks_until(&runtime, "a third split decoded", || {
                decoded.lock().len() == 3
            });
            assert_eq!(decoded.lock().len(), 3);

            reads.release_all();
            let rest = runtime.block_on_stream(stream);
            let mut values = collect_scan_values(iter::once(Ok(first)).chain(rest))?;
            values.sort_unstable();
            assert_eq!(values, (0..8).collect::<Vec<i32>>());
            assert_eq!(reads.requested(), 8);
            Ok(())
        }

        /// An ordered scan ignores the overlap: it keeps only as many splits in flight as its
        /// concurrency, and a read that completes out of order neither stalls it nor reorders
        /// its rows.
        #[test]
        fn split_io_overlap_is_bypassed_by_an_ordered_scan() -> VortexResult<()> {
            let runtime = SingleThreadRuntime::default();
            let (scan, (reads, decoded)) = held_read_scan(&runtime, true)?;
            let mut stream = scan.execute_stream(None)?;

            assert!(poll_next(&runtime, &mut stream).is_pending());
            run_spawned_tasks_until(&runtime, "two reads requested", || reads.requested() == 2);
            assert_eq!(
                reads.requested(),
                2,
                "an ordered scan stays within its concurrency"
            );

            // The second split's read completes first: it decodes, and its output waits for
            // the first split's.
            reads.release(1);
            run_spawned_tasks_until(&runtime, "the second split decoded", || {
                decoded.lock().len() == 1
            });
            assert!(poll_next(&runtime, &mut stream).is_pending());
            assert_eq!(reads.requested(), 2);

            reads.release_all();
            let values = collect_scan_values(runtime.block_on_stream(stream))?;
            assert_eq!(values, (0..8).collect::<Vec<i32>>());
            assert_eq!(reads.requested(), 8);
            Ok(())
        }

        /// Two streams of one scan share its reader and its segment source, and each has decode
        /// permits of its own: finished splits that hold every permit of one stream do not keep
        /// the other stream from decoding, and a permit returned to one stream is not used by
        /// the other.
        #[test]
        fn split_io_overlap_streams_do_not_share_decode_permits() -> VortexResult<()> {
            let runtime = SingleThreadRuntime::default();
            let (scan, (reads, decoded)) = held_read_scan(&runtime, false)?;
            let mut low = scan.execute_stream(Some(0..4))?;
            let mut high = scan.execute_stream(Some(4..8))?;

            assert!(poll_next(&runtime, &mut low).is_pending());
            assert!(poll_next(&runtime, &mut high).is_pending());
            run_spawned_tasks_until(&runtime, "eight reads requested", || reads.requested() == 8);

            // Two finished splits of the low stream hold both of its permits.
            reads.release(0);
            reads.release(1);
            run_spawned_tasks_until(&runtime, "two splits decoded", || decoded.lock().len() == 2);

            // The high stream decodes two splits with its own permits all the same.
            reads.release(4);
            reads.release(5);
            run_spawned_tasks_until(&runtime, "four splits decoded", || {
                decoded.lock().len() == 4
            });

            // One more read of each stream completes: every permit is held by a finished split,
            // so neither can decode.
            reads.release(2);
            reads.release(6);
            run_spawned_tasks_until(&runtime, "the released reads were delivered", || true);
            assert_eq!(decoded.lock().len(), 4);

            // An output taken from the low stream lets the low stream's split decode, and not
            // the high stream's.
            let first = take_ready(&runtime, &mut low)?;
            run_spawned_tasks_until(&runtime, "a fifth split decoded", || {
                decoded.lock().len() == 5
            });
            assert_eq!(decoded.lock().len(), 5);

            reads.release_all();
            let low = runtime.block_on_stream(low);
            let mut low = collect_scan_values(iter::once(Ok(first)).chain(low))?;
            low.sort_unstable();
            assert_eq!(low, (0..4).collect::<Vec<i32>>());
            let mut high = collect_scan_values(runtime.block_on_stream(high))?;
            high.sort_unstable();
            assert_eq!(high, (4..8).collect::<Vec<i32>>());
            Ok(())
        }
    }

    /// Counts the tasks a scan spawns, by kind, and runs them on a Tokio runtime.
    struct CountingExecutor {
        inner: tokio::runtime::Handle,
        spawned: AtomicUsize,
        cpu: AtomicUsize,
        io: AtomicUsize,
    }

    impl Executor for CountingExecutor {
        fn spawn(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            self.spawned.fetch_add(1, Ordering::SeqCst);
            Executor::spawn(&self.inner, fut)
        }

        fn spawn_io(&self, fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            self.io.fetch_add(1, Ordering::SeqCst);
            Executor::spawn_io(&self.inner, fut)
        }

        fn spawn_cpu(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
            self.cpu.fetch_add(1, Ordering::SeqCst);
            Executor::spawn_cpu(&self.inner, task)
        }

        fn spawn_blocking_io(&self, task: Box<dyn FnOnce() + Send + 'static>) -> AbortHandleRef {
            self.io.fetch_add(1, Ordering::SeqCst);
            Executor::spawn_blocking_io(&self.inner, task)
        }
    }

    /// Every scan except a filtered limit starts exactly one task per admitted split, which
    /// builds the split and runs it. A second task per split (such as a `spawn_cpu` to build
    /// it) is pure overhead on Tokio, where a CPU task is a plain spawn on the same pool.
    #[rstest]
    #[case::filtered(true, None, &[1, 3, 5, 7], 8)]
    #[case::unfiltered(false, None, &[0, 1, 2, 3, 4, 5, 6, 7], 8)]
    #[case::unfiltered_limit(false, Some(5), &[0, 1, 2, 3, 4], 5)]
    #[tokio::test]
    async fn scan_starts_one_task_per_split(
        #[case] filtered: bool,
        #[case] limit: Option<u64>,
        #[case] expected: &[i32],
        #[case] split_tasks: usize,
    ) -> VortexResult<()> {
        use vortex_array::expr::root;
        use vortex_io::runtime::Handle;

        use crate::LayoutReader;
        use crate::scan::scan_builder::ScanBuilder;
        use crate::scan::test::TestLayoutReader;
        use crate::scan::test::collect_scan_values;
        use crate::scan::test::keep_odd;
        use crate::scan::test::session_with_handle;

        let executor = Arc::new(CountingExecutor {
            inner: tokio::runtime::Handle::current(),
            spawned: AtomicUsize::new(0),
            cpu: AtomicUsize::new(0),
            io: AtomicUsize::new(0),
        });
        let dyn_executor: Arc<dyn Executor> = Arc::clone(&executor) as Arc<dyn Executor>;
        let session = session_with_handle(Handle::new(Arc::downgrade(&dyn_executor)));
        let reader = Arc::new(
            TestLayoutReader::new(8)
                .with_split_size(1)
                .with_keep_row(keep_odd),
        );
        let mut builder = ScanBuilder::new(session, Arc::clone(&reader) as _);
        if filtered {
            builder = builder.with_filter(root().bind(reader.dtype())?);
        }
        if let Some(limit) = limit {
            builder = builder.with_limit(limit);
        }
        let scan = builder.prepare()?;

        let chunks = scan.execute_stream(None)?.collect::<Vec<_>>().await;
        let values = collect_scan_values(chunks)?;

        assert_eq!(values.as_slice(), expected);
        assert_eq!(
            executor.cpu.load(Ordering::SeqCst),
            0,
            "split construction must not start a second, CPU task per split"
        );
        assert_eq!(executor.io.load(Ordering::SeqCst), 0);
        assert_eq!(
            executor.spawned.load(Ordering::SeqCst),
            split_tasks,
            "expected exactly one task per admitted split"
        );

        Ok(())
    }
}
