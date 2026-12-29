// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::cmp;
use std::ops::Range;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Poll;

use futures::FutureExt;
use futures::channel::oneshot;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::Handle;
use vortex_io::runtime::single::SingleThreadRuntime;
use vortex_io::session::RuntimeSession;
use vortex_io::session::RuntimeSessionExt;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::ArrayFuture;
use crate::LayoutReader;
use crate::RowSplits;
use crate::SplitRange;
use crate::segments::SegmentFuture;
use crate::segments::SegmentId;
use crate::segments::SegmentSource;
use crate::segments::WaitMarkedSegmentSource;
use crate::session::LayoutSession;

static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

pub fn new_session() -> VortexSession {
    VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>()
}

pub fn session_with_handle(handle: Handle) -> VortexSession {
    new_session().with_handle(handle)
}

pub static SCAN_SESSION: LazyLock<VortexSession> = LazyLock::new(new_session);

/// Counts how many splits a scan has registered reads for, and how many of those are still
/// outstanding.
///
/// A split registers its reads when its task is *constructed* (see `scan::tasks::split_exec`),
/// which is what lets a scan's concurrency mean something: only admitted splits should have
/// registered.
#[derive(Debug, Default)]
pub struct SplitProbe {
    registered: AtomicUsize,
    outstanding: AtomicUsize,
    max_outstanding: AtomicUsize,
}

impl SplitProbe {
    /// The number of splits whose reads have been registered.
    pub fn registered(&self) -> usize {
        self.registered.load(Ordering::SeqCst)
    }

    /// The high-water mark of splits registered but not yet completed.
    pub fn max_outstanding(&self) -> usize {
        self.max_outstanding.load(Ordering::SeqCst)
    }

    fn register(&self) {
        self.registered.fetch_add(1, Ordering::SeqCst);
        let outstanding = self.outstanding.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_outstanding
            .fetch_max(outstanding, Ordering::SeqCst);
    }

    fn complete(&self) {
        self.outstanding.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Asserts a scan over one-row splits returned every row in order, registered every split, and
/// never held more than `concurrency` splits registered at once.
pub fn assert_bounded_scan(
    values: &[i32],
    row_count: usize,
    probe: &SplitProbe,
    concurrency: usize,
) {
    let expected: Vec<i32> = (0..row_count)
        .map(|v| i32::try_from(v).unwrap_or(i32::MAX))
        .collect();
    assert_eq!(values, expected.as_slice());
    assert_eq!(probe.registered(), row_count);

    let expected_max = cmp::min(concurrency, row_count);
    assert_eq!(
        probe.max_outstanding(),
        expected_max,
        "expected at most {expected_max} splits registered at once, \
         which requires split construction to be lazy under the concurrency buffer"
    );
}

/// A [`SegmentSource`] whose reads stay pending until the test releases them, standing in for a
/// slow remote store. Clones share the same reads.
#[derive(Clone, Debug, Default)]
pub struct HeldSegmentSource {
    reads: Arc<Mutex<HeldReads>>,
}

#[derive(Debug, Default)]
struct HeldReads {
    requested: usize,
    /// The reads requested and not yet released.
    held: Vec<(SegmentId, oneshot::Sender<()>)>,
    /// The segments whose read has completed in the future that requested it, in that order.
    delivered: Vec<u32>,
    /// Set by [`HeldSegmentSource::release_all`]: later reads complete as soon as they are polled.
    released: bool,
}

impl HeldSegmentSource {
    /// The number of reads requested so far.
    pub fn requested(&self) -> usize {
        self.reads.lock().requested
    }

    /// The number of reads requested and not yet released.
    pub fn held(&self) -> usize {
        self.reads.lock().held.len()
    }

    /// The segments whose read has completed in the future that requested it, sorted. A split
    /// polls that future only while it may decode, so these are the splits that went on to
    /// decode.
    pub fn delivered(&self) -> Vec<u32> {
        let mut delivered = self.reads.lock().delivered.clone();
        delivered.sort_unstable();
        delivered
    }

    /// Completes the held read of `segment`.
    ///
    /// # Panics
    ///
    /// Panics if no read of `segment` is held.
    pub fn release(&self, segment: u32) {
        let release = {
            let mut reads = self.reads.lock();
            let position = reads
                .held
                .iter()
                .position(|(id, _)| **id == segment)
                .unwrap_or_else(|| panic!("no read of segment {segment} is held"));
            reads.held.swap_remove(position).1
        };
        // A read whose future was dropped has no one to tell.
        release.send(()).ok();
    }

    /// Completes every held read, and every later read without holding it.
    pub fn release_all(&self) {
        let held = {
            let mut reads = self.reads.lock();
            reads.released = true;
            std::mem::take(&mut reads.held)
        };
        for (_, release) in held {
            release.send(()).ok();
        }
    }
}

impl SegmentSource for HeldSegmentSource {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let (release, released) = oneshot::channel();
        {
            let mut reads = self.reads.lock();
            reads.requested += 1;
            if reads.released {
                release.send(()).ok();
            } else {
                reads.held.push((id, release));
            }
        }
        let reads = Arc::clone(&self.reads);
        async move {
            released
                .await
                .map_err(|_| vortex_err!("the held read of segment {id} was dropped"))?;
            reads.lock().delivered.push(*id);
            Ok(BufferHandle::new_host(ByteBuffer::empty()))
        }
        .boxed()
    }
}

/// A configurable [`LayoutReader`] test double producing `base + row` for every selected row.
///
/// `split_size` controls the split layout (`None` is a single split), `keep_row` filters rows, and
/// the `fail_*` flags inject filter/projection errors. Every projection records its mask's
/// true-count into `projection_masks`, letting tests assert that a limit is applied before
/// projection, and every filter evaluation records its expression into `filter_exprs`. With
/// `held_reads`, every projection first reads the segment numbered by its first row.
#[derive(Debug)]
pub struct TestLayoutReader {
    name: Arc<str>,
    dtype: DType,
    row_count: u64,
    base: i32,
    split_size: Option<u64>,
    keep_row: fn(u64) -> bool,
    fail_first_filter: bool,
    fail_first_projection: bool,
    fail_projection: bool,
    pruning_rejection: Option<(bool, bool)>,
    projection_masks: Option<Arc<Mutex<Vec<usize>>>>,
    filter_exprs: Option<Arc<Mutex<Vec<BoundExpression>>>>,
    split_probe: Option<Arc<SplitProbe>>,
    held_reads: Option<HeldSegmentSource>,
    in_flight: Option<Arc<InFlight>>,
}

/// Counts projections running at once, and the most that ever were.
#[derive(Debug, Default)]
pub struct InFlight {
    now: AtomicUsize,
    peak: AtomicUsize,
}

impl InFlight {
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

impl TestLayoutReader {
    pub fn new(row_count: u64) -> Self {
        Self {
            name: Arc::from("test"),
            dtype: DType::Primitive(PType::I32, Nullability::NonNullable),
            row_count,
            base: 0,
            split_size: None,
            keep_row: keep_all,
            fail_first_filter: false,
            fail_first_projection: false,
            fail_projection: false,
            pruning_rejection: None,
            projection_masks: None,
            filter_exprs: None,
            split_probe: None,
            held_reads: None,
            in_flight: None,
        }
    }

    /// Report each projection, which a split registers when its task is constructed, to `probe`.
    pub fn with_split_probe(mut self, probe: Arc<SplitProbe>) -> Self {
        self.split_probe = Some(probe);
        self
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    /// Offset every produced value, so tests can tell which reader a row came from.
    pub fn with_base(mut self, base: i32) -> Self {
        self.base = base;
        self
    }

    pub fn with_split_size(mut self, split_size: u64) -> Self {
        self.split_size = Some(split_size);
        self
    }

    pub fn with_keep_row(mut self, keep_row: fn(u64) -> bool) -> Self {
        self.keep_row = keep_row;
        self
    }

    pub fn with_projection_masks(mut self, projection_masks: Arc<Mutex<Vec<usize>>>) -> Self {
        self.projection_masks = Some(projection_masks);
        self
    }

    /// Records into `in_flight` how many projections are running at once. Each projection yields
    /// once before finishing, so others that the scan has started get to run alongside it.
    pub fn with_in_flight(mut self, in_flight: Arc<InFlight>) -> Self {
        self.in_flight = Some(in_flight);
        self
    }

    pub fn with_filter_exprs(mut self, filter_exprs: Arc<Mutex<Vec<BoundExpression>>>) -> Self {
        self.filter_exprs = Some(filter_exprs);
        self
    }

    pub fn with_fail_first_filter(mut self) -> Self {
        self.fail_first_filter = true;
        self
    }

    pub fn with_fail_first_projection(mut self) -> Self {
        self.fail_first_projection = true;
        self
    }

    pub fn with_pruning_rejection(mut self, whole_file: bool, statistics: bool) -> Self {
        self.pruning_rejection = Some((whole_file, statistics));
        self
    }

    pub fn with_projection_error(mut self) -> Self {
        self.fail_projection = true;
        self
    }

    /// Make every projection read the segment numbered by its first row from `source`, through
    /// a [`WaitMarkedSegmentSource`] as a file's readers do, before it produces its rows.
    pub fn with_held_reads(mut self, source: HeldSegmentSource) -> Self {
        self.held_reads = Some(source);
        self
    }
}

impl LayoutReader for TestLayoutReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        let row_range = split_range.row_range();
        if let Some(size) = self.split_size {
            let mut boundary = row_range.start + size;
            while boundary < row_range.end {
                splits.push(split_range.row_offset() + boundary);
                boundary += size;
            }
        }
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(if self.pruning_rejection.is_some() {
            Mask::new_false(mask.len())
        } else {
            mask
        }))
    }

    fn can_prune_file(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        Ok(self
            .pruning_rejection
            .is_some_and(|(whole_file, _)| whole_file))
    }

    fn split_pruning_is_statistics(&self, _expr: &BoundExpression) -> VortexResult<bool> {
        Ok(self
            .pruning_rejection
            .is_none_or(|(_, statistics)| statistics))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        if let Some(filter_exprs) = &self.filter_exprs {
            filter_exprs.lock().push(expr.clone());
        }
        if self.fail_first_filter && row_range.start == 0 {
            let len = mask.len();
            return Ok(MaskFuture::new(len, async move {
                Err(vortex_err!("first split filter failed"))
            }));
        }

        let row_range = row_range.clone();
        let keep_row = self.keep_row;
        let row_count = usize::try_from(row_range.end - row_range.start)
            .map_err(|_| vortex_err!("row range must fit in usize"))?;

        Ok(MaskFuture::new(row_count, async move {
            let input_mask = mask.await?;
            Ok(Mask::from_iter(
                (row_range.start..row_range.end)
                    .enumerate()
                    .map(|(idx, row)| input_mask.value(idx) && keep_row(row)),
            ))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<ArrayFuture> {
        let row_range = row_range.clone();
        let base = self.base;
        let projection_masks = self.projection_masks.clone();
        let fail = self.fail_projection || (self.fail_first_projection && row_range.start == 0);
        let split_probe = self.split_probe.clone();
        if let Some(probe) = &split_probe {
            probe.register();
        }
        // Like a file's readers, request the segment when the split is built.
        let read = self
            .held_reads
            .as_ref()
            .map(|source| {
                let segment = u32::try_from(row_range.start)
                    .map_err(|_| vortex_err!("row_range.start must fit in u32"))?;
                VortexResult::Ok(
                    WaitMarkedSegmentSource::new(source.clone()).request(SegmentId::from(segment)),
                )
            })
            .transpose()?;

        let in_flight = self.in_flight.clone();

        Ok(Box::pin(async move {
            if let Some(in_flight) = &in_flight {
                let now = in_flight.now.fetch_add(1, Ordering::SeqCst) + 1;
                in_flight.peak.fetch_max(now, Ordering::SeqCst);
                tokio::task::yield_now().await;
                in_flight.now.fetch_sub(1, Ordering::SeqCst);
            }
            if let Some(read) = read {
                read.await?;
            }
            let mask = mask.await;
            if let Some(probe) = &split_probe {
                // A registered read stays outstanding for at least one turn of the runtime, as
                // real I/O does, so splits admitted together are seen registered together.
                yield_once().await;
                probe.complete();
            }
            let mask = mask?;
            if let Some(projection_masks) = projection_masks {
                projection_masks.lock().push(mask.true_count());
            }
            if fail {
                return Err(vortex_err!("projection failed"));
            }
            let start = i32::try_from(row_range.start)
                .map_err(|_| vortex_err!("row_range.start must fit in i32"))?;
            let end = i32::try_from(row_range.end)
                .map_err(|_| vortex_err!("row_range.end must fit in i32"))?;
            PrimitiveArray::from_iter((start..end).map(|value| base + value))
                .into_array()
                .filter(mask)
        }))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Return `Pending` once, waking immediately, so other ready tasks run before this one resumes.
async fn yield_once() {
    let mut yielded = false;
    futures::future::poll_fn(move |cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await;
}

pub fn keep_all(_: u64) -> bool {
    true
}

pub fn keep_odd(row: u64) -> bool {
    row % 2 == 1
}

/// Canonicalize every chunk of a scan into a flat list of `i32` values.
pub fn collect_scan_values<I>(iter: I) -> VortexResult<Vec<i32>>
where
    I: IntoIterator<Item = VortexResult<ArrayRef>>,
{
    let mut ctx = SESSION.create_execution_ctx();
    let mut values = Vec::new();
    for chunk in iter {
        let primitive = chunk?.execute::<PrimitiveArray>(&mut ctx)?;
        values.extend(primitive.into_buffer::<i32>());
    }
    Ok(values)
}

/// Let already-spawned scan tasks run to completion after the stream has been dropped.
pub fn drain_runtime(runtime: &SingleThreadRuntime) {
    for _ in 0..4 {
        runtime.block_on(yield_once());
    }
}

/// Run the spawned scan tasks for a fixed number of turns of the runtime, each of which runs
/// the tasks that are ready, so that a caller can assert what the tasks did not go on to do.
pub fn settle_spawned_tasks(runtime: &SingleThreadRuntime) {
    for _ in 0..16 {
        runtime.block_on(yield_once());
    }
}

/// Run the spawned scan tasks until `done` holds, then let them settle.
///
/// # Panics
///
/// Panics if `done` does not hold within a bounded number of turns.
pub fn run_spawned_tasks_until(runtime: &SingleThreadRuntime, what: &str, done: impl Fn() -> bool) {
    let mut turns = 0;
    while !done() {
        assert!(turns < 1_000, "the scan tasks never reached: {what}");
        runtime.block_on(yield_once());
        turns += 1;
    }
    settle_spawned_tasks(runtime);
}
