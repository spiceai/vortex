// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compresses the values of a column's dictionary runs, which share the choice of a scheme.

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::BoxFuture;
use futures::future::Shared;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::stats::Stat;
use vortex_btrblocks::RunChoice;
use vortex_btrblocks::RunCompressor;
use vortex_error::VortexResult;
use vortex_io::Backpressure;
use vortex_io::BackpressureReservation;
use vortex_io::runtime::Task;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use crate::layouts::compressed::compute_chunk_stats;

/// The choice that the runs after a search are handed, once that search has made it.
type ChoiceFuture = Shared<BoxFuture<'static, Option<RunChoice>>>;

/// Makes the choices for the values of one column's runs, which it sees in order.
///
/// A run that is due for a search is compressed on the CPU pool, not on the task that polls the
/// column's dictionary stream, so that stream goes on to the next runs at once. The runs after it
/// wait for its choice before they compress, and so every run is handed the choice of the last
/// search before it in column order, whatever order the searches finish in.
pub(super) struct RunChoices {
    compressor: RunCompressor,
    session: VortexSession,
    backpressure: Backpressure,
    next: usize,
    last: ChoiceFuture,
}

/// The values of a run.
pub(super) enum RunValues {
    /// To be written as they are, or the error of their compression.
    Ready(VortexResult<ArrayRef>),
    /// Being compressed by a search on the CPU pool.
    Searching(Task<VortexResult<ArrayRef>>),
    /// To be compressed with the choice of an earlier run, once that run's search has made it.
    Uncompressed(
        ArrayRef,
        RunCompressor,
        ChoiceFuture,
        VortexSession,
        Backpressure,
    ),
}

impl RunChoices {
    pub(super) fn new(
        compressor: RunCompressor,
        session: VortexSession,
        backpressure: Backpressure,
    ) -> Self {
        Self {
            compressor,
            session,
            backpressure,
            next: 0,
            last: futures::future::ready(None).boxed().shared(),
        }
    }

    /// Count the pending values until the values writer takes the compressed chunk.
    pub(super) fn reserve(&self, values: &ArrayRef) -> BackpressureReservation {
        self.backpressure.reserve_pending(values.nbytes())
    }

    /// Takes the values of the column's next run, in column order. It never compresses them
    /// itself.
    pub(super) fn next_run(&mut self, values: ArrayRef) -> RunValues {
        let run = self.next;
        self.next += 1;
        let backpressure = self.backpressure.clone();
        if !self.compressor.is_due(run) {
            let compressor = self.compressor.clone();
            return RunValues::Uncompressed(
                values,
                compressor,
                self.last.clone(),
                self.session.clone(),
                backpressure,
            );
        }
        let compressor = self.compressor.clone();
        let mut ctx = self.session.create_execution_ctx();
        let (chosen, choice) = oneshot::channel();
        let search = self.session.handle().spawn_cpu(move || {
            let (compressed, choice) =
                compress(&compressor, &values, None, &backpressure, &mut ctx)?;
            // The runs after this one may all have been dropped.
            drop(chosen.send(choice));
            Ok(compressed)
        });
        let earlier = self.last.clone();
        self.last = async move {
            match choice.await {
                Ok(Some(choice)) => Some(choice),
                // A run of equal values chooses nothing, and a failed search, which fails the
                // write, chooses nothing either: the runs after it keep the earlier choice.
                Ok(None) | Err(_) => earlier.await,
            }
        }
        .boxed()
        .shared();
        RunValues::Searching(search)
    }
}

impl RunValues {
    /// Compresses the values if that is still to be done.
    pub(super) async fn compress(self) -> VortexResult<ArrayRef> {
        match self {
            Self::Ready(values) => values,
            Self::Searching(search) => search.await,
            Self::Uncompressed(values, compressor, choice, session, backpressure) => {
                let choice = choice.await;
                let mut ctx = session.create_execution_ctx();
                session
                    .handle()
                    .spawn_cpu(move || {
                        let (compressed, _) = compress(
                            &compressor,
                            &values,
                            choice.as_ref(),
                            &backpressure,
                            &mut ctx,
                        )?;
                        Ok(compressed)
                    })
                    .await
            }
        }
    }
}

fn compress(
    compressor: &RunCompressor,
    values: &ArrayRef,
    choice: Option<&RunChoice>,
    backpressure: &Backpressure,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Option<RunChoice>)> {
    // The compressor rebuilds the values without their statistics and computes those it needs.
    let size = compute_chunk_stats(values, &[Stat::NullCount], ctx)?;
    let (compressed, choice) = compressor.compress(values, choice, ctx)?;
    backpressure.record_ratio(size, compressed.nbytes());
    Ok((compressed, choice))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use futures::executor::block_on;
    use futures::future::BoxFuture;
    use parking_lot::Mutex;
    use vortex_array::IntoArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::stats::StatsProvider;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_error::VortexExpect;
    use vortex_io::runtime::AbortHandle;
    use vortex_io::runtime::AbortHandleRef;
    use vortex_io::runtime::Executor;
    use vortex_io::runtime::Handle;

    use super::*;
    use crate::test::new_session;

    type CpuTask = Box<dyn FnOnce() + Send + 'static>;

    /// Runs its CPU tasks on the thread that spawns them, or, while held, keeps them until
    /// [`CpuPool::release`]. So a test can see whether work was handed to the CPU pool or done
    /// by the caller.
    #[derive(Default)]
    struct CpuPool {
        held: Mutex<Option<Vec<CpuTask>>>,
    }

    impl CpuPool {
        fn hold(&self) {
            *self.held.lock() = Some(Vec::new());
        }

        fn held(&self) -> usize {
            self.held.lock().as_ref().map_or(0, Vec::len)
        }

        /// Stops holding, and runs the tasks it held, the last one spawned first.
        fn release(&self) {
            let held = self.held.lock().take().unwrap_or_default();
            for task in held.into_iter().rev() {
                task();
            }
        }
    }

    struct NoAbort;

    impl AbortHandle for NoAbort {
        fn abort(self: Box<Self>) {}
    }

    impl Executor for CpuPool {
        fn spawn(&self, _fut: BoxFuture<'static, ()>) -> AbortHandleRef {
            unreachable!("compressing the values of a run spawns no futures")
        }

        fn spawn_cpu(&self, task: CpuTask) -> AbortHandleRef {
            let mut held = self.held.lock();
            match held.as_mut() {
                Some(held) => held.push(task),
                None => {
                    drop(held);
                    task();
                }
            }
            Box::new(NoAbort)
        }

        fn spawn_blocking_io(&self, task: CpuTask) -> AbortHandleRef {
            task();
            Box::new(NoAbort)
        }
    }

    fn session_on(pool: &Arc<dyn Executor>) -> VortexSession {
        new_session().with_handle(Handle::new(Arc::downgrade(pool)))
    }

    fn run_compressor(session: &VortexSession) -> RunCompressor {
        BtrBlocksCompressorBuilder::from_session(session)
            .unrestricted()
            .build()
            .run_compressor()
            .vortex_expect("plan reuse is on by default")
    }

    /// The values of a run; the narrower they are, the better the ratio, so neighbouring
    /// searches choose differently. Run 18 has equal values.
    fn values_of(run: u32) -> ArrayRef {
        let bound = if run == 18 { 1 } else { 5 << (run / 2) };
        let values: PrimitiveArray = (0..4096).map(|i| (i * 40_503) % bound).collect();
        values.into_array()
    }

    #[test]
    fn only_the_null_count_is_computed_before_compression() -> VortexResult<()> {
        let session = new_session();
        let values = values_of(0);
        let mut ctx = session.create_execution_ctx();
        compress(
            &run_compressor(&session),
            &values,
            None,
            &Backpressure::new(),
            &mut ctx,
        )?;
        let computed = Stat::all()
            .filter(|stat| values.statistics().get(*stat).into_inner().is_some())
            .collect::<Vec<_>>();
        assert_eq!(computed, [Stat::NullCount, Stat::UncompressedSizeInBytes]);
        Ok(())
    }

    /// Runs 0, 9, 18, ... are searched, and every other run is handed the last of their
    /// choices. Run 18 has equal values and so chooses nothing.
    #[test]
    fn every_run_is_handed_the_last_choice() -> VortexResult<()> {
        let pool: Arc<dyn Executor> = Arc::new(CpuPool::default());
        let session = session_on(&pool);
        let compressor = run_compressor(&session);
        let mut ctx = session.create_execution_ctx();
        let mut choices = RunChoices::new(compressor.clone(), session, Backpressure::new());
        let mut last = String::new();
        for run in 0..40_u32 {
            let values = values_of(run);
            let own = format!("{:?}", compressor.compress(&values, None, &mut ctx)?.1);
            match choices.next_run(values) {
                RunValues::Searching(search) => {
                    block_on(search)?;
                    assert_eq!(run % 9, 0, "run {run}");
                    assert_eq!(own == "None", run == 18, "run {run}");
                    if run != 18 {
                        assert_ne!(own, last, "run {run}");
                        last = own;
                    }
                }
                RunValues::Uncompressed(_, _, choice, ..) => {
                    assert_ne!(run % 9, 0, "run {run}");
                    assert_eq!(format!("{:?}", block_on(choice)), last, "run {run}");
                }
                RunValues::Ready(_) => panic!("run {run} was compressed by the caller"),
            }
        }
        Ok(())
    }

    /// A due run's search is handed to the CPU pool, so the task that polls the dictionary
    /// stream goes on to the next runs while it is held. Once the searches run, last first, every
    /// run is still handed the choice of the last search before it, and decodes to its values.
    #[test]
    fn a_due_search_runs_on_the_cpu_pool_and_does_not_hold_up_the_runs_after_it() -> VortexResult<()>
    {
        let pool = Arc::new(CpuPool::default());
        let executor: Arc<dyn Executor> = Arc::<CpuPool>::clone(&pool);
        let session = session_on(&executor);
        let compressor = run_compressor(&session);
        let mut ctx = session.create_execution_ctx();
        let mut choices = RunChoices::new(compressor.clone(), session, Backpressure::new());

        pool.hold();
        let runs: Vec<(ArrayRef, RunValues)> = (0..27_u32)
            .map(|run| {
                let values = values_of(run);
                (values.clone(), choices.next_run(values))
            })
            .collect();
        // Runs 0, 9 and 18 are due, and nothing has been compressed yet.
        assert_eq!(pool.held(), 3);
        pool.release();

        let mut searched = String::new();
        for (run, (values, run_values)) in runs.into_iter().enumerate() {
            if run % 9 == 0 && run != 18 {
                searched = format!("{:?}", compressor.compress(&values, None, &mut ctx)?.1);
            }
            if let RunValues::Uncompressed(_, _, choice, ..) = &run_values {
                assert_eq!(
                    format!("{:?}", block_on(choice.clone())),
                    searched,
                    "run {run}"
                );
            }
            let compressed = block_on(run_values.compress())?;
            assert_arrays_eq!(compressed, values, &mut ctx);
        }
        Ok(())
    }

    /// Records whether the task it belongs to was woken.
    #[derive(Default)]
    struct WokenFlag(AtomicBool);

    impl futures::task::ArcWake for WokenFlag {
        fn wake_by_ref(arc_self: &Arc<Self>) {
            arc_self.0.store(true, Ordering::SeqCst);
        }
    }

    /// A run whose choice is still being searched for is pending, and is woken by the search
    /// once it runs.
    #[test]
    fn a_run_waiting_for_a_held_search_is_woken_when_it_runs() -> VortexResult<()> {
        let pool = Arc::new(CpuPool::default());
        let executor: Arc<dyn Executor> = Arc::<CpuPool>::clone(&pool);
        let session = session_on(&executor);
        let mut choices = RunChoices::new(
            run_compressor(&session),
            session.clone(),
            Backpressure::new(),
        );

        pool.hold();
        let RunValues::Searching(search) = choices.next_run(values_of(0)) else {
            panic!("run 0 is due for a search");
        };
        let follower_values = values_of(1);
        let follower = choices.next_run(follower_values.clone());
        assert!(matches!(follower, RunValues::Uncompressed(..)));

        let woken = Arc::new(WokenFlag::default());
        let waker = futures::task::waker(Arc::clone(&woken));
        let mut cx = std::task::Context::from_waker(&waker);
        let mut follower = Box::pin(follower.compress());
        // The search is held, so the run after it cannot compress yet.
        assert!(follower.poll_unpin(&mut cx).is_pending());
        assert!(!woken.0.load(Ordering::SeqCst));

        pool.release();
        assert!(
            woken.0.load(Ordering::SeqCst),
            "the search woke the run waiting for its choice"
        );
        let std::task::Poll::Ready(compressed) = follower.poll_unpin(&mut cx) else {
            panic!("the run compresses once the search has chosen");
        };
        block_on(search)?;
        let mut ctx = session.create_execution_ctx();
        assert_arrays_eq!(compressed?, follower_values, &mut ctx);
        Ok(())
    }
}
