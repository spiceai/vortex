// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A collection of built-in layouts for Vortex

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Context;
use std::task::Poll;

use futures::FutureExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use futures::future::WeakShared;
use parking_lot::Mutex;
use parking_lot::RwLock;
use pin_project_lite::pin_project;
use vortex_array::ArrayRef;
use vortex_array::WeakArrayRef;
use vortex_error::SharedVortexResult;

pub mod buffered;
pub mod chunked;
pub mod collect;
pub(crate) mod columnar;
pub mod compressed;
pub mod constant;
pub mod dict;
pub mod file_stats;
pub mod flat;
pub(crate) mod foreign;
pub mod indexed;
pub mod list;
pub(crate) mod partitioned;
pub mod repartition;
pub mod row_idx;
pub mod struct_;
pub mod table;
pub mod variant;
pub mod zoned;

pub(crate) type SharedArrayFutureInner = BoxFuture<'static, SharedVortexResult<ArrayRef>>;
pub type SharedArrayFuture = Shared<SharedArrayFutureInner>;

thread_local! {
    static ACTIVE_FILTER_PIN: RefCell<Option<FilterArrayPin>> = const { RefCell::new(None) };
}

struct FilterPinGuard {
    previous: Option<FilterArrayPin>,
}

impl FilterPinGuard {
    fn enter(pin: &FilterArrayPin) -> Self {
        let previous = ACTIVE_FILTER_PIN.with(|cell| cell.borrow_mut().replace(pin.clone()));
        Self { previous }
    }
}

impl Drop for FilterPinGuard {
    fn drop(&mut self) {
        ACTIVE_FILTER_PIN.with(|cell| {
            *cell.borrow_mut() = self.previous.take();
        });
    }
}

fn retain_in_active_filter_pin(array: &ArrayRef) {
    ACTIVE_FILTER_PIN.with(|cell| {
        if let Some(pin) = cell.borrow().as_ref() {
            pin.retain(array);
        }
    });
}

/// Pins decoded arrays resolved from layout reader slots while polling filter futures, keeping
/// them alive until the pin is dropped.
///
/// Hold one pin per split across sequential filter conjuncts and projection evaluation so a
/// filtered column that is evaluated again or projected in the same split reuses its decoded
/// array without retaining output-only projected columns or holding arrays past the split.
#[derive(Clone, Default)]
pub struct FilterArrayPin(Arc<Mutex<Vec<ArrayRef>>>);

impl FilterArrayPin {
    /// Creates an empty split-scoped pin.
    pub fn new() -> Self {
        Self::default()
    }

    /// Wraps a filter future so decoded arrays resolved while it is polled remain pinned for the
    /// lifetime of this [`FilterArrayPin`].
    pub fn record<F: Future>(&self, future: F) -> RecordFilterArrays<F> {
        RecordFilterArrays {
            pin: self.clone(),
            future,
        }
    }

    fn retain(&self, array: &ArrayRef) {
        let mut arrays = self.0.lock();
        if !arrays
            .iter()
            .any(|existing| ArrayRef::ptr_eq(existing, array))
        {
            arrays.push(array.clone());
        }
    }
}

pin_project! {
    /// Future returned by [`FilterArrayPin::record`].
    pub struct RecordFilterArrays<F> {
        pin: FilterArrayPin,
        #[pin]
        future: F,
    }
}

impl<F: Future> Future for RecordFilterArrays<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let _guard = FilterPinGuard::enter(this.pin);
        this.future.poll(cx)
    }
}

#[derive(Clone)]
pub(crate) struct WeakArrayFuture(SharedArrayFuture);

impl Future for WeakArrayFuture {
    type Output = SharedVortexResult<ArrayRef>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let poll = Pin::new(&mut self.0).poll(cx);
        if let Poll::Ready(Ok(array)) = &poll {
            retain_in_active_filter_pin(array);
        }
        poll
    }
}

enum WeakArrayState {
    InFlight(WeakShared<SharedArrayFutureInner>),
    Resolved(WeakArrayRef),
}

#[derive(Default)]
struct WeakArraySlotInner {
    generation: u64,
    state: Option<WeakArrayState>,
}

/// Shares an in-flight decode future and the resulting live [`ArrayRef`] across concurrent and
/// overlapping readers without retaining a strong reference once all active owners drop it.
#[derive(Clone, Default)]
pub(crate) struct WeakArraySlot(Arc<Mutex<WeakArraySlotInner>>);

impl WeakArraySlot {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get(&self) -> Option<WeakArrayFuture> {
        let mut guard = self.0.lock();
        Self::upgrade_locked(&mut guard)
    }

    pub(crate) fn get_or_init(
        &self,
        init: impl FnOnce() -> SharedArrayFutureInner,
    ) -> WeakArrayFuture {
        let mut guard = self.0.lock();
        if let Some(existing) = Self::upgrade_locked(&mut guard) {
            return existing;
        }
        guard.generation = guard.generation.wrapping_add(1);
        let generation = guard.generation;
        let slot = Arc::clone(&self.0);
        let inner = init();
        let shared = async move {
            let result = inner.await;
            let mut guard = slot.lock();
            if guard.generation == generation {
                guard.state = match &result {
                    Ok(array) => Some(WeakArrayState::Resolved(array.downgrade())),
                    Err(_) => None,
                };
            }
            result
        }
        .boxed()
        .shared();
        guard.state = shared.downgrade().map(WeakArrayState::InFlight);
        WeakArrayFuture(shared)
    }

    pub(crate) fn is_live(&self) -> bool {
        let mut guard = self.0.lock();
        let live = match guard.state.as_ref() {
            Some(WeakArrayState::InFlight(weak)) => weak.upgrade().is_some(),
            Some(WeakArrayState::Resolved(weak)) => weak.upgrade().is_some(),
            None => false,
        };
        if !live {
            guard.state = None;
        }
        live
    }

    fn upgrade_locked(guard: &mut WeakArraySlotInner) -> Option<WeakArrayFuture> {
        match guard.state.as_ref() {
            Some(WeakArrayState::InFlight(weak)) => match weak.upgrade() {
                Some(shared) => Some(WeakArrayFuture(shared)),
                None => {
                    guard.state = None;
                    None
                }
            },
            Some(WeakArrayState::Resolved(weak)) => match weak.upgrade() {
                Some(array) => Some(WeakArrayFuture(
                    futures::future::ready(Ok(array)).boxed().shared(),
                )),
                None => {
                    guard.state = None;
                    None
                }
            },
            None => None,
        }
    }
}

/// Returns `true` if a shared future is still in-flight or resolved to `Ok`.
pub(crate) fn is_shared_future_usable<T: Clone>(
    fut: &Shared<BoxFuture<'static, SharedVortexResult<T>>>,
) -> bool {
    !matches!(fut.peek(), Some(Err(_)))
}

/// Caches one shared future while it is in-flight or resolved to `Ok`.
///
/// Once the cached future resolves to `Err`, a later caller replaces it with a fresh attempt.
pub(crate) struct SharedFutureSlot<T> {
    slot: RwLock<Option<Shared<BoxFuture<'static, SharedVortexResult<T>>>>>,
}

impl<T> Default for SharedFutureSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SharedFutureSlot<T> {
    pub(crate) fn new() -> Self {
        Self {
            slot: RwLock::new(None),
        }
    }
}

impl<T: Clone> SharedFutureSlot<T> {
    /// Returns the cached future if it is in-flight or resolved to `Ok`.
    pub(crate) fn get(&self) -> Option<Shared<BoxFuture<'static, SharedVortexResult<T>>>> {
        let guard = self.slot.read();
        guard
            .as_ref()
            .filter(|fut| is_shared_future_usable(fut))
            .cloned()
    }

    /// Returns the cached future if it is in-flight or resolved to `Ok`, otherwise initializes
    /// and caches a new future using `init`.
    pub(crate) fn get_or_init(
        &self,
        init: impl FnOnce() -> Shared<BoxFuture<'static, SharedVortexResult<T>>>,
    ) -> Shared<BoxFuture<'static, SharedVortexResult<T>>> {
        if let Some(fut) = self.get() {
            return fut;
        }

        let mut guard = self.slot.write();
        if let Some(fut) = guard.as_ref()
            && is_shared_future_usable(fut)
        {
            return fut.clone();
        }

        let fut = init();
        *guard = Some(fut.clone());
        fut
    }
}
