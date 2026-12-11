// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A collection of built-in layouts for Vortex

use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use futures::future::Shared;
use futures::future::WeakShared;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::WeakArrayRef;
use vortex_error::SharedVortexResult;

pub mod buffered;
pub mod chunked;
pub mod collect;
pub mod compressed;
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
pub mod zoned;

pub(crate) type SharedArrayFutureInner = BoxFuture<'static, SharedVortexResult<ArrayRef>>;
pub type SharedArrayFuture = Shared<SharedArrayFutureInner>;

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

    pub(crate) fn get(&self) -> Option<SharedArrayFuture> {
        let mut guard = self.0.lock();
        Self::upgrade_locked(&mut guard)
    }

    pub(crate) fn get_or_init(
        &self,
        init: impl FnOnce() -> SharedArrayFutureInner,
    ) -> SharedArrayFuture {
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
        shared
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

    fn upgrade_locked(guard: &mut WeakArraySlotInner) -> Option<SharedArrayFuture> {
        match guard.state.as_ref() {
            Some(WeakArrayState::InFlight(weak)) => match weak.upgrade() {
                Some(shared) => Some(shared),
                None => {
                    guard.state = None;
                    None
                }
            },
            Some(WeakArrayState::Resolved(weak)) => match weak.upgrade() {
                Some(array) => Some(futures::future::ready(Ok(array)).boxed().shared()),
                None => {
                    guard.state = None;
                    None
                }
            },
            None => None,
        }
    }
}
