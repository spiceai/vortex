// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared, lazily computed scan arrays.

#[allow(
    missing_docs,
    reason = "array_slots generates undocumented view fields"
)]
mod array;
mod vtable;

pub use array::SharedArrayExt;
pub use array::SharedArraySlotsExt;
pub use array::SharedData;
pub use array::SharedSlots;
pub use array::SharedSlotsView;
use vortex_array::VTable;
use vortex_array::arrays::Dict;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_session::VortexSession;
pub use vtable::Shared;
pub use vtable::SharedArray;

/// Register shared execution and sparse dictionary takes for scan and layout readers.
pub fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    if !kernels.has_execute(Shared.id()) {
        kernels.register_execute(Shared);
    }
    if !kernels.has_execute_parent(Dict.id(), Shared.id()) {
        kernels.register_execute_parent_kernel(Dict.id(), Shared, vtable::SharedDictTakeKernel);
    }
}

#[cfg(test)]
mod tests;
