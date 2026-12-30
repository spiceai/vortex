// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::kernels::KernelSession;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;
use crate::initialize;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty().with::<KernelSession>();
    initialize(&session);
    session
});

#[test]
fn shared_array_caches_on_canonicalize() -> VortexResult<()> {
    let array = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable).into_array();
    let shared = Shared::new(array);

    let mut ctx = SESSION.create_execution_ctx();

    let first = shared.get_or_compute(|source| source.clone().execute::<Canonical>(&mut ctx))?;

    // Second call should return cached without invoking the closure.
    let second = shared.get_or_compute(|_| panic!("should not execute twice"))?;

    assert!(ArrayRef::ptr_eq(&first, &second));
    assert_arrays_eq!(first, PrimitiveArray::from_iter([1i32, 2, 3]), &mut ctx);

    Ok(())
}

#[test]
fn shared_dict_take_kernel_delegates_sparse_utf8_without_materializing() -> VortexResult<()> {
    let values = VarBinArray::from_iter(
        (0..1024).map(|i| Some(format!("value-{i}"))),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let shared = Shared::new(values);
    let codes =
        PrimitiveArray::from_option_iter([Some(3u32), None, Some(512), Some(1023)]).into_array();
    let dict = DictArray::try_new(codes, shared.clone().into_array())?.into_array();

    let mut ctx = SESSION.create_execution_ctx();
    let canonical = dict.execute::<Canonical>(&mut ctx)?.into_array();
    let expected = VarBinArray::from_iter(
        [Some("value-3"), None, Some("value-512"), Some("value-1023")],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    assert_arrays_eq!(canonical, expected, &mut ctx);
    assert!(
        shared.cached_array().is_none(),
        "sparse Utf8 Dict execution must delegate to the source take kernel without caching all values"
    );
    Ok(())
}

#[test]
fn shared_dict_take_kernel_caches_at_quarter_boundary_and_reuses_cached() -> VortexResult<()> {
    let values = VarBinArray::from_iter(
        (0..16).map(|i| Some(format!("v-{i}"))),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let shared = Shared::new(values);
    // Exact 1/4 boundary (4 * 4 >= 16) declines sparse delegation and caches once through Shared.
    let boundary_codes = PrimitiveArray::from_iter([0u32, 4, 8, 12]).into_array();
    let dict = DictArray::try_new(boundary_codes, shared.clone().into_array())?.into_array();

    let mut ctx = SESSION.create_execution_ctx();
    let canonical = dict.execute::<Canonical>(&mut ctx)?.into_array();
    let expected = VarBinArray::from_iter(
        ["v-0", "v-4", "v-8", "v-12"].map(Some),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    assert_arrays_eq!(canonical, expected, &mut ctx);
    let cached = shared
        .cached_array()
        .expect("1/4 boundary selection must populate Shared cache once")
        .clone();

    // A later sparse read sees the already-materialized cache and reuses it cleanly.
    let sparse_codes = PrimitiveArray::from_iter([1u32, 15]).into_array();
    let sparse_dict = DictArray::try_new(sparse_codes, shared.clone().into_array())?.into_array();
    let sparse_canonical = sparse_dict.execute::<Canonical>(&mut ctx)?.into_array();
    let sparse_expected = VarBinArray::from_iter(
        ["v-1", "v-15"].map(Some),
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    assert_arrays_eq!(sparse_canonical, sparse_expected, &mut ctx);
    assert!(ArrayRef::ptr_eq(
        shared.cached_array().expect("cached array stays populated"),
        &cached
    ));
    Ok(())
}
