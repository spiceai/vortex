// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_functions::list_contains::ListContainsElementKernel;
use vortex_functions::list_contains::MembershipOptions;
use vortex_functions::list_contains::PreparedSet;

use crate::FSST;
use crate::FSSTArrayExt;

// Compressing the list pays off when each element saves at least 32 row decodes.
const MIN_ROWS_PER_LIST_ELEMENT: usize = 32;

// A fixed symbol table encodes equal byte strings identically, so membership can use codes.
impl ListContainsElementKernel for FSST {
    fn list_contains(
        list: &ArrayRef,
        element: ArrayView<'_, Self>,
        options: &MembershipOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let list_scalar = if let Some(constant) = list.as_constant() {
            constant
        } else if let Some(set) = PreparedSet::set_of(list) {
            set.list()
        } else {
            return Ok(None);
        };
        let list_scalar = list_scalar.as_list();
        let Some(elements) = list_scalar.element_values() else {
            return Ok(None);
        };

        // Encoding both operands as binary would hide an invalid input type.
        if !list_scalar
            .element_dtype()
            .eq_ignore_nullability(element.dtype())
        {
            return Ok(None);
        }

        if elements.len().saturating_mul(MIN_ROWS_PER_LIST_ELEMENT) > element.len() {
            return Ok(None);
        }

        // A null element has no compressed form and sends the whole list back to
        // the generic path, so find that out before compressing any of it.
        if elements.iter().any(Option::is_none) {
            return Ok(None);
        }

        let compressor = element.compressor();
        // SQL IN includes element nullability in its result even when every element is valid.
        let nullability = list_scalar.element_dtype().nullability();
        let mut codes = Vec::with_capacity(elements.len());
        for value in elements {
            let bytes = match value {
                Some(ScalarValue::Utf8(value)) => value.as_bytes(),
                Some(ScalarValue::Binary(value)) => value.as_slice(),
                _ => return Ok(None),
            };
            codes.push(Scalar::binary(
                ByteBuffer::from(compressor.compress(bytes)),
                nullability,
            ));
        }

        let code_list = Scalar::list(
            DType::Binary(nullability),
            codes,
            list.dtype().nullability(),
        );
        let needles = element.codes().into_array();
        options
            .try_new_array(
                ConstantArray::new(code_list, needles.len()).into_array(),
                needles,
            )?
            .into_array()
            .execute::<BoolArray>(ctx)
            .map(|array| Some(array.into_array()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::bool::BoolArrayExt;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_error::VortexResult;
    use vortex_functions::list_contains::InList;
    use vortex_functions::list_contains::ListContains;
    use vortex_functions::list_contains::PreparedSet;
    use vortex_session::VortexSession;

    use super::MIN_ROWS_PER_LIST_ELEMENT;
    use crate::fsst_compress;
    use crate::fsst_train_compressor;

    /// The result row by row, with `None` for an invalid slot.
    fn bool_answers(
        result: &vortex_array::Array<vortex_array::arrays::Bool>,
        ctx: &mut vortex_array::ExecutionCtx,
    ) -> Vec<Option<bool>> {
        let bits = result.bit_buffer_view();
        let validity = result
            .validity()
            .expect("validity")
            .execute_mask(bits.len(), ctx)
            .expect("validity mask");
        (0..bits.len())
            .map(|i| validity.value(i).then(|| bits.value(i)))
            .collect()
    }

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_array::initialize(&session);
        vortex_functions::initialize(&session);
        crate::initialize(&session);
        session
    });

    /// The values the tests below compress. Deliberately includes an empty
    /// string, a value sharing a long prefix with another, and nulls. A null
    /// needle answers null against a list with elements, SQL's answer to
    /// `NULL IN (...)`, and `false` against an empty one.
    const VALUES: [Option<&str>; 8] = [
        Some("hello"),
        None,
        Some("world"),
        Some(""),
        Some("a value long enough to need a buffer 1"),
        Some("a value long enough to need a buffer 2"),
        Some("hello"),
        None,
    ];

    /// Rows in the test column.
    ///
    /// The kernel declines below [`MIN_ROWS_PER_LIST_ELEMENT`] rows per list
    /// element, so the longest list the tests use needs a column this size
    /// before the kernel will engage at all. `VALUES` is cycled to fill it, so
    /// the answers repeat with the same period.
    const ROWS: usize = 8 * 32 * 2;

    fn answers(
        list: Vec<&str>,
        needle_nullability: Nullability,
    ) -> VortexResult<Vec<Option<bool>>> {
        answers_over(&VALUES, list, needle_nullability)
    }

    /// Answers over `column` cycled to [`ROWS`] rows, asserting that the
    /// compressed and uncompressed paths agree.
    fn answers_over(
        column: &[Option<&str>],
        list: Vec<&str>,
        needle_nullability: Nullability,
    ) -> VortexResult<Vec<Option<bool>>> {
        assert!(
            list.len() * MIN_ROWS_PER_LIST_ELEMENT <= ROWS,
            "a {}-element list needs {} rows for the kernel to engage, column has {ROWS}",
            list.len(),
            list.len() * MIN_ROWS_PER_LIST_ELEMENT,
        );
        let mut ctx = SESSION.create_execution_ctx();
        let plain = VarBinArray::from_iter(
            (0..ROWS).map(|i| column[i % column.len()]),
            DType::Utf8(needle_nullability),
        )
        .into_array();
        let compressor = fsst_train_compressor(&plain, &mut ctx)?;
        let compressed = fsst_compress(&plain, &compressor, &mut ctx)?.into_array();

        let list = Scalar::list(
            Arc::new(DType::Utf8(Nullability::NonNullable)),
            list.into_iter()
                .map(|value| Scalar::utf8(value, Nullability::NonNullable))
                .collect(),
            Nullability::NonNullable,
        );

        let mut results = Vec::new();
        for needles in [plain, compressed] {
            let len = needles.len();
            let result =
                ListContains::try_new(ConstantArray::new(list.clone(), len).into_array(), needles)?
                    .into_array()
                    .execute::<BoolArray>(&mut ctx)?;
            results.push(bool_answers(&result, &mut ctx));
        }

        // The compressed answer must equal the uncompressed one; the tests then
        // only have to assert the latter.
        assert_eq!(results[0], results[1], "FSST answer diverged from VarBin");

        // The column is `VALUES` cycled, so the answers are too. Checking that
        // and returning one period keeps the expectations readable while the
        // column stays long enough to reach the kernel.
        let answers = results.remove(1);
        let period = &answers[..column.len()];
        for (chunk, at) in answers
            .chunks(column.len())
            .zip((0..).step_by(column.len()))
        {
            assert_eq!(chunk, period, "answers stopped repeating at row {at}");
        }
        Ok(period.to_vec())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn prepared_sql_in_uses_codes_and_preserves_nullability() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let plain = VarBinArray::from_iter_nonnull(
            (0..ROWS).map(|i| if i % 2 == 0 { "hello" } else { "world" }),
            DType::Utf8(Nullability::NonNullable),
        )
        .into_array();
        let compressor = fsst_train_compressor(&plain, &mut ctx)?;
        let compressed = fsst_compress(&plain, &compressor, &mut ctx)?.into_array();
        let list = Scalar::list(
            DType::Utf8(Nullability::Nullable),
            vec![Scalar::utf8("hello", Nullability::Nullable)],
            Nullability::NonNullable,
        );
        let set = PreparedSet::try_new_array(list, ROWS)?;
        let parent = InList::try_new(compressed.clone(), set)?.into_array();
        let result = ctx
            .execute_parent(&parent, &compressed, 0)?
            .expect("the FSST kernel should answer SQL IN");
        assert_eq!(result.dtype(), &DType::Bool(Nullability::Nullable));
        assert_eq!(
            bool_answers(&result.execute::<BoolArray>(&mut ctx)?, &mut ctx),
            (0..ROWS).map(|i| Some(i % 2 == 0)).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn null_list_element_defers_to_sql_membership() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let plain = VarBinArray::from_iter(
            (0..ROWS).map(|i| VALUES[i % VALUES.len()]),
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let compressor = fsst_train_compressor(&plain, &mut ctx)?;
        let compressed = fsst_compress(&plain, &compressor, &mut ctx)?.into_array();
        let dtype = DType::Utf8(Nullability::Nullable);
        let list = Scalar::list(
            dtype.clone(),
            vec![
                Scalar::null(dtype),
                Scalar::utf8("world", Nullability::Nullable),
            ],
            Nullability::NonNullable,
        );
        let set = PreparedSet::try_new_array(list, ROWS)?;
        let parent = InList::try_new(compressed.clone(), set)?.into_array();
        assert!(ctx.execute_parent(&parent, &compressed, 0)?.is_none());
        let result = parent.execute::<BoolArray>(&mut ctx)?;
        assert_eq!(
            bool_answers(&result, &mut ctx),
            (0..ROWS)
                .map(|i| (VALUES[i % VALUES.len()] == Some("world")).then_some(true))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn probes_compressed_codes() -> VortexResult<()> {
        assert_eq!(
            answers(
                vec!["hello", "world", "absent", "also absent", "and another"],
                Nullability::Nullable
            )?,
            vec![
                Some(true),
                None,
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                Some(true),
                None
            ]
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn empty_string_is_a_code_like_any_other() -> VortexResult<()> {
        assert_eq!(
            answers(vec!["", "a", "b", "c"], Nullability::Nullable)?,
            vec![
                Some(false),
                None,
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                None
            ]
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_shared_prefix_does_not_collide() -> VortexResult<()> {
        // The two long values differ only in their final byte, so a code
        // comparison that stopped at a prefix would answer both alike.
        assert_eq!(
            answers(
                vec![
                    "a value long enough to need a buffer 1",
                    "q",
                    "qq",
                    "qqq",
                    "qqqq"
                ],
                Nullability::Nullable
            )?,
            vec![
                Some(false),
                None,
                Some(false),
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                None
            ]
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn short_list_below_the_probe_threshold() -> VortexResult<()> {
        assert_eq!(
            answers(vec!["hello", ""], Nullability::Nullable)?,
            vec![
                Some(true),
                None,
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                Some(true),
                None
            ]
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn empty_list_matches_nothing() -> VortexResult<()> {
        assert_eq!(
            answers(vec![], Nullability::Nullable)?,
            vec![Some(false); VALUES.len()]
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn non_nullable_needles() -> VortexResult<()> {
        assert_eq!(
            answers_over(
                &["a", "b", "c", "d"].map(Some),
                vec!["a", "c", "e", "f"],
                Nullability::NonNullable
            )?,
            vec![Some(true), Some(false), Some(true), Some(false)]
        );
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn mismatched_element_type_is_rejected() -> VortexResult<()> {
        // A `List<Binary>` against `Utf8` needles is not a valid `list_contains`:
        // the generic path rejects it. The FSST kernel must not answer it.
        let mut ctx = SESSION.create_execution_ctx();
        let plain =
            VarBinArray::from_iter(["a", "b"].map(Some), DType::Utf8(Nullability::NonNullable))
                .into_array();
        let compressor = fsst_train_compressor(&plain, &mut ctx)?;
        let compressed = fsst_compress(&plain, &compressor, &mut ctx)?.into_array();

        let binary_list = Scalar::list(
            Arc::new(DType::Binary(Nullability::NonNullable)),
            vec![
                Scalar::binary(
                    vortex_buffer::ByteBuffer::copy_from(b"a"),
                    Nullability::NonNullable,
                ),
                Scalar::binary(
                    vortex_buffer::ByteBuffer::copy_from(b"c"),
                    Nullability::NonNullable,
                ),
            ],
            Nullability::NonNullable,
        );

        let run = |needles: vortex_array::ArrayRef| {
            let len = needles.len();
            ListContains::try_new(
                ConstantArray::new(binary_list.clone(), len).into_array(),
                needles,
            )
            .and_then(|a| {
                a.into_array()
                    .execute::<BoolArray>(&mut SESSION.create_execution_ctx())
            })
        };

        let varbin = run(plain);
        let fsst = run(compressed);
        assert!(
            varbin.is_err(),
            "generic path should reject the type mismatch"
        );
        assert!(
            fsst.is_err(),
            "FSST kernel answered a type mismatch the generic path rejects"
        );
        Ok(())
    }
}
