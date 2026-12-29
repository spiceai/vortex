// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::TryFutureExt;
use futures::future::BoxFuture;
use futures::try_join;
use parking_lot::Mutex;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::dtype::Nullability;
use vortex_array::expr::BoundExpression;
use vortex_array::expr::ExactBoundExpr;
use vortex_array::expr::bound::pack as bound_pack;
use vortex_array::expr::root;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar_fn::is_negative_cost;
use vortex_error::SharedVortexResult;
use vortex_error::VortexError;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::direct_bound_annotations;
use vortex_expr::label_bound_tree;
use vortex_expr::transform::partition_bound_annotations;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use super::DictLayout;
use crate::LayoutReader;
use crate::LayoutReaderRef;
use crate::RowSplits;
use crate::SplitRange;
use crate::arrays::shared::Shared;
use crate::layouts::WeakArrayFuture;
use crate::layouts::WeakArraySlot;
use crate::segments::SegmentSource;
use crate::segments::mark_pending_wait;

pub struct DictReader {
    layout: DictLayout,
    name: Arc<str>,
    session: VortexSession,

    /// Length of the values array
    values_len: usize,
    /// Active dict values array shared across concurrent and overlapping readers of this chunk.
    values_array: WeakArraySlot,
    /// Active expression evaluations on the values array shared across active readers.
    values_evals: Mutex<Vec<(ExactBoundExpr, WeakArraySlot)>>,

    values: LayoutReaderRef,
    codes: LayoutReaderRef,
}

impl DictReader {
    pub(super) fn try_new(
        layout: DictLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
        ctx: crate::LayoutReaderContext,
    ) -> VortexResult<Self> {
        let values_layout = layout
            .slot(0)?
            .vortex_expect("DictLayout always has a values child");
        let codes_layout = layout
            .slot(1)?
            .vortex_expect("DictLayout always has a codes child");
        let values_len = usize::try_from(values_layout.row_count())?;
        let values = values_layout.new_reader(
            format!("{name}.values").into(),
            Arc::clone(&segment_source),
            &session,
            &ctx,
        )?;
        let codes = codes_layout.new_reader(
            format!("{name}.codes").into(),
            segment_source,
            &session,
            &ctx,
        )?;

        Ok(Self {
            layout,
            name,
            session,
            values_len,
            values_array: WeakArraySlot::new(),
            values_evals: Mutex::new(Vec::new()),
            values,
            codes,
        })
    }

    fn values_array(&self) -> WeakArrayFuture {
        self.values_array.get_or_init(|| {
            let values_len = self.values_len;
            let root = root()
                .bind(self.values.dtype())
                .vortex_expect("root must bind against the dictionary values dtype");
            self.values
                .projection_evaluation(
                    &(0..values_len as u64),
                    &root,
                    MaskFuture::new_true(values_len),
                )
                .vortex_expect("must construct dict values array evaluation")
                .map_err(Arc::new)
                .map(move |array| Ok(Shared::new(array?).into_array()))
                .boxed()
        })
    }

    // This is the dict values array without canonicalization, if not already canonical
    fn values_array_uncanonical(&self) -> BoxFuture<'static, SharedVortexResult<ArrayRef>> {
        if let Some(shared) = self.values_array.get() {
            return shared.boxed();
        }
        let values_len = self.values_len;
        let root = root()
            .bind(self.values.dtype())
            .vortex_expect("root must bind against the dictionary values dtype");
        self.values
            .projection_evaluation(
                &(0..values_len as u64),
                &root,
                MaskFuture::new_true(values_len),
            )
            .vortex_expect("must construct dict values array evaluation")
            .map_err(Arc::new)
            .boxed()
    }

    fn values_eval(&self, expr: BoundExpression) -> WeakArrayFuture {
        // This is unsound since we cannot be sure that all the values are referenced in the query
        // after applying the filter, so if the expression is fallible this might fail when it
        // shouldn't.
        // TODO(joe): fixme

        let key = ExactBoundExpr(expr.clone());
        let mut entries = self.values_evals.lock();
        let mut found = None;
        entries.retain(|(entry_key, slot)| {
            if *entry_key == key {
                found = Some(slot.clone());
                true
            } else {
                slot.is_live()
            }
        });
        let slot = match found {
            Some(slot) => slot,
            None => {
                let slot = WeakArraySlot::new();
                entries.push((key, slot.clone()));
                slot
            }
        };

        // Initialize while holding `entries` so another thread cannot prune the new slot as dead
        // before it transitions to `InFlight`. Lock order stays `values_evals` -> `slot` -> `values_array`.
        slot.get_or_init(|| {
            self.values_array_uncanonical()
                .map(move |array| {
                    let array = array?.apply_bound(&expr)?;
                    Ok(Shared::new(array).into_array())
                })
                .boxed()
        })
    }
}

// On expression pushdown, "inner" is packed as field with this name.
// "outer" expects this name as input.
const PUSHDOWN_ANNOTATION: &str = "";

/// Split expression into two parts:
///
/// left is the outer part that we want to apply to array after canonicalizing.
/// right is the optional inner part that we want to apply to array before
/// canonicalizing.
///
/// We want to push to the array only if the expression has a negative cost, is infallible, and is
/// strict. Strictness ensures dictionary null codes still force a null result after pushdown.
fn split_expression_for_pushdown(
    expr: &BoundExpression,
) -> VortexResult<(BoundExpression, Option<BoundExpression>)> {
    let references_root =
        label_bound_tree(expr, BoundExpression::is_root, |acc, &child| acc | child);
    let annotations = direct_bound_annotations(expr, |expr: &BoundExpression| {
        let Some(scalar_fn) = expr.as_scalar() else {
            return vec![];
        };
        let signature = scalar_fn.signature();
        if signature.is_infallible()
            && signature.is_strict()
            && is_negative_cost(scalar_fn.id())
            && references_root
                .get(&ExactBoundExpr(expr.clone()))
                .copied()
                .unwrap_or(true)
        {
            vec![PUSHDOWN_ANNOTATION]
        } else {
            vec![]
        }
    });
    let partition = partition_bound_annotations(expr.clone(), annotations)?;
    if partition.partitions.is_empty() {
        Ok((partition.root, None))
    } else {
        debug_assert_eq!(1, partition.partitions.len());
        Ok((partition.root, Some(partition.partitions[0].clone())))
    }
}

impl LayoutReader for DictReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count()
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        self.codes.register_splits(field_mask, split_range, splits)
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        // NOTE: we can get the values here, convert expression to the codes domain, and push down
        // to the codes child. We don't do that here because:
        // - Reading values only for an approx filter is expensive
        // - In practice, all stats based pruning evaluation should be already done upstream of this dict reader
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        // TODO(joe): fix up expr partitioning with fallibility and strictness annotations
        let values_eval = self.values_eval(expr.clone());

        // We register interest on the entire codes row_range for now, there
        // is no straightforward shift into the codes domain we can do to the expression
        // without reading values.
        let root = root().bind(self.codes.dtype())?;
        let codes_eval =
            self.codes
                .projection_evaluation(row_range, &root, MaskFuture::new_true(mask.len()))?;

        let session = self.session.clone();

        Ok(MaskFuture::new(mask.len(), async move {
            // Join on the I/O futures first, before the mask.
            let (codes, values) = try_join!(
                codes_eval,
                mark_pending_wait(values_eval).map_err(VortexError::from)
            )?;
            let mask = mask.await?;

            let mut ctx = session.create_execution_ctx();
            let dict_mask = values
                .take(codes)?
                .fill_null(false)?
                .execute::<Mask>(&mut ctx)?;

            Ok(mask.bitand(&dict_mask))
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        // TODO: fix up expr partitioning with fallibility and strictness annotations
        let codes_root = root().bind(self.codes.dtype())?;
        let codes_eval = self
            .codes
            .projection_evaluation(row_range, &codes_root, mask)
            .map_err(|err| err.with_context("While evaluating projection on codes"))?;

        let (expr_outer, expr_inner) = split_expression_for_pushdown(expr)?;

        let values_eval: BoxFuture<'static, VortexResult<ArrayRef>> =
            if let Some(inner) = expr_inner {
                // "outer" takes a struct field with PUSHDOWN_ANNOTATION name, so
                // pack inner with this name as well
                let inner = bound_pack([(PUSHDOWN_ANNOTATION, inner)], Nullability::NonNullable);

                // We can't use values_eval as it uses values_array_uncanonical
                // which in turn gets populated from self.values. If
                // self.values_array() is called first, it will populate
                // self.values with uncompressed data. Supply uncached data
                let values_len = self.values_len;
                let values_root = root().bind(self.values.dtype())?;
                self.values
                    .projection_evaluation(
                        &(0..values_len as u64),
                        &values_root,
                        MaskFuture::new_true(values_len),
                    )
                    .vortex_expect("must construct dict values array evaluation")
                    .map(move |array| Ok(Shared::new(array?.apply_bound(&inner)?).into_array()))
                    .boxed()
            } else {
                self.values_array().map_err(VortexError::from).boxed()
            };
        let full_count = self.layout.row_count();
        let all_values_referenced = self.layout.has_all_values_referenced();
        Ok(async move {
            let (values, codes) = try_join!(mark_pending_wait(values_eval), codes_eval)?;

            // A range or mask can drop the only code referencing a value.
            // Projection preserves order and never duplicates codes.
            let all_values_referenced =
                all_values_referenced && u64::try_from(codes.len()).ok() == Some(full_count);

            // SAFETY: Layout was validated at write time.
            //  * The codes dtype is guaranteed to be an integer type from the layout
            //  * The codes child reader ensures the correct dtype.
            //  * The layout stores `all_values_referenced` and if this is malicious then it must
            //    only affect correctness not memory safety.
            let array = unsafe {
                DictArray::new_unchecked(codes, values)
                    .set_all_values_referenced(all_values_referenced)
            }
            .into_array()
            .optimize()?;

            array.apply_bound(&expr_outer)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use futures::FutureExt;
    use futures::channel::oneshot;
    use futures::future::BoxFuture;
    use futures::future::Shared;
    use parking_lot::Mutex;
    use rstest::rstest;
    use vortex_array::ArrayContext;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray as _;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Dict;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::dict::DictArrayExt;
    use vortex_array::arrays::dict::DictArraySlotsExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldName;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::expr::BoundExpression;
    use vortex_array::expr::Expression;
    use vortex_array::expr::bound::pack as bound_pack;
    use vortex_array::expr::byte_length;
    use vortex_array::expr::cast;
    use vortex_array::expr::eq;
    use vortex_array::expr::get_item;
    use vortex_array::expr::is_not_null;
    use vortex_array::expr::like;
    use vortex_array::expr::lit;
    use vortex_array::expr::pack;
    use vortex_array::expr::root;
    use vortex_array::validity::Validity;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;
    use vortex_io::runtime::Handle;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSession;
    use vortex_io::session::RuntimeSessionExt;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::DictReader;
    use crate::Layout;
    use crate::LayoutId;
    use crate::LayoutRef;
    use crate::LayoutStrategy;
    use crate::layouts::dict::Dict as DictLayout;
    use crate::layouts::dict::reader::PUSHDOWN_ANNOTATION;
    use crate::layouts::dict::reader::split_expression_for_pushdown;
    use crate::layouts::dict::writer::DictLayoutOptions;
    use crate::layouts::dict::writer::DictStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::scan::split_gate::GatedSplit;
    use crate::scan::split_gate::SplitGate;
    use crate::segments::SegmentFuture;
    use crate::segments::SegmentId;
    use crate::segments::SegmentSource;
    use crate::segments::TestSegments;
    use crate::segments::WaitMarkedSegmentSource;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::sequence::SequentialStreamAdapter;
    use crate::sequence::SequentialStreamExt;
    use crate::session::LayoutSession;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    // FIXME(ngates): Deprecate the global `runtime::single::block_on` helper and require tests
    // to call `block_on` on an explicit runtime instance.
    fn session_with_handle(handle: Handle) -> VortexSession {
        VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>()
            .with_handle(handle)
    }

    async fn write_dict_layout(
        array: ArrayRef,
        session: &VortexSession,
    ) -> (LayoutRef, Arc<TestSegments>) {
        let strategy = DictStrategy::new(
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            FlatLayoutStrategy::default(),
            DictLayoutOptions::default(),
            Arc::new(
                BtrBlocksCompressorBuilder::from_session(session)
                    .unrestricted()
                    .build(),
            ),
        );
        let segments = Arc::new(TestSegments::default());
        let (ptr, eof) = SequenceId::root().split();
        let dtype = array.dtype().clone();
        let layout = strategy
            .write_stream(
                ArrayContext::empty().into(),
                Arc::<TestSegments>::clone(&segments),
                SequentialStreamAdapter::new(dtype, array.to_array_stream().sequenced(ptr))
                    .sendable(),
                eof,
                session,
            )
            .await
            .unwrap();
        (layout, segments)
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn reading_nested_packs_works() {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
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

            let array = VarBinArray::from_iter(
                [
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                ],
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let array_to_write = array.clone();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout: LayoutRef = strategy
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        DType::Utf8(Nullability::Nullable),
                        array_to_write.to_array_stream().sequenced(ptr),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let expression = pack(
                [(
                    "top",
                    pack([("one", root()), ("two", root())], Nullability::NonNullable),
                )],
                Nullability::NonNullable,
            );
            assert!(layout.encoding_id() == LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expression = expression.bind(reader.dtype()).unwrap();
            let actual = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expression,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();
            let expected = StructArray::try_new(
                FieldNames::from([FieldName::from("top")]),
                vec![
                    StructArray::try_new(
                        FieldNames::from([FieldName::from("one"), FieldName::from("two")]),
                        vec![array.clone(), array],
                        9,
                        Validity::NonNullable,
                    )
                    .unwrap()
                    .into_array(),
                ],
                9,
                Validity::NonNullable,
            )
            .unwrap()
            .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        })
    }

    #[rstest]
    #[case::all_true_case(
        vec![Some(""), None, Some("")], // Dict values: [""]
        "", // Filter for empty string
        vec![true, false, true], // Expected: nulls excluded, all dict values match
    )]
    #[case::all_false_case(
        vec![Some("x"), None, Some("x")], // Dict values: ["x"]
        "", // Filter for empty string
        vec![false, false, false], // Expected: all false, no dict values match
    )]
    fn shortpathes_filtering(
        #[case] data: Vec<Option<&str>>,
        #[case] filter_value: &str,
        #[case] expected: Vec<bool>,
    ) {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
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

            let array =
                VarBinArray::from_iter(data, DType::Utf8(Nullability::Nullable)).into_array();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout: LayoutRef = strategy
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        DType::Utf8(Nullability::Nullable),
                        array.to_array_stream().sequenced(ptr),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let filter = eq(
                root(),
                lit(vortex_array::scalar::Scalar::utf8(
                    filter_value,
                    Nullability::Nullable,
                )),
            );
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let filter = filter.bind(reader.dtype()).unwrap();
            let mask = reader
                .filter_evaluation(&(0..3), &filter, MaskFuture::new_true(3))
                .unwrap()
                .await
                .unwrap();

            assert_arrays_eq!(mask.into_array(), BoolArray::from_iter(expected), &mut ctx);
        })
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn reading_is_null_works() {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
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

            let array = VarBinArray::from_iter(
                [
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                    Some("abc"),
                    Some("def"),
                    None,
                ],
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let array_to_write = array.clone();
            let array_ctx = ArrayContext::empty();

            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let layout: LayoutRef = strategy
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    SequentialStreamAdapter::new(
                        DType::Utf8(Nullability::Nullable),
                        array_to_write.to_array_stream().sequenced(ptr),
                    )
                    .sendable(),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let expression = is_not_null(root());
            assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expression = expression.bind(reader.dtype()).unwrap();
            let actual = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expression,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();
            let expected = array
                .validity()
                .unwrap()
                .execute_mask(array.len(), &mut ctx)
                .unwrap()
                .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        })
    }

    #[expect(clippy::disallowed_methods, reason = "test-only id")]
    #[test]
    fn reading_byte_length_pushdown_works() {
        let array = VarBinArray::from_iter(
            [
                Some("abc"),
                Some("defg"),
                None,
                Some("abc"),
                Some("defg"),
                None,
                Some("abc"),
                Some("defg"),
                None,
            ],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();

        let expected = array
            .clone()
            .apply(&byte_length(root()))
            .unwrap()
            .into_array();

        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let (layout, segments) = write_dict_layout(array, &session).await;
            assert_eq!(layout.encoding_id(), LayoutId::new("vortex.dict"));
            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expression = byte_length(root()).bind(reader.dtype()).unwrap();
            let actual = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expression,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap()
                .into_array();
            assert_arrays_eq!(actual, expected, &mut ctx);
        })
    }

    fn pushed_inner(exprs: impl IntoIterator<Item = Expression>) -> Expression {
        pack(
            exprs
                .into_iter()
                .enumerate()
                .map(|(idx, e)| (format!("_{idx}"), e)),
            Nullability::NonNullable,
        )
    }

    fn pushed_ref(idx: usize) -> Expression {
        get_item(format!("_{idx}"), get_item("", root()))
    }

    fn test_apply(
        original: Expression,
        outer: BoundExpression,
        inner: BoundExpression,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let array = VarBinArray::from_iter(
            [Some("abc"), Some("def"), None],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();

        let pushed_expr = bound_pack(
            [(FieldName::from(PUSHDOWN_ANNOTATION), inner)],
            Nullability::NonNullable,
        );
        let pushed = array.clone().apply_bound(&pushed_expr)?;
        let actual = pushed.apply_bound(&outer)?;
        let expected = array.apply(&original)?;
        assert_arrays_eq!(actual, expected, &mut ctx);
        Ok(())
    }

    fn split_bound(
        expr: Expression,
        dtype: &DType,
    ) -> VortexResult<(BoundExpression, Option<BoundExpression>)> {
        let bound = expr.bind(dtype)?;
        split_expression_for_pushdown(&bound)
    }

    fn pushed_scope(inner: &BoundExpression) -> DType {
        DType::Struct(
            StructFields::from_iter([(PUSHDOWN_ANNOTATION, inner.dtype().clone())]),
            Nullability::NonNullable,
        )
    }

    #[test]
    fn split_expr_root() {
        let (outer, inner) = split_bound(root(), &DType::Null).unwrap();
        assert_eq!(outer, root().bind(&DType::Null).unwrap());
        assert_eq!(inner, None);
    }

    #[test]
    fn split_expr_partial_pushdown() -> VortexResult<()> {
        // cast is fallible, thus not pushed
        let target = DType::Primitive(PType::I64, Nullability::Nullable);
        let expr = cast(byte_length(root()), target.clone());
        let dtype = DType::Utf8(false.into());
        let (outer, inner) = split_bound(expr.clone(), &dtype)?;
        let inner = inner.unwrap();
        // [0] = cast([1], dtype)
        // [1] = byte_length(root)
        assert_eq!(
            outer,
            cast(pushed_ref(0), target).bind(&pushed_scope(&inner))?
        );
        assert_eq!(inner, pushed_inner([byte_length(root())]).bind(&dtype)?);
        test_apply(expr, outer, inner)
    }

    #[test]
    fn split_expr_full_pushdown() -> VortexResult<()> {
        let expr = byte_length(root());
        let dtype = DType::Utf8(false.into());
        let (outer, inner) = split_bound(expr.clone(), &dtype)?;
        let inner = inner.unwrap();
        assert_eq!(outer, pushed_ref(0).bind(&pushed_scope(&inner))?);
        assert_eq!(inner, pushed_inner([byte_length(root())]).bind(&dtype)?);
        test_apply(expr, outer, inner)
    }

    #[test]
    fn split_expr_no_pushdown() {
        // like is fallible, thus not pushed. lit() does not reference root()
        let expr = like(root(), lit("abc"));
        let dtype = DType::Utf8(true.into());
        let (outer, inner) = split_bound(expr.clone(), &dtype).unwrap();
        assert_eq!(outer, expr.bind(&dtype).unwrap());
        assert_eq!(inner, None);
    }

    /// Holds every segment read until the test releases them, standing in for a remote store.
    struct HeldSegments {
        inner: Arc<TestSegments>,
        /// The segment of every read requested so far.
        requested: Arc<Mutex<Vec<SegmentId>>>,
        released: Shared<oneshot::Receiver<()>>,
    }

    impl SegmentSource for HeldSegments {
        fn request(&self, id: SegmentId) -> SegmentFuture {
            self.requested.lock().push(id);
            let released = self.released.clone();
            let read = self.inner.request(id);
            async move {
                released
                    .await
                    .map_err(|_| vortex_err!("the held read was never released"))?;
                read.await
            }
            .boxed()
        }
    }

    /// Two splits that project one dict layout wait on one read of its values, and each lends
    /// its decode permit for that wait. The row masks are still pending, so neither split has
    /// read its codes: the wait on the values is the only marked wait of the split that did
    /// not start the read.
    #[test]
    fn splits_pending_on_one_dict_values_array_each_lend_their_decode_permit() -> VortexResult<()> {
        block_on(|handle| async move {
            let session = session_with_handle(handle);
            let array = VarBinArray::from_iter(
                (0..64)
                    .flat_map(|_| ["alpha", "beta", "gamma", "delta"])
                    .map(Some),
                DType::Utf8(Nullability::NonNullable),
            )
            .into_array();
            let (layout, segments) = write_dict_layout(array, &session).await;

            let requested = Arc::new(Mutex::new(Vec::new()));
            let (release, released) = oneshot::channel();
            let source: Arc<dyn SegmentSource> =
                Arc::new(WaitMarkedSegmentSource::new(HeldSegments {
                    inner: segments,
                    requested: Arc::clone(&requested),
                    released: released.shared(),
                }));
            let reader = layout.new_reader("dict".into(), source, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;

            let (resolve_masks, masks_resolved) = oneshot::channel::<()>();
            let masks_resolved = masks_resolved.shared();
            let read = |rows: Range<u64>| -> VortexResult<BoxFuture<'static, VortexResult<()>>> {
                let len = usize::try_from(rows.end - rows.start)?;
                let resolved = masks_resolved.clone();
                let mask = MaskFuture::new(len, async move {
                    resolved
                        .await
                        .map_err(|_| vortex_err!("the row mask was never resolved"))?;
                    Ok(Mask::new_true(len))
                });
                Ok(reader
                    .projection_evaluation(&rows, &expr, mask)?
                    .map(|array| array.map(drop))
                    .boxed())
            };

            let gate = SplitGate::new(1);
            let mut first = Box::pin(GatedSplit::new(read(0..128)?, Arc::clone(&gate)));
            let mut second = Box::pin(GatedSplit::new(read(128..256)?, Arc::clone(&gate)));
            assert!(futures::poll!(first.as_mut()).is_pending());
            assert!(futures::poll!(second.as_mut()).is_pending());
            let mut segments = requested.lock().clone();
            assert!(!segments.is_empty(), "the values must have been requested");
            let reads = segments.len();
            segments.sort_unstable();
            segments.dedup();
            assert_eq!(
                segments.len(),
                reads,
                "both splits must wait on one read of the values, not on a read each"
            );

            let third = GatedSplit::new(async {}, Arc::clone(&gate)).now_or_never();
            assert!(
                third.is_some(),
                "both splits waiting on the dict values must have lent the permit"
            );
            drop(third);

            resolve_masks
                .send(())
                .map_err(|()| vortex_err!("the row masks were dropped"))?;
            release
                .send(())
                .map_err(|()| vortex_err!("the held reads were dropped"))?;
            for split in [first, second] {
                let (rows, permit) = split.await;
                rows?;
                drop(permit);
            }
            Ok(())
        })
    }

    #[test]
    fn dict_projection_preserves_coverage_only_for_all_rows() -> VortexResult<()> {
        block_on(|handle| async {
            let session = session_with_handle(handle);
            let source = VarBinArray::from_iter(
                (0..64)
                    .flat_map(|_| ["alpha", "beta", "gamma", "delta"])
                    .map(Some),
                DType::Utf8(Nullability::NonNullable),
            )
            .into_array();
            let (layout, segments) = write_dict_layout(source, &session).await;
            let children = layout.children()?;
            let layout = Layout::<DictLayout>::new_with_all_values_referenced(
                Arc::clone(&children[0]),
                Arc::clone(&children[1]),
                true,
            )
            .into_layout();
            let reader =
                layout.new_reader("dict".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let full = reader.projection_evaluation(&(0..256), &expr, MaskFuture::new_true(256))?;
            let selected = Mask::from_iter((0..256).map(|i| i % 4 == 0));
            let part =
                reader.projection_evaluation(&(0..256), &expr, MaskFuture::ready(selected))?;
            let range = reader.projection_evaluation(&(1..3), &expr, MaskFuture::new_true(2))?;
            let (full, part, range) = futures::try_join!(full, part, range)?;
            for (result, expected) in [(full, true), (part, false), (range, false)] {
                let dict = result
                    .as_opt::<Dict>()
                    .vortex_expect("projection returns Dict");
                assert_eq!(dict.has_all_values_referenced(), expected);
                dict.validate_all_values_referenced(&mut session.create_execution_ctx())?;
            }
            Ok(())
        })
    }

    #[test]
    fn dict_reader_releases_values_and_evals_after_active_reads_drop() -> VortexResult<()> {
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

        block_on(|handle| async {
            let session = session_with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let source = VarBinArray::from_iter(
                (0..64)
                    .flat_map(|_| ["alpha", "beta", "gamma", "delta"])
                    .map(Some),
                DType::Utf8(Nullability::NonNullable),
            )
            .into_array();
            let (layout, segments) = write_dict_layout(source, &session).await;

            let requests = Arc::new(AtomicUsize::new(0));
            let counting: Arc<dyn SegmentSource> = Arc::new(CountingSegments {
                inner: Arc::clone(&segments),
                requests: Arc::clone(&requests),
            });
            let reader =
                layout.new_reader("dict".into(), counting, &session, &Default::default())?;
            let dict_reader = reader
                .as_any()
                .downcast_ref::<DictReader>()
                .vortex_expect("reader must be DictReader");
            let proj = root().bind(reader.dtype())?;
            let pred = eq(root(), lit("beta")).bind(reader.dtype())?;

            // Concurrent projection reads share the same values and codes segment fetches.
            let p1 = reader.projection_evaluation(&(0..128), &proj, MaskFuture::new_true(128))?;
            let p2 = reader.projection_evaluation(&(128..256), &proj, MaskFuture::new_true(128))?;
            let (a1, a2) = futures::join!(p1, p2);
            let a1 = a1?;
            let a2 = a2?;
            let reqs_after_concurrent = requests.load(Ordering::Relaxed);
            assert_eq!(reqs_after_concurrent, 2);
            assert!(
                dict_reader.values_array.is_live(),
                "DictReader must keep sharing values while returned DictArrays are alive"
            );

            // A follow-up read while earlier batches remain buffered reuses the exact same
            // Shared values instance without re-fetching the values segment.
            let a3 = reader
                .projection_evaluation(&(0..128), &proj, MaskFuture::new_true(128))?
                .await?;
            let d1 = a1.as_opt::<Dict>().vortex_expect("projection returns Dict");
            let d3 = a3.as_opt::<Dict>().vortex_expect("projection returns Dict");
            assert!(ArrayRef::ptr_eq(d1.values(), d3.values()));
            // Only the codes segment may be re-requested (values stays live via a1/a2).
            assert!(requests.load(Ordering::Relaxed) <= reqs_after_concurrent + 1);
            drop((a1, a2, a3));

            assert!(
                !dict_reader.values_array.is_live(),
                "DictReader must not retain values_array after active reads drop"
            );

            // Concurrent filter reads share the same values_eval future.
            let reqs_before_filter = requests.load(Ordering::Relaxed);
            let f1 = reader.filter_evaluation(&(0..128), &pred, MaskFuture::new_true(128))?;
            let f2 = reader.filter_evaluation(&(128..256), &pred, MaskFuture::new_true(128))?;
            let (m1, m2) = futures::join!(f1, f2);
            let m1 = m1?;
            let m2 = m2?;
            assert_eq!(m1.true_count() + m2.true_count(), 64);
            let reqs_after_filter = requests.load(Ordering::Relaxed);
            assert_eq!(reqs_after_filter, reqs_before_filter + 2);
            drop((m1, m2));

            assert!(
                dict_reader
                    .values_evals
                    .lock()
                    .iter()
                    .all(|(_, slot)| !slot.is_live()),
                "DictReader must not retain values_evals after active reads drop"
            );

            // A follow-up read with another predicate prunes the dead entry and re-fetches cleanly.
            let pred2 = eq(root(), lit("gamma")).bind(reader.dtype())?;
            let mask2 = reader
                .filter_evaluation(&(0..256), &pred2, MaskFuture::new_true(256))?
                .await?;
            assert_eq!(mask2.true_count(), 64);
            assert_eq!(dict_reader.values_evals.lock().len(), 1);
            assert!(requests.load(Ordering::Relaxed) > reqs_after_filter);

            let again = reader
                .projection_evaluation(&(0..4), &proj, MaskFuture::new_true(4))?
                .await?;
            let expected = VarBinArray::from_iter(
                ["alpha", "beta", "gamma", "delta"].map(Some),
                DType::Utf8(Nullability::NonNullable),
            )
            .into_array();
            assert_arrays_eq!(again, expected, &mut ctx);
            Ok(())
        })
    }
}
