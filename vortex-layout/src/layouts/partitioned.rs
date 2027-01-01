// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use futures::future::try_join_all;
use futures::try_join;
use itertools::Itertools;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::StructArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::scalar_fn::builtin::get_item::GetItem;
use vortex_array::scalar_fn::builtin::pack::Pack;
use vortex_array::validity::Validity;
use vortex_error::VortexError;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_expr::analysis::Annotation;
use vortex_expr::transform::BoundPartitionedExpr;
use vortex_expr::traversal::TraversalOrder;
use vortex_expr::traversal::pre_order_visit_down;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::ArrayFuture;

/// A bound partitioned expression, cached together with what its evaluation needs, so that
/// neither has to be rebuilt per split.
pub(crate) struct PartitionedEval<P> {
    expr: BoundPartitionedExpr<P>,
    /// Set when the root only packs partition results, see [`RootFields`].
    root_fields: Option<RootFields>,
    /// Whether each partition may evaluate as a mask even on excluded rows.
    mask_safe: Box<[bool]>,
}

/// A root of the form `pack(name: $.partition, ...)`, which assembles partition results into a
/// non-nullable struct without computing anything.
///
/// Evaluating it as an expression would build and reduce one scalar function array per field on
/// every split, which dominates projections of wide structs.
struct RootFields {
    names: FieldNames,
    /// The index of the partition backing each output field.
    partitions: Vec<usize>,
}

impl<P> PartitionedEval<P> {
    pub(crate) fn new(mut expr: BoundPartitionedExpr<P>) -> VortexResult<Self>
    where
        P: Annotation,
        FieldName: From<P>,
    {
        expr.collapse_single_partitions()?;
        let root_fields = RootFields::try_new(&expr);
        let mask_safe = expr
            .partitions
            .iter()
            .map(can_mask_selected_rows)
            .collect::<VortexResult<_>>()?;
        Ok(Self {
            expr,
            root_fields,
            mask_safe,
        })
    }
}

/// A mask loses nulls and may evaluate rows outside the selection. Even an infallible
/// comparison can have a fallible child, such as checked arithmetic.
fn can_mask_selected_rows(expr: &BoundExpression) -> VortexResult<bool> {
    if !matches!(expr.dtype(), DType::Bool(Nullability::NonNullable)) {
        return Ok(false);
    }
    let mut safe = true;
    pre_order_visit_down(expr, |node| {
        if node
            .as_scalar()
            .is_some_and(|f| !f.signature().is_infallible())
        {
            safe = false;
            return Ok(TraversalOrder::Stop);
        }
        Ok(TraversalOrder::Continue)
    })?;
    Ok(safe)
}

impl RootFields {
    fn try_new<P>(expr: &BoundPartitionedExpr<P>) -> Option<Self> {
        let pack = expr.root.as_opt::<Pack>()?;
        if pack.nullability.is_nullable() {
            return None;
        }
        let positions: HashMap<&FieldName, usize> = expr
            .partition_names
            .iter()
            .enumerate()
            .map(|(idx, name)| (name, idx))
            .collect();
        let partitions = expr
            .root
            .children()
            .iter()
            .map(|child| {
                let name = child.as_opt::<GetItem>()?;
                if !child.children()[0].is_root() {
                    return None;
                }
                positions.get(name).copied()
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            names: pack.names.clone(),
            partitions,
        })
    }
}

impl<P: Send + Sync + 'static> PartitionedEval<P> {
    pub(crate) fn into_mask_future(
        self: Arc<Self>,
        mask: MaskFuture,
        mask_fn: impl Fn(&P, &BoundExpression, MaskFuture) -> VortexResult<MaskFuture>,
        array_fn: impl Fn(&P, &BoundExpression, MaskFuture) -> VortexResult<ArrayFuture>,
        session: VortexSession,
    ) -> VortexResult<MaskFuture> {
        if mask.peek().is_some_and(Mask::all_false) {
            return Ok(mask);
        }
        let all_rows = mask.peek().is_some_and(Mask::all_true);
        // Register each read once, before awaiting the selection, so overlapping splits can
        // share dictionary predicates and index probes.
        let field_evals: Vec<_> = self
            .expr
            .partition_annotations
            .iter()
            .zip_eq(self.expr.partitions.iter())
            .zip_eq(self.mask_safe.iter())
            .map(|((annotation, expr), &safe)| {
                if safe
                    || (all_rows && matches!(expr.dtype(), DType::Bool(Nullability::NonNullable)))
                {
                    Ok::<_, VortexError>(PartitionEval::Mask(mask_fn(
                        annotation,
                        expr,
                        mask.clone(),
                    )?))
                } else {
                    Ok(PartitionEval::Array(array_fn(
                        annotation,
                        expr,
                        mask.clone(),
                    )?))
                }
            })
            .try_collect()?;

        Ok(MaskFuture::new(mask.len(), async move {
            let mask = mask.await?;
            if mask.all_false() {
                return Ok(mask);
            }
            // Mask results use split positions. Compact them to the same ranks as projections
            // before evaluating the root, which may itself be fallible.
            let field_arrays = try_join_all(field_evals.into_iter().map(|eval| {
                let selection = &mask;
                async move {
                    match eval {
                        PartitionEval::Mask(eval) => {
                            let array = eval.await?.into_array();
                            if selection.all_true() {
                                Ok(array)
                            } else {
                                array.filter(selection.clone())
                            }
                        }
                        PartitionEval::Array(eval) => eval.await,
                    }
                }
            }))
            .await?;

            let root_scope = StructArray::try_new(
                self.expr.partition_names.clone(),
                field_arrays,
                mask.true_count(),
                Validity::NonNullable,
            )?
            .into_array();

            let mut ctx = session.create_execution_ctx();
            let root_mask = root_scope
                .apply_bound(&self.expr.root)?
                .fill_null(false)?
                .execute::<Mask>(&mut ctx)?;
            Ok(mask.intersect_by_rank(&root_mask))
        }))
    }

    pub(crate) fn into_array_future(
        self: Arc<Self>,
        mask: MaskFuture,
        array_fn: impl Fn(&P, &BoundExpression, MaskFuture) -> VortexResult<ArrayFuture>,
    ) -> VortexResult<ArrayFuture> {
        // Construct evaluations for each child.
        let field_evals: Vec<_> = self
            .expr
            .partition_annotations
            .iter()
            .zip_eq(self.expr.partitions.iter())
            .map(|(annotation, expr)| array_fn(annotation, expr, mask.clone()))
            .try_collect()?;

        Ok(Box::pin(async move {
            // TODO(ngates): ideally we'd spawn these so the CPU can be utilized more effectively.
            let field_arrays = try_join_all(field_evals);
            let (field_arrays, mask) = try_join!(field_arrays, mask)?;

            if let Some(root_fields) = &self.root_fields {
                let fields = root_fields
                    .partitions
                    .iter()
                    .map(|&idx| field_arrays[idx].clone())
                    .collect::<Vec<_>>();
                return Ok(StructArray::try_new(
                    root_fields.names.clone(),
                    fields,
                    mask.true_count(),
                    Validity::NonNullable,
                )?
                .into_array());
            }

            let root_scope = StructArray::try_new(
                self.expr.partition_names.clone(),
                field_arrays,
                mask.true_count(),
                Validity::NonNullable,
            )?
            .into_array();

            root_scope.apply_bound(&self.expr.root)
        }))
    }
}

enum PartitionEval {
    Mask(MaskFuture),
    Array(ArrayFuture),
}
