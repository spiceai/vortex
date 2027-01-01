// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Core cascading compression flow.

use std::sync::Arc;

use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Extension;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeList;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::UnionArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::arrays::union::UnionArrayExt;
use vortex_array::arrays::union::UnionArraySlotsExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use super::CascadingCompressor;
use super::constant;
use super::plan::CompressionPlan;
use super::plan::Decision;
use super::plan::PlanState;
use super::reuse::NodeDecision;
use super::reuse::NodeRecorder;
use super::select::SelectedScheme;
use super::select::WinnerEstimate;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateScore;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;
use crate::trace;

/// A complete compressed output that a scheme produced while estimating its ratio.
///
/// An estimate callback may store one in its [`ArrayAndStats`]. Its size is a measurement, while
/// the winning scheme was picked on an estimate, so the compressor keeps the trial output
/// whenever it is smaller than what the winner actually produced.
#[derive(Debug)]
pub(crate) struct TrialOutput {
    /// The scheme that produced the output.
    pub(crate) scheme: SchemeId,
    /// The compressed array.
    pub(crate) array: ArrayRef,
}

/// A successful replay and the child decisions to commit if a challenge keeps it.
struct Replay {
    /// Scheme chosen on a previous chunk.
    scheme: SchemeId,
    /// Its output on the current chunk.
    array: ArrayRef,
    /// Compression ratio on the current chunk.
    ratio: f64,
    /// Child decisions made while compressing this chunk.
    attempt: Arc<NodeRecorder>,
}

/// Default scheme for `FixedSizeList` that keeps the list dense and compresses its elements and
/// validity. Competes on a sample against whole-list schemes (such as sparse) via `AlwaysUse`,
/// so only the winner runs on the full column.
#[derive(Debug)]
struct FixedSizeListDenseScheme;

impl Scheme for FixedSizeListDenseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.fixed_size_list.dense"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::FixedSizeList(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![FixedSizeList.id()]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let fsl_array = data
            .array()
            .clone()
            .execute::<FixedSizeListArray>(exec_ctx)?;
        compressor.compress_fsl_dense(&fsl_array, &compress_ctx, exec_ctx)
    }
}

/// Default scheme for `Extension` that compresses its underlying storage array. Competes on a
/// sample against extension schemes (such as temporal) via `AlwaysUse`, so only the winner runs on
/// the full column.
#[derive(Debug)]
struct ExtensionStorageScheme;

impl Scheme for ExtensionStorageScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.ext.storage"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Extension(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Extension.id()]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let ext_array = data.array().clone().execute::<ExtensionArray>(exec_ctx)?;
        compressor.compress_extension_storage(&ext_array, &compress_ctx, exec_ctx)
    }
}

/// The outcome of [`CascadingCompressor::choose_and_compress`].
enum Selection {
    /// A scheme, or the compressor's own empty, null or constant handling, produced a new array.
    Compressed(ArrayRef),
    /// Nothing beat the input, which is handed back as it was, with its null count when the
    /// statistics generated while choosing a scheme already hold it.
    Unchanged(ArrayRef, Option<u32>),
}

impl Selection {
    /// Hands back the input of an evaluation that nothing beat, keeping the null count its
    /// statistics found.
    fn unchanged(data: ArrayAndStats) -> Self {
        let null_count = data.cached_null_count();
        Selection::Unchanged(data.into_array(), null_count)
    }
}

impl CascadingCompressor {
    /// Compresses an array using cascading adaptive compression.
    ///
    /// First canonicalizes and compacts the array, then applies optimal compression schemes.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalization or compression fails.
    pub fn compress(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        self.compress_with_ctx(array, CompressorContext::new(), exec_ctx)
    }

    /// Compresses `array` starting from `compress_ctx`.
    pub(super) fn compress_with_ctx(
        &self,
        array: &ArrayRef,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let before_nbytes = exact_uncompressed_size(array, exec_ctx)?;
        let span = trace::compress_span(array.len(), array.dtype(), before_nbytes);
        let _enter = span.enter();

        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        let compressed = self.compress_canonical(compact, compress_ctx, exec_ctx)?;

        trace::record_compress_outcome(&span, before_nbytes, compressed.nbytes());

        Ok(compressed)
    }

    /// Compresses `array` like [`Self::compress`], and returns the schemes it chose as a plan
    /// that [`Self::compress_with_plan`] can replay on other arrays of the same dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalizing `array` or any scheme's compression fails.
    pub fn compress_recording(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<(ArrayRef, CompressionPlan)> {
        let state = PlanState::recording();
        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        let ctx = CompressorContext::new().with_plan(Arc::clone(&state));
        let compressed = self.compress_canonical(compact, ctx, exec_ctx)?;
        Ok((compressed, state.into_plan()))
    }

    /// Chooses the schemes for `array` without compressing all of it, returning them as a plan
    /// for [`Self::compress_with_plan`] to apply to `array`'s parts.
    ///
    /// The schemes are chosen on the same sample [`Self::compress`] would estimate
    /// them on for the whole of `array`, so applying the plan to slices of `array` encodes them
    /// as `array` itself would have been, even when its data differs from one part to another.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalizing the sample or any scheme's compression fails.
    pub fn plan_for(
        &self,
        array: &ArrayRef,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<CompressionPlan> {
        let sample = super::sample::sample_rows(array);
        Ok(self.compress_recording(&sample, exec_ctx)?.1)
    }

    /// Compresses `array` with the schemes `plan` recorded, without estimating any scheme.
    ///
    /// Where the plan decided nothing, which happens when `array`'s data takes a path through
    /// the cascade the recorded array did not, the full search runs as in [`Self::compress`].
    /// A replayed scheme is still only kept when its output is smaller than its input.
    ///
    /// # Errors
    ///
    /// Returns an error if canonicalizing `array` or any scheme's compression fails.
    pub fn compress_with_plan(
        &self,
        array: &ArrayRef,
        plan: &CompressionPlan,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let state = PlanState::replaying(plan.clone());
        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        let ctx = CompressorContext::new().with_plan(state);
        self.compress_canonical(compact, ctx, exec_ctx)
    }

    /// Compresses a child array of a cascading scheme.
    ///
    /// The compressor calls this for the children a scheme registers in its
    /// [`Encoded`](crate::scheme::Encoded). A scheme that implements only the deprecated
    /// [`Scheme::compress`] calls it for its own children.
    ///
    /// If the cascade budget is exhausted, the child is returned as-is, apart from the validity of
    /// a canonical leaf, which is still compressed. Otherwise, the child context is created by
    /// descending and recording the parent scheme + child index, and compression proceeds
    /// normally.
    ///
    /// # Errors
    ///
    /// Returns an error if compression fails.
    pub fn compress_child(
        &self,
        child: &ArrayRef,
        parent_ctx: &CompressorContext,
        parent_id: SchemeId,
        child_index: usize,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if parent_ctx.finished_cascading() {
            trace::cascade_exhausted(parent_id, child_index);
            if !child.is_canonical() {
                return Ok(child.clone());
            }
            let canonical = child.clone().execute::<Canonical>(exec_ctx)?;
            return Ok(self
                .compress_leaf_validity(canonical, None, parent_ctx, exec_ctx)?
                .into_array());
        }

        let canonical = child.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;

        let child_ctx = parent_ctx
            .clone()
            .descend_with_scheme(parent_id, child_index);
        self.compress_canonical(compact, child_ctx, exec_ctx)
    }

    /// Compresses a canonical array by dispatching to type-specific logic.
    ///
    /// # Errors
    ///
    /// Returns an error if compression of any sub-array fails.
    pub(super) fn compress_canonical(
        &self,
        array: Canonical,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        match array {
            Canonical::Null(null_array) => Ok(null_array.into_array()),
            leaf @ (Canonical::Bool(_)
            | Canonical::Primitive(_)
            | Canonical::Decimal(_)
            | Canonical::VarBinView(_)) => self.compress_leaf(leaf, compress_ctx, exec_ctx),
            // No scheme handles fixed-size binary yet, so only its validity is compressed.
            leaf @ Canonical::FixedSizeBinary(_) => Ok(self
                .compress_leaf_validity(leaf, None, &compress_ctx, exec_ctx)?
                .into_array()),
            Canonical::Struct(struct_array) => {
                let fields = struct_array
                    .iter_unmasked_fields()
                    .enumerate()
                    .map(|(i, field)| {
                        self.compress_with_ctx(field, compress_ctx.structural_child(i), exec_ctx)
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(StructArray::try_new(
                    struct_array.names().clone(),
                    fields,
                    struct_array.len(),
                    self.resolve_validity_with_len(
                        struct_array.validity()?,
                        struct_array.len(),
                        &compress_ctx,
                        exec_ctx,
                    )?,
                )?
                .into_array())
            }
            Canonical::Union(union_array) => {
                let type_ids = self.compress_with_ctx(
                    union_array.type_ids(),
                    compress_ctx.structural_child(0),
                    exec_ctx,
                )?;
                let children = union_array
                    .iter_children()
                    .enumerate()
                    .map(|(i, child)| {
                        self.compress_with_ctx(
                            child,
                            compress_ctx.structural_child(i + 1),
                            exec_ctx,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(
                    UnionArray::try_new(type_ids, union_array.variants().clone(), children)?
                        .into_array(),
                )
            }
            Canonical::List(list_view_array) => {
                if list_view_array.is_zero_copy_to_list() || list_view_array.elements().is_empty() {
                    let list_array = list_from_list_view(list_view_array, exec_ctx)?;
                    self.compress_list_array(list_array, compress_ctx, exec_ctx)
                } else {
                    self.compress_list_view_array(list_view_array, compress_ctx, exec_ctx)
                }
            }
            Canonical::Map(map_array) => self.compress_map_array(map_array, compress_ctx, exec_ctx),
            Canonical::FixedSizeList(fsl_array) => {
                // Canonicalize the elements first, so that schemes see the list's real size and
                // their output is accepted only if it beats it.
                let elements = fsl_array
                    .elements()
                    .clone()
                    .execute::<CanonicalValidity>(exec_ctx)?
                    .0
                    .compact(exec_ctx)?
                    .into_array();
                let fsl_array = FixedSizeListArray::try_new(
                    elements,
                    fsl_array.list_size(),
                    fsl_array.validity()?,
                    fsl_array.len(),
                )?;

                // Schemes over the whole list (such as sparse) compete on a sample against
                // `FixedSizeListDenseScheme` so only the winner runs on the full column.
                if let Selection::Compressed(compressed) = self.choose_and_compress(
                    Canonical::FixedSizeList(fsl_array.clone()),
                    Some(&FixedSizeListDenseScheme),
                    compress_ctx.clone(),
                    exec_ctx,
                )? {
                    return Ok(compressed);
                }

                self.compress_fsl_dense(&fsl_array, &compress_ctx, exec_ctx)
            }
            Canonical::Extension(ext_array) => {
                // Extension schemes (such as temporal) compete on a sample against
                // `ExtensionStorageScheme` so only the winner runs on the full column.
                if let Selection::Compressed(compressed) = self.choose_and_compress(
                    Canonical::Extension(ext_array.clone()),
                    Some(&ExtensionStorageScheme),
                    compress_ctx.clone(),
                    exec_ctx,
                )? {
                    return Ok(compressed);
                }

                // A canonical extension array's storage is only canonical at its top level,
                // so an unchanged input can still hold lazy, unserializable arrays.
                self.compress_extension_storage(&ext_array, &compress_ctx, exec_ctx)
            }
            Canonical::Variant(variant_array) => {
                // Storage under a lazy array, such as a slice, would be written with it.
                // Executing it yields the storage encoding, which executes to a Variant over
                // itself, and builds chunks of storage into one.
                let executed = variant_array
                    .core_storage()
                    .clone()
                    .execute::<VariantArray>(exec_ctx)?;
                let core_storage = if executed.shredded().is_none() {
                    executed.core_storage().clone()
                } else {
                    variant_array.core_storage().clone()
                };
                let core_storage = self
                    .variant_storage
                    .as_deref()
                    .unwrap_or(self)
                    .compress_physical_slots(&core_storage, exec_ctx)?;
                let shredded = variant_array
                    .shredded()
                    .map(|arr| {
                        // Avoid stack-overflow for variant shredded values
                        if arr.is::<Variant>() {
                            self.compress_physical_slots(arr, exec_ctx)
                        } else {
                            self.compress_with_ctx(arr, compress_ctx.structural_child(0), exec_ctx)
                        }
                    })
                    .transpose()?;

                Ok(VariantArray::try_new(core_storage, shredded)?.into_array())
            }
        }
    }

    /// Compresses a bool, primitive, decimal or string leaf with the best scheme.
    ///
    /// The winning scheme registers the leaf's validity itself. A leaf no scheme compresses keeps
    /// its values, and its validity bitmap is compressed on its own.
    fn compress_leaf(
        &self,
        leaf: Canonical,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        match self.choose_and_compress(leaf, None, compress_ctx.clone(), exec_ctx)? {
            Selection::Compressed(compressed) => Ok(compressed),
            Selection::Unchanged(array, null_count) => {
                let canonical = array.execute::<Canonical>(exec_ctx)?;
                Ok(self
                    .compress_leaf_validity(canonical, null_count, &compress_ctx, exec_ctx)?
                    .into_array())
            }
        }
    }

    /// The main scheme-selection entry point for a single leaf array.
    ///
    /// Filters allowed schemes by [`matches`] and exclusion rules, merges their [`stats_options`]
    /// into a single [`GenerateStatsOptions`], and picks the winner by estimated compression
    /// ratio.
    ///
    /// The winner's [`encode`] output has its registered children compressed by
    /// [`compress_encoded`](Self::compress_encoded).
    ///
    /// If a winner is found and its compressed output is actually smaller than the exact
    /// uncompressed size—or the winner is `default_scheme`, which is always accepted—that output
    /// is returned as [`Selection::Compressed`]. Otherwise, the original array is returned
    /// as [`Selection::Unchanged`], and the caller decides whether it is a valid result: it is for
    /// leaf arrays, but not for arrays like extensions whose children have yet to be compressed.
    ///
    /// Empty, all-null, and constant arrays are handled by the compressor itself before any
    /// scheme evaluation (constant detection is skipped while compressing samples).
    ///
    /// [`matches`]: Scheme::matches
    /// [`stats_options`]: Scheme::stats_options
    /// [`encode`]: Scheme::encode
    fn choose_and_compress(
        &self,
        canonical: Canonical,
        default_scheme: Option<&'static dyn Scheme>,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Selection> {
        let mut eligible_schemes: Vec<&'static dyn Scheme> = self
            .schemes
            .iter()
            .copied()
            .filter(|s| s.matches(&canonical) && !self.is_excluded(*s, &compress_ctx))
            .collect();
        if let Some(default) = default_scheme {
            eligible_schemes.push(default);
        }

        let array: ArrayRef = canonical.into();

        if array.is_empty() {
            return Ok(Selection::Unchanged(array, None));
        }

        if self.allow_constant && array.all_invalid(exec_ctx)? {
            return Ok(Selection::Compressed(
                ConstantArray::new(Scalar::null(array.dtype().clone()), array.len()).into_array(),
            ));
        }

        // Constant detection is built into the compressor: a constant leaf always short-circuits
        // scheme selection. Samples are exempt because a constant sample does not imply that the
        // full array is constant.
        //
        // Compare valid values directly so even nullable constants avoid distinct-value counting.
        if self.allow_constant
            && !compress_ctx.is_sample()
            && constant::is_constant_for_compression(&array, self.allow_masked, exec_ctx)?
        {
            let compressed = constant::compress_as_constant(
                array.clone(),
                |validity, exec_ctx| self.resolve_validity(validity, &compress_ctx, exec_ctx),
                exec_ctx,
            )?;
            // The constant encoding hands the array back when it is not smaller.
            return Ok(if ArrayRef::ptr_eq(&compressed, &array) {
                Selection::Unchanged(array, None)
            } else {
                Selection::Compressed(compressed)
            });
        }

        // A scheme competes against the bytes the rows reference, not dead bytes in the buffers.
        let before_nbytes = exact_uncompressed_size(&array, exec_ctx)?;

        let merged_opts = eligible_schemes
            .iter()
            .fold(GenerateStatsOptions::default(), |acc, s| {
                acc.merge(s.stats_options())
            });
        let compress_ctx = compress_ctx.with_merged_stats_options(merged_opts);

        let data = ArrayAndStats::new(array, merged_opts);

        if eligible_schemes.is_empty() {
            return Ok(Selection::unchanged(data));
        }

        let node = compress_ctx.node().cloned();
        let mut replay = None;
        let mut search_ctx = compress_ctx;
        if let Some(node) = &node {
            let history = node.history();
            let options = self.plan_reuse.unwrap_or_default();
            if let Some(id) = history.last_winner()
                && let Some(&scheme) = eligible_schemes.iter().find(|s| s.id() == id)
            {
                let attempt = node.for_attempt();
                let ctx = search_ctx.clone().with_node(Some(Arc::clone(&attempt)));
                // A scheme that matches the dtype can still decline this chunk.
                if self.replay_is_eligible(scheme, &data, &ctx, exec_ctx)?
                    && let Ok(array) = self.compress_with_scheme(scheme, &data, &ctx, exec_ctx)
                    && (array.nbytes() < before_nbytes
                        || default_scheme.is_some_and(|default| default.id() == id))
                {
                    drop(ctx);
                    let ratio = compression_ratio(before_nbytes, array.nbytes());
                    let due = options
                        .challenge_after()
                        .is_some_and(|n| history.replays() >= n);
                    if !due && history.keeps(ratio, &options) {
                        record(node, attempt, NodeDecision::Scheme(id), ratio, false, false);
                        return Ok(Selection::Compressed(array));
                    }
                    replay = Some(Replay {
                        scheme: id,
                        array,
                        ratio,
                        attempt,
                    });
                }
            }
            // Only commit children of the winning attempt. A full-input estimate can itself
            // produce that output, so its children need the same recorder as the final encode.
            search_ctx = search_ctx.with_node(Some(node.for_attempt()));
        }

        let from_plan = search_ctx
            .plan()
            .and_then(|plan| plan.replayed(search_ctx.cascade_history()));
        let planned = match from_plan {
            Some(Decision::Canonical) => return Ok(Selection::unchanged(data)),
            Some(Decision::Scheme(id)) => eligible_schemes
                .iter()
                .copied()
                .find(|scheme| scheme.id() == id)
                .and_then(|scheme| {
                    // A sequence, for example, can reject the rows of an individual block.
                    self.compress_with_scheme(scheme, &data, &search_ctx, exec_ctx)
                        .ok()
                        .map(|array| SelectedScheme {
                            scheme,
                            estimate: WinnerEstimate::AlwaysUse,
                            output: Some(array),
                        })
                }),
            None => None,
        };
        let selected = match planned {
            Some(selected) => Some(selected),
            None => self.choose_best_scheme_with_output(
                &eligible_schemes,
                &data,
                search_ctx.clone(),
                replay.as_ref().map(|r| {
                    let score = EstimateScore::FiniteCompression(r.ratio.min(f64::MAX));
                    (r.scheme, score)
                }),
                exec_ctx,
            )?,
        };

        let fresh = if let Some(mut selected) = selected {
            // The challenge can choose the scheme that has already encoded this chunk.
            if let Some(replay) = &replay
                && replay.scheme == selected.scheme.id()
            {
                selected.output = Some(replay.array.clone());
            }
            self.apply_selection(
                selected,
                &data,
                &search_ctx,
                before_nbytes,
                default_scheme,
                exec_ctx,
            )?
        } else {
            if let Some(plan) = search_ctx.plan() {
                plan.record(search_ctx.cascade_history(), Decision::Canonical);
            }
            None
        };

        if let Some(node) = node {
            if let Some(replay) = replay
                && fresh
                    .as_ref()
                    .is_none_or(|(_, array)| replay.array.nbytes() <= array.nbytes())
            {
                record(
                    &node,
                    replay.attempt,
                    NodeDecision::Scheme(replay.scheme),
                    replay.ratio,
                    true,
                    false,
                );
                return Ok(Selection::Compressed(replay.array));
            }
            if let Some(attempt) = search_ctx.node().cloned() {
                drop(search_ctx);
                if let Some((id, array)) = &fresh {
                    record(
                        &node,
                        attempt,
                        NodeDecision::Scheme(*id),
                        compression_ratio(before_nbytes, array.nbytes()),
                        true,
                        true,
                    );
                } else {
                    record(&node, attempt, NodeDecision::Unchanged, 1.0, false, false);
                }
            }
        }
        Ok(match fresh {
            Some((_, array)) => Selection::Compressed(array),
            None => Selection::unchanged(data),
        })
    }

    /// Whether `scheme` may be replayed on `data`: its estimate does not skip it. A scheme can
    /// match a dtype and still refuse data its estimate rules out (a float scheme that has no
    /// `f16` encoder, a dictionary over mostly distinct values), and its `compress` assumes the
    /// estimate was asked first. A sampled estimate needs no probe. A callback runs without
    /// a threshold.
    fn replay_is_eligible(
        &self,
        scheme: &'static dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let ctx = compress_ctx.clone();
        Ok(
            match scheme.expected_compression_ratio(data, ctx.clone(), exec_ctx) {
                CompressionEstimate::Verdict(EstimateVerdict::Skip) => false,
                CompressionEstimate::Verdict(_)
                | CompressionEstimate::Deferred(DeferredEstimate::Sample) => true,
                CompressionEstimate::Deferred(DeferredEstimate::Callback(callback)) => !matches!(
                    callback(self, data, None, ctx, exec_ctx)?,
                    EstimateVerdict::Skip
                ),
            },
        )
    }

    /// Encodes the winner and returns the scheme that actually produced the smaller output.
    fn apply_selection(
        &self,
        selected: SelectedScheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        before_nbytes: u64,
        default_scheme: Option<&'static dyn Scheme>,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(SchemeId, ArrayRef)>> {
        let winner = selected.scheme;
        let winner_estimate = selected.estimate;

        // Run the winning scheme's `encode` and compress the children it registers, unless an
        // estimate already produced its complete output. On failure, emit an ERROR event carrying
        // the scheme name and cascade history before propagating.
        let _winner_span = trace::winner_compress_span(winner.id(), before_nbytes).entered();
        let compressed = match selected.output {
            Some(compressed) => compressed,
            None => {
                let error_ctx = trace::enabled_error_context(compress_ctx);
                self.compress_with_scheme(winner, data, compress_ctx, exec_ctx)
                    .inspect_err(|err| {
                        // NB: this is the only way we can tell which scheme panicked / bailed on
                        // their data, especially for third-party schemes where the error site may
                        // not carry any compressor context.
                        trace::scheme_compress_failed(
                            winner.id(),
                            before_nbytes,
                            error_ctx.as_ref(),
                            err,
                        );
                    })?
            }
        };

        // A measured trial can beat the winner's estimate. Record the scheme that won on bytes.
        let (id, compressed) = match data.get::<TrialOutput>() {
            Some(trial) if trial.array.nbytes() < compressed.nbytes() => {
                (trial.scheme, trial.array.clone())
            }
            _ => (winner.id(), compressed),
        };

        let after_nbytes = compressed.nbytes();
        let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);

        let accepted = after_nbytes < before_nbytes
            || default_scheme.is_some_and(|default| winner.id() == default.id());

        trace::record_winner_compress_result(
            after_nbytes,
            winner_estimate.trace_ratio(),
            actual_ratio,
            accepted,
        );

        // A scheme that loses on the sample's actual size can still win on other blocks.
        if let Some(plan) = compress_ctx.plan() {
            plan.record(compress_ctx.cascade_history(), Decision::Scheme(id));
        }
        Ok(accepted.then_some((id, compressed)))
    }

    /// Compresses a `FixedSizeList` densely by compressing its elements from a fresh root context
    /// (preserving sampling mode) and resolving its validity.
    fn compress_fsl_dense(
        &self,
        fsl_array: &FixedSizeListArray,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compressed_elems = self.compress_with_ctx(
            fsl_array.elements(),
            compress_ctx.structural_child(0),
            exec_ctx,
        )?;
        Ok(FixedSizeListArray::try_new(
            compressed_elems,
            fsl_array.list_size(),
            self.resolve_validity_with_len(
                fsl_array.validity()?,
                fsl_array.len(),
                compress_ctx,
                exec_ctx,
            )?,
            fsl_array.len(),
        )?
        .into_array())
    }

    /// Compresses an `Extension` by compressing its storage array from a fresh root context
    /// (preserving sampling mode).
    fn compress_extension_storage(
        &self,
        ext_array: &ExtensionArray,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compressed_storage = self.compress_with_ctx(
            ext_array.storage_array(),
            compress_ctx.structural_child(0),
            exec_ctx,
        )?;
        Ok(ExtensionArray::new(ext_array.ext_dtype().clone(), compressed_storage).into_array())
    }

    /// Estimates `scheme`'s compression ratio by compressing the shared sample of `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if sampling or compressing the sample fails.
    pub fn estimate_with_sample(
        &self,
        scheme: &dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<EstimateScore> {
        super::estimate_compression_ratio_with_sampling(self, scheme, data, compress_ctx, exec_ctx)
    }

    /// Compresses `data` with `scheme`: runs its [`encode`](Scheme::encode) and compresses the
    /// children it registers, or calls its deprecated [`compress`](Scheme::compress) when `encode`
    /// falls back to it. An estimate that already stored the scheme's complete output as a
    /// [`TrialOutput`] is reused.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding or compressing a child fails.
    pub(crate) fn compress_with_scheme(
        &self,
        scheme: &dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if let Some(trial) = data.get::<TrialOutput>()
            && trial.scheme == scheme.id()
        {
            return Ok(trial.array.clone());
        }
        let encoded = scheme.encode(data, compress_ctx, exec_ctx)?;
        if encoded.is_uses_compress() {
            // The scheme compresses its children, and any validity it stores, itself.
            #[expect(deprecated, reason = "the fallback for schemes not yet on `encode`")]
            return scheme.compress(self, data, compress_ctx.clone(), exec_ctx);
        }
        self.compress_encoded(scheme.id(), encoded, compress_ctx, exec_ctx)
    }
}

/// Records the decision accepted at `node` from the attempt that produced it.
fn record(
    node: &NodeRecorder,
    attempt: Arc<NodeRecorder>,
    decision: NodeDecision,
    ratio: f64,
    reset_baseline: bool,
    replanned: bool,
) {
    if let Some(attempt) = Arc::into_inner(attempt) {
        node.set_explicit(attempt.into_attempt_recorded(
            decision,
            ratio,
            reset_baseline,
            replanned,
        ));
    }
}

/// The compression ratio of `after_nbytes` against `before_nbytes`.
#[expect(
    clippy::cast_precision_loss,
    reason = "a ratio does not need every bit of a byte count"
)]
fn compression_ratio(before_nbytes: u64, after_nbytes: u64) -> f64 {
    if after_nbytes == 0 {
        f64::INFINITY
    } else {
        before_nbytes as f64 / after_nbytes as f64
    }
}

/// The bytes `array`'s rows use once canonical, read from the exact statistic the writer caches
/// on each chunk and computed otherwise. A dtype that cannot be measured, such as variant, is
/// sized by the bytes it holds.
pub(crate) fn exact_uncompressed_size(
    array: &ArrayRef,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<u64> {
    if !UncompressedSizeInBytes::supports_dtype(array.dtype()) {
        return Ok(array.nbytes());
    }
    let size = uncompressed_size_in_bytes(array, exec_ctx)?;
    u64::try_from(size).map_err(|e| vortex_err!("uncompressed size does not fit in u64: {e}"))
}
