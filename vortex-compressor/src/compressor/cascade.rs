// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Core cascading compression flow.

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::CanonicalValidity;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::Masked;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::UnionArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::list_from_list_view;
use vortex_array::arrays::masked::MaskedArraySlotsExt;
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
use super::select::Winner;
use super::select::WinnerEstimate;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::scheme::SchemeId;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;
use crate::trace;

/// The outcome of [`CascadingCompressor::choose_and_compress`].
enum Selection {
    /// A scheme, or the compressor's own empty, null or constant handling, produced a new array.
    Compressed(ArrayRef),
    /// Nothing beat the input, which is handed back as it was.
    Unchanged(ArrayRef),
}

impl Selection {
    /// Returns the array, compressed or not.
    fn into_array(self) -> ArrayRef {
        match self {
            Selection::Compressed(array) | Selection::Unchanged(array) => array,
        }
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
        let before_nbytes = exact_uncompressed_size(array, exec_ctx)?;
        let span = trace::compress_span(array.len(), array.dtype(), before_nbytes);
        let _enter = span.enter();

        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        let compressed = self.compress_canonical(compact, CompressorContext::new(), exec_ctx)?;

        trace::record_compress_outcome(&span, before_nbytes, compressed.nbytes());

        Ok(compressed)
    }

    /// Compresses `array` from `compress_ctx`, as [`Self::compress`] does from a fresh context.
    pub(super) fn compress_in(
        &self,
        array: &ArrayRef,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let canonical = array.clone().execute::<CanonicalValidity>(exec_ctx)?.0;
        let compact = canonical.compact(exec_ctx)?;
        self.compress_canonical(compact, compress_ctx, exec_ctx)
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
    /// The schemes are chosen on the same stratified sample [`Self::compress`] would estimate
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
        let sample = super::sample::sample(
            array,
            super::sample::SAMPLE_SIZE,
            super::sample::sample_count_approx_one_percent(array.len()),
        );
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

    /// Compresses a child array produced by a cascading scheme.
    ///
    /// If the cascade budget is exhausted, the canonical array is returned as-is. Otherwise, the
    /// child context is created by descending and recording the parent scheme + child index, and
    /// compression proceeds normally.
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
            return Ok(child.clone());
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
            Canonical::Bool(bool_array) => self
                .choose_and_compress(Canonical::Bool(bool_array), compress_ctx, exec_ctx)
                .map(Selection::into_array),
            Canonical::Primitive(primitive) => self
                .choose_and_compress(Canonical::Primitive(primitive), compress_ctx, exec_ctx)
                .map(Selection::into_array),
            Canonical::Decimal(decimal) => self
                .choose_and_compress(Canonical::Decimal(decimal), compress_ctx, exec_ctx)
                .map(Selection::into_array),
            Canonical::Struct(struct_array) => {
                let fields = struct_array
                    .iter_unmasked_fields()
                    .enumerate()
                    .map(|(i, field)| {
                        self.compress_in(field, compress_ctx.structural_child(i), exec_ctx)
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(StructArray::try_new(
                    struct_array.names().clone(),
                    fields,
                    struct_array.len(),
                    struct_array.validity()?,
                )?
                .into_array())
            }
            Canonical::Union(union_array) => {
                let type_ids = self.compress_in(
                    union_array.type_ids(),
                    compress_ctx.structural_child(0),
                    exec_ctx,
                )?;
                let children = union_array
                    .iter_children()
                    .enumerate()
                    .map(|(i, child)| {
                        self.compress_in(child, compress_ctx.structural_child(i + 1), exec_ctx)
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
                let compressed_elems = self.compress_in(
                    fsl_array.elements(),
                    compress_ctx.structural_child(0),
                    exec_ctx,
                )?;

                Ok(FixedSizeListArray::try_new(
                    compressed_elems,
                    fsl_array.list_size(),
                    fsl_array.validity()?,
                    fsl_array.len(),
                )?
                .into_array())
            }
            Canonical::VarBinView(varbinview) => self
                .choose_and_compress(Canonical::VarBinView(varbinview), compress_ctx, exec_ctx)
                .map(Selection::into_array),
            Canonical::Extension(ext_array) => {
                // Try scheme-based compression first.
                let storage_ctx = compress_ctx.structural_child(0);
                let selection = self.choose_and_compress(
                    Canonical::Extension(ext_array.clone()),
                    compress_ctx,
                    exec_ctx,
                )?;

                // A constant extension array (that might be masked) is already in its terminal
                // representation, and compressing the storage separately cannot do better.
                if let Selection::Compressed(compressed) = &selection
                    && (compressed.is::<Constant>()
                        || compressed
                            .as_opt::<Masked>()
                            .is_some_and(|masked| masked.child().is::<Constant>()))
                {
                    return Ok(selection.into_array());
                }

                // Also compress the underlying storage array. Some extension schemes can beat the
                // extension storage but still lose to ordinary storage compression.
                let compressed_storage =
                    self.compress_in(ext_array.storage_array(), storage_ctx, exec_ctx)?;
                let storage_compressed =
                    ExtensionArray::new(ext_array.ext_dtype().clone(), compressed_storage)
                        .into_array();

                match selection {
                    Selection::Compressed(scheme_compressed)
                        if scheme_compressed.nbytes() < storage_compressed.nbytes() =>
                    {
                        Ok(scheme_compressed)
                    }
                    // A canonical extension array's storage is only canonical at its top level,
                    // so an unchanged input can still hold lazy, unserializable arrays.
                    Selection::Compressed(_) | Selection::Unchanged(_) => Ok(storage_compressed),
                }
            }
            Canonical::Variant(variant_array) => {
                let core_storage =
                    self.compress_physical_slots(variant_array.core_storage(), exec_ctx)?;
                let shredded = variant_array
                    .shredded()
                    .map(|arr| {
                        // Avoid stack-overflow for variant shredded values
                        if arr.is::<Variant>() {
                            self.compress_physical_slots(arr, exec_ctx)
                        } else {
                            self.compress_in(arr, compress_ctx.structural_child(0), exec_ctx)
                        }
                    })
                    .transpose()?;

                Ok(VariantArray::try_new(core_storage, shredded)?.into_array())
            }
        }
    }

    /// The main scheme-selection entry point for a single leaf array.
    ///
    /// Filters allowed schemes by [`matches`] and exclusion rules, merges their [`stats_options`]
    /// into a single [`GenerateStatsOptions`], and picks the winner by estimated compression
    /// ratio.
    ///
    /// If a winner is found and its compressed output is actually smaller than the exact
    /// uncompressed size, that output is returned as [`Selection::Compressed`]. Otherwise, the
    /// original array is returned as [`Selection::Unchanged`], and the caller decides whether it
    /// is a valid result: it is for leaf arrays, but not for arrays like extensions whose children
    /// have yet to be compressed.
    ///
    /// Empty, all-null, and constant arrays are handled by the compressor itself before any
    /// scheme evaluation (constant detection is skipped while compressing samples).
    ///
    /// [`matches`]: Scheme::matches
    /// [`stats_options`]: Scheme::stats_options
    fn choose_and_compress(
        &self,
        canonical: Canonical,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Selection> {
        let eligible_schemes: Vec<&'static dyn Scheme> = self
            .schemes
            .iter()
            .copied()
            .filter(|s| s.matches(&canonical) && !self.is_excluded(*s, &compress_ctx))
            .collect();

        let array: ArrayRef = canonical.into();

        if array.is_empty() {
            return Ok(Selection::Unchanged(array));
        }

        if array.all_invalid(exec_ctx)? {
            return Ok(Selection::Compressed(
                ConstantArray::new(Scalar::null(array.dtype().clone()), array.len()).into_array(),
            ));
        }

        // Constant detection is built into the compressor: a constant leaf always short-circuits
        // scheme selection. Samples are exempt because a constant sample does not imply that the
        // full array is constant.
        //
        // Compare valid values directly so even nullable constants avoid distinct-value counting.
        if !compress_ctx.is_sample() && constant::is_constant_for_compression(&array, exec_ctx)? {
            return constant::compress_as_constant(array, exec_ctx).map(Selection::Compressed);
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
            return Ok(Selection::Unchanged(data.into_array()));
        }

        if let Some(node) = compress_ctx.node().cloned() {
            return self.select_with_reuse(
                &node,
                &eligible_schemes,
                data,
                before_nbytes,
                compress_ctx,
                exec_ctx,
            );
        }

        let replayed = compress_ctx
            .plan()
            .and_then(|plan| plan.replayed(compress_ctx.cascade_history()));
        let chosen = match replayed {
            Some(Decision::Canonical) => return Ok(Selection::Unchanged(data.into_array())),
            Some(Decision::Scheme(id)) => eligible_schemes
                .iter()
                .copied()
                .find(|scheme| scheme.id() == id)
                .map(|scheme| Winner::new(scheme, WinnerEstimate::AlwaysUse)),
            None => None,
        };
        let from_plan = chosen.is_some();
        let chosen = match chosen {
            Some(chosen) => Some(chosen),
            None => {
                self.choose_best_scheme(&eligible_schemes, &data, compress_ctx.clone(), exec_ctx)?
            }
        };
        if let Some(plan) = compress_ctx.plan() {
            plan.record(
                compress_ctx.cascade_history(),
                chosen.as_ref().map_or(Decision::Canonical, |winner| {
                    Decision::Scheme(winner.scheme.id())
                }),
            );
        }
        let Some(Winner {
            scheme: winner,
            estimate: winner_estimate,
            compressed: sampled,
        }) = chosen
        else {
            return Ok(Selection::Unchanged(data.into_array()));
        };

        // Run the winning scheme's `compress`, unless estimating it already compressed all of the
        // input. On failure, emit an ERROR event carrying the scheme name and cascade history
        // before propagating.
        let error_ctx = trace::enabled_error_context(&compress_ctx);
        let _winner_span = trace::winner_compress_span(winner.id(), before_nbytes).entered();
        let result = match sampled {
            Some(compressed) => Ok(compressed),
            None => winner.compress(self, &data, compress_ctx.clone(), exec_ctx),
        };
        let (winner_estimate, compressed) = match result {
            Ok(compressed) => (winner_estimate, compressed),
            // A replayed scheme was chosen on other data, and some schemes accept a dtype yet
            // reject data they cannot encode (a sequence needs evenly spaced values). Choose
            // as if there were no plan; an error from that choice is a real failure.
            Err(_) if from_plan => {
                let Some(Winner {
                    scheme: winner,
                    estimate: winner_estimate,
                    ..
                }) = self.choose_best_scheme(
                    &eligible_schemes,
                    &data,
                    compress_ctx.clone(),
                    exec_ctx,
                )?
                else {
                    return Ok(Selection::Unchanged(data.into_array()));
                };
                let compressed = winner
                    .compress(self, &data, compress_ctx, exec_ctx)
                    .inspect_err(|err| {
                        trace::scheme_compress_failed(
                            winner.id(),
                            before_nbytes,
                            error_ctx.as_ref(),
                            err,
                        );
                    })?;
                (winner_estimate, compressed)
            }
            Err(err) => {
                // NB: this is the only way we can tell which scheme panicked / bailed on their
                // data, especially for third-party schemes where the error site may not carry
                // any compressor context.
                trace::scheme_compress_failed(winner.id(), before_nbytes, error_ctx.as_ref(), &err);
                return Err(err);
            }
        };

        let after_nbytes = compressed.nbytes();
        let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);

        let accepted = after_nbytes < before_nbytes;

        trace::record_winner_compress_result(
            after_nbytes,
            winner_estimate.trace_ratio(),
            actual_ratio,
            accepted,
        );

        if accepted {
            Ok(Selection::Compressed(compressed))
        } else {
            Ok(Selection::Unchanged(data.into_array()))
        }
    }
}

impl CascadingCompressor {
    /// Whether `scheme` may be replayed on `data`: its estimate does not skip it. A scheme can
    /// match a dtype and still refuse data its estimate rules out (a float scheme that has no
    /// `f16` encoder, a dictionary over mostly distinct values), and its `compress` assumes the
    /// estimate was asked first. A sampled estimate counts as eligible without sampling, as in
    /// upstream's replay; a callback estimate runs, with no threshold.
    fn replay_is_eligible(
        &self,
        scheme: &'static dyn Scheme,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<bool> {
        let ctx = compress_ctx.clone().with_node(None);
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

    /// Chooses and applies a scheme at a node of a stateful compressor's decision tree.
    ///
    /// The scheme that last won at the node is replayed first. The replay is kept while its
    /// ratio stays within the configured deviation of the node's baseline and the node has not
    /// replayed `challenge_after` times in a row; otherwise a fresh search runs and the smaller
    /// output wins. A replay that fails or does not beat the input falls back to the search.
    fn select_with_reuse(
        &self,
        node: &Arc<NodeRecorder>,
        eligible_schemes: &[&'static dyn Scheme],
        data: ArrayAndStats,
        before_nbytes: u64,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Selection> {
        let options = self.plan_reuse.unwrap_or_default();
        let history = node.history();

        if let Some(winner_id) = history.last_winner()
            && let Some(&winner) = eligible_schemes.iter().find(|s| s.id() == winner_id)
            && self.replay_is_eligible(winner, &data, &compress_ctx, exec_ctx)?
        {
            let attempt = node.for_attempt();
            let replay = winner.compress(
                self,
                &data,
                compress_ctx.clone().with_node(Some(Arc::clone(&attempt))),
                exec_ctx,
            );
            // A replayed scheme was chosen on other data, and some schemes accept a dtype yet
            // reject data they cannot encode, so a failed replay searches afresh.
            if let Ok(replayed) = replay
                && replayed.nbytes() < before_nbytes
            {
                let ratio = compression_ratio(before_nbytes, replayed.nbytes());
                let challenged = options
                    .challenge_after()
                    .is_some_and(|limit| history.replays() >= limit);
                if !challenged && history.ratio_within(ratio, options.max_ratio_deviation()) {
                    record(
                        node,
                        attempt,
                        NodeDecision::Scheme(winner_id),
                        ratio,
                        false,
                        false,
                    );
                    return Ok(Selection::Compressed(replayed));
                }

                return match self.fresh_selection(
                    eligible_schemes,
                    &data,
                    before_nbytes,
                    &compress_ctx,
                    node,
                    Some(winner_id),
                    exec_ctx,
                )? {
                    Some((fresh, fresh_attempt, fresh_id))
                        if fresh.nbytes() < replayed.nbytes() =>
                    {
                        let fresh_ratio = compression_ratio(before_nbytes, fresh.nbytes());
                        record(
                            node,
                            fresh_attempt,
                            NodeDecision::Scheme(fresh_id),
                            fresh_ratio,
                            true,
                            true,
                        );
                        Ok(Selection::Compressed(fresh))
                    }
                    _ => {
                        record(
                            node,
                            attempt,
                            NodeDecision::Scheme(winner_id),
                            ratio,
                            true,
                            false,
                        );
                        Ok(Selection::Compressed(replayed))
                    }
                };
            }
        }

        match self.fresh_selection(
            eligible_schemes,
            &data,
            before_nbytes,
            &compress_ctx,
            node,
            None,
            exec_ctx,
        )? {
            Some((fresh, fresh_attempt, fresh_id)) => {
                let ratio = compression_ratio(before_nbytes, fresh.nbytes());
                record(
                    node,
                    fresh_attempt,
                    NodeDecision::Scheme(fresh_id),
                    ratio,
                    true,
                    true,
                );
                Ok(Selection::Compressed(fresh))
            }
            None => {
                record(
                    node,
                    node.for_attempt(),
                    NodeDecision::Unchanged,
                    1.0,
                    false,
                    false,
                );
                Ok(Selection::Unchanged(data.into_array()))
            }
        }
    }

    /// Searches every eligible scheme as a stateless compression would, then compresses with
    /// the winner, recording its children into a fresh attempt at `node`. Returns `None` when no
    /// scheme beats the input, or when the winner is `replayed`, the scheme the caller has just
    /// compressed `data` with.
    #[expect(clippy::too_many_arguments)]
    fn fresh_selection(
        &self,
        eligible_schemes: &[&'static dyn Scheme],
        data: &ArrayAndStats,
        before_nbytes: u64,
        compress_ctx: &CompressorContext,
        node: &Arc<NodeRecorder>,
        replayed: Option<SchemeId>,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<(ArrayRef, Arc<NodeRecorder>, SchemeId)>> {
        // Estimating candidates records nothing: only the winner's encoding is the node's.
        // A node is never inside a sample, so its winner is still to be compressed.
        let Some(Winner {
            scheme: winner,
            estimate: winner_estimate,
            ..
        }) = self.choose_best_scheme(
            eligible_schemes,
            data,
            compress_ctx.clone().with_node(None),
            exec_ctx,
        )?
        else {
            return Ok(None);
        };

        // The replay already compressed this data with this scheme and history.
        if replayed == Some(winner.id()) {
            return Ok(None);
        }

        let attempt = node.for_attempt();
        let error_ctx = trace::enabled_error_context(compress_ctx);
        let _winner_span = trace::winner_compress_span(winner.id(), before_nbytes).entered();
        let compressed = winner
            .compress(
                self,
                data,
                compress_ctx.clone().with_node(Some(Arc::clone(&attempt))),
                exec_ctx,
            )
            .inspect_err(|err| {
                trace::scheme_compress_failed(winner.id(), before_nbytes, error_ctx.as_ref(), err);
            })?;

        let after_nbytes = compressed.nbytes();
        let actual_ratio = (after_nbytes != 0).then(|| before_nbytes as f64 / after_nbytes as f64);
        let accepted = after_nbytes < before_nbytes;
        trace::record_winner_compress_result(
            after_nbytes,
            winner_estimate.trace_ratio(),
            actual_ratio,
            accepted,
        );

        Ok(accepted.then_some((compressed, attempt, winner.id())))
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
pub(super) fn exact_uncompressed_size(
    array: &ArrayRef,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<u64> {
    if !UncompressedSizeInBytes::supports_dtype(array.dtype()) {
        return Ok(array.nbytes());
    }
    let size = uncompressed_size_in_bytes(array, exec_ctx)?;
    u64::try_from(size).map_err(|e| vortex_err!("uncompressed size does not fit in u64: {e}"))
}
