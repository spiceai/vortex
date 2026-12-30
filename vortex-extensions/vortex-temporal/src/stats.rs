// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Statistics for order-preserving temporal conversions.

use vortex_aggregates::all_non_null::AllNonNull;
use vortex_aggregates::all_null::AllNull;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_aggregates::null_count::NullCount;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::expr::BoundExpression;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_expr::bound;
use vortex_expr::stats::derive::StatDerivation;
use vortex_expr::stats::derive::stat_expr;
use vortex_functions::ext_storage::ExtStorage;
use vortex_session::VortexSession;

use crate::date_at_time::DateAtTime;
use crate::date_at_time::combine_counts;
use crate::datetime::AnyTemporal;
use crate::datetime::TemporalMetadata;
use crate::datetime::Time;
use crate::datetime::TimeUnit;

#[derive(Debug)]
pub(crate) enum TemporalStatDerivation {
    DateAtTime,
    ExtStorage,
}

impl StatDerivation for TemporalStatDerivation {
    fn scalar_fn_id(&self) -> ScalarFnId {
        match self {
            Self::DateAtTime => DateAtTime.id(),
            Self::ExtStorage => ExtStorage.id(),
        }
    }

    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        session: &VortexSession,
    ) -> Option<BoundExpression> {
        let input = expr.child(0);
        let source = input
            .dtype()
            .as_extension_opt()?
            .metadata_opt::<AnyTemporal>()?;
        let limits = match self {
            Self::DateAtTime => {
                if !matches!(source, TemporalMetadata::Date(TimeUnit::Days)) {
                    return None;
                }
                let unit = *expr.as_::<DateAtTime>();
                let time = expr.child(1).as_opt::<Literal>()?;
                let time_unit = *time.dtype().as_extension_opt()?.metadata_opt::<Time>()?;
                let count = i64::try_from(&time.as_extension().to_storage_scalar()).ok()?;
                let offset = combine_counts(0, TimeUnit::Days, count, time_unit, unit).ok()?;
                if matches!(unit, TimeUnit::Microseconds | TimeUnit::Nanoseconds) {
                    // Division toward zero rounds the negative lower bound up and the upper down.
                    let day = i128::from(unit.units_per_day());
                    let first = (i128::from(i64::MIN) - i128::from(offset)) / day;
                    let last = (i64::MAX - offset) / unit.units_per_day();
                    Some((i64::try_from(first).ok()?, last))
                } else {
                    None
                }
            }
            Self::ExtStorage => None,
        };

        if aggregate_fn.is::<NullCount>()
            || aggregate_fn.is::<AllNull>()
            || aggregate_fn.is::<AllNonNull>()
        {
            return stat_expr(input, aggregate_fn, session);
        }
        if !aggregate_fn.is::<Min>() && !aggregate_fn.is::<Max>() {
            return None;
        }
        let mut stat = stat_expr(input, aggregate_fn, session)?;
        if let Some((first, last)) = limits {
            stat = mask_outside(stat, first, last)?;
        }
        let mut children = expr.children().to_vec();
        children[0] = stat;
        expr.clone().with_children(children).ok()
    }
}

fn mask_outside(stat: BoundExpression, first: i64, last: i64) -> Option<BoundExpression> {
    let ext = stat.dtype().as_extension_opt()?;
    let limit = |count: i64| {
        let storage = Scalar::from(count).cast(ext.storage_dtype()).ok()?;
        Some(bound::lit(
            Scalar::try_extension_ref(ext.clone(), storage).ok()?,
        ))
    };
    let valid = bound::and(
        bound::gt_eq(stat.clone(), limit(first)?),
        bound::lt_eq(stat.clone(), limit(last)?),
    );
    Some(bound::mask(
        stat,
        bound::fill_null(valid, bound::lit(false)),
    ))
}
