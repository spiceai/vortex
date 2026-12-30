// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module has a function that uses a date and a time of day to give a timestamp without a
//! time zone.

use prost::Message;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::PType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::datetime::Date;
use crate::datetime::Time;
use crate::datetime::TimeUnit;
use crate::datetime::Timestamp;
use crate::datetime::check_time_of_day;
use crate::datetime::map_counts;

/// This function uses a [`Date`] and a [`Time`] to give a [`Timestamp`] without a time zone.
///
/// Refer to [`date_at_time`](crate::expr::date_at_time) for the input limits.
#[derive(Clone)]
pub struct DateAtTime;

impl ScalarFnVTable for DateAtTime {
    type Options = TimeUnit;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.date_at_time");
        *ID
    }

    fn serialize(&self, options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(u32::from(u8::from(*options)).encode_to_vec()))
    }

    fn deserialize(
        &self,
        metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        TimeUnit::try_from(u8::try_from(u32::decode(metadata)?)?)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("date"),
            1 => ChildName::from("time"),
            _ => unreachable!("The date_at_time() child index {child_idx} must be 0 or 1."),
        }
    }

    fn return_dtype(&self, options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let [date, time] = arg_dtypes else {
            vortex_bail!("The date_at_time() function must have a date and a time.");
        };
        input_units(date, time)?;
        let nullability = date.nullability() | time.nullability();
        let ext = Timestamp::try_new_with_tz(*options, None, nullability)?.erased();
        Ok(DType::Extension(ext))
    }

    fn supports(&self, _supports: SupportsFn<'_>, options: &Self::Options, args: &[DType]) -> bool {
        self.return_dtype(options, args).is_ok()
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let date = args.get(0)?;
        let time = args.get(1)?;
        let (date_unit, time_unit) = input_units(date.dtype(), time.dtype())?;
        let unit = *options;
        let nullability = date.dtype().nullability() | time.dtype().nullability();
        let ext = Timestamp::try_new_with_tz(unit, None, nullability)?.erased();
        let dtype = DType::Extension(ext.clone());
        let combine = |date, time| combine_counts(date, date_unit, time, time_unit, unit);

        if date.is_empty() {
            return Ok(Canonical::empty(&dtype).into_array());
        }
        if let Some(value) = date.as_constant() {
            if value.is_null() {
                return Ok(ConstantArray::new(Scalar::null(dtype), date.len()).into_array());
            }
            let count = i64::try_from(&value.as_extension().to_storage_scalar())?;
            return map_counts(time, &dtype, ctx, |time| combine(count, time));
        }
        if let Some(value) = time.as_constant() {
            if value.is_null() {
                return Ok(ConstantArray::new(Scalar::null(dtype), time.len()).into_array());
            }
            let count = i64::try_from(&value.as_extension().to_storage_scalar())?;
            return map_counts(date, &dtype, ctx, |date| combine(date, count));
        }

        let date = date.execute::<ExtensionArray>(ctx)?;
        let time = time.execute::<ExtensionArray>(ctx)?;
        let date = date
            .storage_array()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        let time = time
            .storage_array()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        let validity = date.validity()?.and(time.validity()?)?;
        let mask = validity.execute_mask(date.len(), ctx)?;
        let values = match (date.ptype(), time.ptype()) {
            (PType::I32, PType::I32) => zip_counts(
                date.as_slice::<i32>(),
                time.as_slice::<i32>(),
                &mask,
                combine,
            )?,
            (PType::I32, PType::I64) => zip_counts(
                date.as_slice::<i32>(),
                time.as_slice::<i64>(),
                &mask,
                combine,
            )?,
            (PType::I64, PType::I32) => zip_counts(
                date.as_slice::<i64>(),
                time.as_slice::<i32>(),
                &mask,
                combine,
            )?,
            (PType::I64, PType::I64) => zip_counts(
                date.as_slice::<i64>(),
                time.as_slice::<i64>(),
                &mask,
                combine,
            )?,
            _ => vortex_bail!("Each input must use i32 or i64 storage."),
        };
        let storage = PrimitiveArray::new(values, validity).into_array();
        Ok(ExtensionArray::try_new(ext, storage)?.into_array())
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        true
    }
}

fn input_units(date: &DType, time: &DType) -> VortexResult<(TimeUnit, TimeUnit)> {
    let date = date
        .as_extension_opt()
        .and_then(|ext| ext.metadata_opt::<Date>())
        .copied()
        .ok_or_else(|| vortex_err!("The date input must have a date type. Its type is {date}."))?;
    let time = time
        .as_extension_opt()
        .and_then(|ext| ext.metadata_opt::<Time>())
        .copied()
        .ok_or_else(|| vortex_err!("The time input must have a time type. Its type is {time}."))?;
    Ok((date, time))
}

pub(super) fn combine_counts(
    date: i64,
    date_unit: TimeUnit,
    time: i64,
    time_unit: TimeUnit,
    unit: TimeUnit,
) -> VortexResult<i64> {
    let days = match date_unit {
        TimeUnit::Days => date,
        TimeUnit::Milliseconds => {
            let units_per_day = date_unit.units_per_day();
            vortex_ensure_eq!(
                date % units_per_day,
                0,
                "A date in milliseconds must be a multiple of {units_per_day}. The value is {date}."
            );
            date / units_per_day
        }
        _ => vortex_bail!("The date unit must be days or milliseconds. The unit is {date_unit}."),
    };
    check_time_of_day(time, time_unit)?;
    let time_ns = time * time_unit.nanos_per_unit();
    let unit_ns = unit.nanos_per_unit();
    vortex_ensure_eq!(
        time_ns % unit_ns,
        0,
        "The time of day {time} {time_unit} has no value in {unit} without rounding."
    );

    // The timestamp can be in the i64 range when the count at midnight is less than i64::MIN.
    let timestamp =
        i128::from(days) * i128::from(unit.units_per_day()) + i128::from(time_ns / unit_ns);
    i64::try_from(timestamp)
        .map_err(|_| vortex_err!("The timestamp in {unit} is out of the i64 range."))
}

fn zip_counts<D: Copy + Into<i64>, T: Copy + Into<i64>>(
    dates: &[D],
    times: &[T],
    mask: &Mask,
    combine: impl Fn(i64, i64) -> VortexResult<i64>,
) -> VortexResult<Buffer<i64>> {
    let mut output = BufferMut::with_capacity(dates.len());
    for ((&date, &time), valid) in dates.iter().zip(times).zip(mask.iter()) {
        let value = if valid {
            combine(date.into(), time.into())?
        } else {
            0
        };
        output.push(value);
    }
    Ok(output.freeze())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability::NonNullable;
    use vortex_array::scalar::Scalar;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::lit;
    use vortex_expr::root;

    use super::combine_counts;
    use crate::arrays::TemporalArray;
    use crate::datetime::Time;
    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::expr::date_at_time;
    use crate::tests::common::SESSION;

    fn midnight() -> Scalar {
        Scalar::extension::<Time>(TimeUnit::Seconds, Scalar::from(0i32))
    }

    #[test]
    fn date_days_at_midnight_preserves_nulls_and_scales_before_the_epoch() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let dates = TemporalArray::new_date(buffer![0i32, 1, -1].into_array(), TimeUnit::Days);
        let nanos = date_at_time(root(), lit(midnight()), TimeUnit::Nanoseconds);
        let expected = TemporalArray::new_timestamp(
            buffer![0i64, 86_400_000_000_000, -86_400_000_000_000].into_array(),
            TimeUnit::Nanoseconds,
            None,
        );
        assert_arrays_eq!(
            dates.into_array().apply(&nanos)?,
            expected.into_array(),
            &mut ctx
        );

        let dates = TemporalArray::new_date(
            PrimitiveArray::from_option_iter([Some(0i32), None, Some(2)]).into_array(),
            TimeUnit::Days,
        );
        let seconds = date_at_time(root(), lit(midnight()), TimeUnit::Seconds);
        let expected = TemporalArray::new_timestamp(
            PrimitiveArray::from_option_iter([Some(0i64), None, Some(172_800)]).into_array(),
            TimeUnit::Seconds,
            None,
        );
        assert_arrays_eq!(
            dates.into_array().apply(&seconds)?,
            expected.into_array(),
            &mut ctx
        );
        Ok(())
    }

    // File statistics and rows must agree even at the limits of the target unit.
    #[test]
    fn date_statistics_and_rows_at_midnight_agree() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        for day in [
            0i32,
            19_783,
            -1,
            i32::MAX,
            2_932_895,
            2_932_896,
            2_932_897,
            -719_162,
        ] {
            let millis = i64::from(day) * 86_400_000;
            for dates in [
                TemporalArray::new_date(buffer![day].into_array(), TimeUnit::Days),
                TemporalArray::new_date(buffer![millis].into_array(), TimeUnit::Milliseconds),
            ] {
                let rows = dates.into_array();
                let date = rows.execute_scalar(0, &mut ctx)?;
                for unit in [
                    TimeUnit::Seconds,
                    TimeUnit::Milliseconds,
                    TimeUnit::Microseconds,
                    TimeUnit::Nanoseconds,
                ] {
                    let dtype = DType::Extension(Timestamp::new(unit, NonNullable).erased());
                    assert!(date.cast(&dtype).is_err());
                    let expr = date_at_time(root(), lit(midnight()), unit);
                    let statistic = ConstantArray::new(date.clone(), 1).into_array();
                    for input in [rows.clone(), statistic] {
                        let result = input.apply(&expr)?.execute::<ExtensionArray>(&mut ctx);
                        if let Some(count) = i64::from(day).checked_mul(unit.units_per_day()) {
                            let scalar = result?.execute_scalar(0, &mut ctx)?;
                            assert_eq!(scalar.dtype(), &dtype);
                            assert_eq!(
                                scalar.as_extension().to_storage_scalar(),
                                Scalar::from(count)
                            );
                        } else {
                            assert!(result.is_err(), "{day} days should overflow {unit}");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn misaligned_date64_fails_for_statistics_and_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let expr = date_at_time(root(), lit(midnight()), TimeUnit::Seconds);
        for millis in [1i64, 2_000, 253_402_300_799_000] {
            let rows =
                TemporalArray::new_date(buffer![millis].into_array(), TimeUnit::Milliseconds)
                    .into_array();
            let date = rows.execute_scalar(0, &mut ctx)?;
            for input in [rows, ConstantArray::new(date, 1).into_array()] {
                let result = input.apply(&expr)?.execute::<ExtensionArray>(&mut ctx);
                assert!(result.is_err_and(|e| e.to_string().contains("multiple of")));
            }
        }
        Ok(())
    }

    #[test]
    fn timestamp_can_fit_even_when_midnight_overflows() -> VortexResult<()> {
        let result = combine_counts(
            -106_752,
            TimeUnit::Days,
            763_145_224_192,
            TimeUnit::Nanoseconds,
            TimeUnit::Nanoseconds,
        )?;
        assert_eq!(result, i64::MIN);
        Ok(())
    }

    #[rstest]
    #[case::misaligned_date(1, TimeUnit::Milliseconds, 0, TimeUnit::Seconds, "multiple of")]
    #[case::past_end_of_day(0, TimeUnit::Days, 86_400, TimeUnit::Seconds, "time of day")]
    #[case::inexact_time(0, TimeUnit::Days, 1, TimeUnit::Nanoseconds, "without rounding")]
    fn rejects_invalid_or_inexact_input(
        #[case] date: i64,
        #[case] date_unit: TimeUnit,
        #[case] time: i64,
        #[case] time_unit: TimeUnit,
        #[case] expected: &str,
    ) {
        let result = combine_counts(date, date_unit, time, time_unit, TimeUnit::Seconds);
        assert!(result.is_err_and(|err| err.to_string().contains(expected)));
    }
}
