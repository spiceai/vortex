// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reassembling decimal arrays and values from their parts.
//!
//! Assembly preserves the [part layout](crate) and can defer widening a lone MSP.

use std::ops::BitOr;
use std::ops::Shl;

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Bool;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::WidenArray;
use vortex_array::arrays::decimal::copy_to_canonical_width;
use vortex_array::arrays::decimal::valid_range;
use vortex_array::buffer::BufferHandle;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::DecimalType;
use vortex_array::dtype::NativeDecimalType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::i256;
use vortex_array::match_each_signed_integer_ptype;
use vortex_array::stats::Stat;
use vortex_array::stats::StatsProviderExt;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::trusted_len::TrustedLen;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_mask::Mask;

use super::DecimalBytePartsData;
use super::LOWER_PART_BITS;
use super::MAX_LOWER_PARTS;

/// Reassemble validated parts, reading the narrow child of an integer [`Widen`] directly.
///
/// A lone MSP that fits a decimal at its stored width shares its buffer. A decimal [`Widen`]
/// then lets consumers such as Arrow copy straight to their target width. Otherwise assembly
/// writes the canonical width directly, including when there are lower parts.
///
/// # Errors
///
/// Returns an error if validation or part execution fails.
///
/// [`Widen`]: vortex_array::arrays::Widen
pub fn assemble_decimal(
    msp: &ArrayRef,
    lower_parts: &[ArrayRef],
    decimal_dtype: DecimalDType,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let dtype = DType::Decimal(decimal_dtype, msp.dtype().nullability());
    DecimalBytePartsData::validate(msp, lower_parts.iter(), decimal_dtype, &dtype, msp.len())?;

    // TODO(connor): Broadcast constant parts directly instead of materializing their buffers.
    let primitive = WidenArray::to_stored_integer(msp).execute::<PrimitiveArray>(exec_ctx)?;
    let validity = primitive.validity()?;
    let canonical_type = decimal_dtype.canonical_values_type();

    let values = if !lower_parts.is_empty() {
        let lower_parts = lower_parts
            .iter()
            .map(|part| part.clone().execute::<PrimitiveArray>(exec_ctx))
            .collect::<VortexResult<Vec<_>>>()?;
        assemble_canonical_width(&primitive, &lower_parts, decimal_dtype)
    } else if DecimalType::try_from(primitive.ptype())? == canonical_type {
        primitive.buffer_handle().clone()
    } else {
        // Use the largest precision at the stored width. Choosing a different child width
        // would copy twice for consumers that execute the Widen to canonical values.
        let precision =
            match_each_signed_integer_ptype!(primitive.ptype(), |T| { T::MAX_PRECISION });
        let scale = decimal_dtype.scale();
        if scale <= precision as i8
            && primitive.buffer_handle().is_on_host()
            && validity.as_array().is_none_or(ArrayRef::is_host)
            && fits_stored_precision(msp, &primitive, precision, &validity, exec_ctx)?
        {
            let child_dtype = DecimalDType::new(precision, scale);
            let child = DecimalArray::try_new_handle_from_trusted_values(
                primitive.buffer_handle().clone(),
                child_dtype.canonical_values_type(),
                child_dtype,
                validity,
            )?;
            return Ok(WidenArray::try_new(child.into_array(), dtype)?.into_array());
        }

        // Widening sign-extends every slot without reading the mask.
        let mask = Mask::new_true(primitive.len());
        match_each_signed_integer_ptype!(primitive.ptype(), |T| {
            copy_to_canonical_width(primitive.as_slice::<T>(), &mask, decimal_dtype)?
        })
    };

    Ok(DecimalArray::try_new_handle_from_trusted_values(
        values,
        canonical_type,
        decimal_dtype,
        validity,
    )?
    .into_array())
}

/// Check the largest decimal precision supported by the stored integer without rescaling.
fn fits_stored_precision(
    msp: &ArrayRef,
    primitive: &PrimitiveArray,
    precision: u8,
    validity: &Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    if validity.definitely_all_null() || primitive.is_empty() {
        return Ok(true);
    }
    let limit = i64::MAX_BY_PRECISION[usize::from(precision)];
    for array in [msp, primitive.as_ref()] {
        let stats = array.statistics();
        if let Some((min, max)) = stats
            .get_as::<i64>(Stat::Min)
            .zip(stats.get_as::<i64>(Stat::Max))
            .into_inner()
        {
            return Ok(min <= max && min >= -limit && max <= limit);
        }
    }

    match_each_signed_integer_ptype!(primitive.ptype(), |T| {
        fits_precision(primitive.as_slice::<T>(), limit, validity, ctx)
    })
}

fn fits_precision<T: NativeDecimalType + Into<i64>>(
    values: &[T],
    limit: i64,
    validity: &Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<bool> {
    // Scan blocks so a value outside the precision can stop the scan early. Only consult
    // validity if such a value could be a null payload.
    let fits = |(min, max): (T, T)| min.into() >= -limit && max.into() <= limit;
    if values
        .chunks(1024)
        .all(|block| valid_range(block, &Mask::new_true(block.len())).is_none_or(fits))
    {
        return Ok(true);
    }
    // Preserve lazy validity. Executing it just for this check could fail or decode it twice.
    if !validity.as_array().is_some_and(|array| array.is::<Bool>()) {
        return Ok(false);
    }
    let mask = validity.execute_mask(values.len(), ctx)?;
    Ok(valid_range(values, &mask).is_none_or(fits))
}

/// Assemble the MSP and one to three `u64` lower parts at the canonical width of `decimal_dtype`.
///
/// [`DecimalBytePartsData::validate`] bounds the lower-part count by the precision, so the
/// canonical width is at least `i128` for one lower part and `i256` for two or three. One lower
/// part assembles into `i128` or `i256`, whichever is canonical.
fn assemble_canonical_width(
    msp: &PrimitiveArray,
    lower_parts: &[PrimitiveArray],
    decimal_dtype: DecimalDType,
) -> BufferHandle {
    match_each_signed_integer_ptype!(msp.ptype(), |Msp| {
        assemble_canonical_buffer(msp.as_slice::<Msp>(), lower_parts, decimal_dtype)
    })
}

/// Assemble signed MSP values and lower parts directly into the canonical decimal buffer.
fn assemble_canonical_buffer<Msp>(
    msp: &[Msp],
    lower_parts: &[PrimitiveArray],
    decimal_dtype: DecimalDType,
) -> BufferHandle
where
    Msp: NativePType + Into<i64>,
{
    let canonical_type = decimal_dtype.canonical_values_type();
    let values = match lower_parts {
        [first] => {
            let words = first.as_slice::<u64>().iter().map(|&word| [word]);
            if canonical_type == DecimalType::I256 {
                assemble_wide_decimal::<i256, Msp, 1>(msp, words).into_byte_buffer()
            } else {
                assemble_wide_decimal::<i128, Msp, 1>(msp, words).into_byte_buffer()
            }
        }
        [first, second] => assemble_wide_decimal::<i256, Msp, 2>(
            msp,
            first
                .as_slice::<u64>()
                .iter()
                .zip(second.as_slice::<u64>())
                .map(|(&a, &b)| [a, b]),
        )
        .into_byte_buffer(),
        [first, second, third] => assemble_wide_decimal::<i256, Msp, 3>(
            msp,
            first
                .as_slice::<u64>()
                .iter()
                .zip(second.as_slice::<u64>())
                .zip(third.as_slice::<u64>())
                .map(|((&a, &b), &c)| [a, b, c]),
        )
        .into_byte_buffer(),
        _ => vortex_panic!(
            "DecimalBytePartsData::validate bounds the lower parts to at most \
                 {MAX_LOWER_PARTS}, and assemble_decimal passes at least one, got {}",
            lower_parts.len()
        ),
    };

    BufferHandle::new_host(values)
}

/// Assemble a signed MSP slice and one array of `K` lower words per row.
///
/// The caller zips the `u64` lower-part slices into rows. The iterator must have the same
/// length as the MSP slice. MSP values are widened to `i64` as they are read.
pub fn assemble_wide_decimal<T, Msp, const K: usize>(
    msp: &[Msp],
    lower: impl TrustedLen<Item = [u64; K]>,
) -> Buffer<T>
where
    T: NativeDecimalType + From<i64> + From<u64> + Shl<usize, Output = T> + BitOr<Output = T>,
    Msp: Copy + Into<i64>,
{
    let mut out = BufferMut::<T>::with_capacity(msp.len());
    out.extend_trusted(
        msp.iter()
            .zip(lower)
            .map(|(&value, parts)| assemble_wide_decimal_value(value.into(), parts)),
    );

    out.freeze()
}

/// Reassemble a decimal's unscaled integer from its signed MSP and `K` lower words.
///
/// Sign-extend the MSP to `T`, then append each lower word by shifting left 64 bits and
/// filling the low bits. Lower words are ordered most significant first. `T` must be at least
/// `i128` for one lower word and `i256` for two or three.
#[inline]
pub(crate) fn assemble_wide_decimal_value<T, const K: usize>(msp: i64, lower: [u64; K]) -> T
where
    T: NativeDecimalType + From<i64> + From<u64> + Shl<usize, Output = T> + BitOr<Output = T>,
{
    let mut value: T = msp.into();
    for part in lower {
        value = (value << LOWER_PART_BITS) | part.into();
    }

    value
}

#[cfg(test)]
mod tests;
