// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Temporal extension data types.

use std::fmt;
use std::sync::Arc;

use jiff::fmt::temporal::DateTimeParser;
use jiff::tz::TimeZone;
use vortex_array::dtype::Claim;
use vortex_array::dtype::Claims;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::extension::ExtDType;
use vortex_array::dtype::extension::ExtId;
use vortex_array::dtype::extension::ExtVTable;
use vortex_array::scalar::ScalarValue;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::datetime::TimeUnit;

/// A timestamp stored as an `i64` count of seconds, milliseconds, microseconds, or nanoseconds.
///
/// Every storage value is valid. Formatting falls back to the raw count when jiff cannot format it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Timestamp;

impl Timestamp {
    /// Creates a timestamp dtype with the given time unit and nullability.
    ///
    /// # Panics
    ///
    /// Panics if `time_unit` is [`TimeUnit::Days`].
    pub fn new(time_unit: TimeUnit, nullability: Nullability) -> ExtDType<Self> {
        Self::new_with_tz(time_unit, None, nullability)
    }

    /// Creates a timestamp dtype with the given time unit, time zone, and nullability.
    ///
    /// # Errors
    ///
    /// Returns an error for [`TimeUnit::Days`] or an unresolved time zone. IANA names and fixed
    /// UTC offsets are accepted.
    pub fn try_new_with_tz(
        time_unit: TimeUnit,
        timezone: Option<Arc<str>>,
        nullability: Nullability,
    ) -> VortexResult<ExtDType<Self>> {
        ExtDType::try_new(
            TimestampOptions {
                unit: time_unit,
                tz: timezone,
            },
            nullability,
        )
    }

    /// Creates a timestamp dtype with the given time unit, time zone, and nullability.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::try_new_with_tz`] rejects the unit or time zone.
    pub fn new_with_tz(
        time_unit: TimeUnit,
        timezone: Option<Arc<str>>,
        nullability: Nullability,
    ) -> ExtDType<Self> {
        Self::try_new_with_tz(time_unit, timezone, nullability)
            .vortex_expect("timestamp unit and time zone must be valid")
    }

    /// Creates a timestamp dtype with the given options and nullability.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::try_new_with_tz`] rejects the unit or time zone.
    pub fn new_with_options(options: TimestampOptions, nullability: Nullability) -> ExtDType<Self> {
        Self::new_with_tz(options.unit, options.tz, nullability)
    }
}

/// Options for the Timestamp DType.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TimestampOptions {
    /// The time unit of the timestamp.
    pub unit: TimeUnit,
    /// The timezone of the timestamp, if any.
    pub tz: Option<Arc<str>>,
}

impl fmt::Display for TimestampOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.tz {
            Some(tz) => write!(f, "{}, tz={}", self.unit, tz),
            None => write!(f, "{}", self.unit),
        }
    }
}

/// Resolve an Arrow timestamp timezone, accepting IANA names and fixed offsets.
pub fn resolve_time_zone(name: Option<&str>) -> VortexResult<TimeZone> {
    Ok(match name {
        Some(name) if name.starts_with('+') || name.starts_with('-') => {
            DateTimeParser::new().parse_time_zone(name)?
        }
        Some(name) => TimeZone::get(name)?,
        None => TimeZone::UTC,
    })
}

/// Shift a timestamp count into the local wall-clock time of `zone`.
///
/// The whole days and the remainder of the result give the local date and time of day. A timestamp
/// without a time zone already counts local time, so a `None` zone returns the count unchanged.
///
/// The result is an `i128` because the shift can move a count near either end of the `i64` range
/// past that end.
pub fn local_count(value: i64, unit: TimeUnit, zone: Option<&TimeZone>) -> VortexResult<i128> {
    let Some(zone) = zone else {
        return Ok(i128::from(value));
    };

    let units_per_second = TimeUnit::Seconds.nanos_per_unit() / unit.nanos_per_unit();
    let offset = if let Ok(offset) = zone.to_fixed_offset() {
        offset
    } else {
        let second = value.div_euclid(units_per_second);
        let nanos = value.rem_euclid(units_per_second) * unit.nanos_per_unit();
        zone.to_offset(jiff::Timestamp::new(second, i32::try_from(nanos)?)?)
    };

    Ok(i128::from(value) + i128::from(offset.seconds()) * i128::from(units_per_second))
}

/// Unpacked value of a [`Timestamp`] extension scalar.
///
/// Each variant carries the raw storage value and an optional timezone.
pub enum TimestampValue<'a> {
    /// Seconds since the Unix epoch.
    Seconds(i64, Option<&'a Arc<str>>),
    /// Milliseconds since the Unix epoch.
    Milliseconds(i64, Option<&'a Arc<str>>),
    /// Microseconds since the Unix epoch.
    Microseconds(i64, Option<&'a Arc<str>>),
    /// Nanoseconds since the Unix epoch.
    Nanoseconds(i64, Option<&'a Arc<str>>),
}

impl fmt::Display for TimestampValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (unit, value, tz) = match *self {
            TimestampValue::Seconds(v, tz) => (TimeUnit::Seconds, v, tz),
            TimestampValue::Milliseconds(v, tz) => (TimeUnit::Milliseconds, v, tz),
            TimestampValue::Microseconds(v, tz) => (TimeUnit::Microseconds, v, tz),
            TimestampValue::Nanoseconds(v, tz) => (TimeUnit::Nanoseconds, v, tz),
        };

        // A span cannot hold i64::MIN nanoseconds, even though it denotes a valid instant.
        let nanos = i128::from(value) * i128::from(unit.nanos_per_unit());
        let Ok(ts) = jiff::Timestamp::from_nanosecond(nanos) else {
            return write!(f, "{value}{unit}");
        };

        if let Some(tz) = tz
            && let Ok(zone) = resolve_time_zone(Some(tz))
        {
            return write!(f, "{}", ts.to_zoned_datetime(zone));
        }
        write!(f, "{ts}")
    }
}

impl ExtVTable for Timestamp {
    type Metadata = TimestampOptions;
    type StoredMetadata = Self::Metadata;

    type NativeValue<'a> = TimestampValue<'a>;

    fn id(&self) -> ExtId {
        static ID: CachedId = CachedId::new("vortex.timestamp");
        *ID
    }

    // NOTE(ngates): unfortunately we're stuck with this hand-rolled serialization format for
    //  backwards compatibility.
    fn serialize_metadata(&self, metadata: &Self::Metadata) -> VortexResult<Vec<u8>> {
        let mut bytes = Vec::with_capacity(4);
        let unit_tag: u8 = metadata.unit.into();

        bytes.push(unit_tag);

        // Encode time_zone as u16 length followed by utf8 bytes.
        match &metadata.tz {
            None => bytes.extend_from_slice(0u16.to_le_bytes().as_slice()),
            Some(tz) => {
                let tz_bytes = tz.as_bytes();
                let tz_len = u16::try_from(tz_bytes.len())
                    .unwrap_or_else(|err| vortex_panic!("tz did not fit in u16: {}", err));
                bytes.extend_from_slice(tz_len.to_le_bytes().as_slice());
                bytes.extend_from_slice(tz_bytes);
            }
        }

        Ok(bytes)
    }

    fn deserialize_metadata(&self, data: &[u8]) -> VortexResult<Self::StoredMetadata> {
        vortex_ensure!(
            data.len() >= 3,
            "Timestamp metadata must have at least 3 bytes, got {}",
            data.len()
        );

        let tag = data[0];
        let time_unit = TimeUnit::try_from(tag)?;
        let tz_len_bytes: [u8; 2] = data[1..3]
            .try_into()
            .ok()
            .vortex_expect("Verified to have two bytes");
        let tz_len = u16::from_le_bytes(tz_len_bytes) as usize;
        if tz_len == 0 {
            return Ok(TimestampOptions {
                unit: time_unit,
                tz: None,
            });
        }

        // Attempt to load from len-prefixed bytes
        vortex_ensure!(
            data.len() >= 3 + tz_len,
            "Timestamp metadata is truncated: declared timezone length {} but only {} bytes available",
            tz_len,
            data.len() - 3
        );
        let tz_bytes = &data[3..3 + tz_len];
        let tz: Arc<str> = str::from_utf8(tz_bytes)
            .map_err(|e| vortex_err!("timezone is not valid utf8 string: {e}"))?
            .to_string()
            .into();
        Ok(TimestampOptions {
            unit: time_unit,
            tz: Some(tz),
        })
    }

    fn metadata_from_storage(
        &self,
        stored_metadata: Self::StoredMetadata,
        _storage_dtype: &DType,
    ) -> VortexResult<Self::Metadata> {
        Ok(stored_metadata)
    }

    fn storage_dtype(_metadata: &Self::Metadata) -> DType {
        DType::Primitive(PType::I64, Nullability::NonNullable)
    }

    fn claims(_metadata: &Self::Metadata) -> Claims {
        Claims::none().with(Claim::Ord)
    }

    fn validate_metadata(metadata: &Self::Metadata) -> VortexResult<()> {
        vortex_ensure!(
            metadata.unit != TimeUnit::Days,
            "Timestamp time unit must be finer than days, got {:?}",
            metadata.unit
        );
        resolve_time_zone(metadata.tz.as_deref())?;

        Ok(())
    }

    fn unpack_native<'a>(
        ext_dtype: &'a ExtDType<Self>,
        storage_value: &'a ScalarValue,
    ) -> VortexResult<Self::NativeValue<'a>> {
        let metadata = ext_dtype.metadata();
        let ts_value = storage_value.as_primitive().cast::<i64>()?;
        let tz = metadata.tz.as_ref();

        Ok(match metadata.unit {
            TimeUnit::Nanoseconds => TimestampValue::Nanoseconds(ts_value, tz),
            TimeUnit::Microseconds => TimestampValue::Microseconds(ts_value, tz),
            TimeUnit::Milliseconds => TimestampValue::Milliseconds(ts_value, tz),
            TimeUnit::Seconds => TimestampValue::Seconds(ts_value, tz),
            TimeUnit::Days => vortex_bail!("Timestamp does not support Days time unit"),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::Nullability::Nullable;
    use vortex_array::scalar::PValue;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar::ScalarValue;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::datetime::TimeUnit;
    use crate::datetime::Timestamp;
    use crate::datetime::TimestampValue;
    use crate::datetime::resolve_time_zone;

    #[test]
    fn validate_timestamp_scalar() -> VortexResult<()> {
        let dtype = DType::Extension(Timestamp::new(TimeUnit::Seconds, Nullable).erased());
        Scalar::try_new(dtype, Some(ScalarValue::Primitive(PValue::I64(0))))?;

        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[rstest]
    #[case::end_of_9999(
        TimeUnit::Microseconds,
        253_402_214_400_000_000,
        "253402214400000000µs"
    )]
    #[case::start_of_neg_9999(TimeUnit::Seconds, -377_705_116_800, "-377705116800s")]
    #[case::max(TimeUnit::Microseconds, i64::MAX, "9223372036854775807µs")]
    fn test_accept_timestamp_beyond_jiff_range(
        #[case] unit: TimeUnit,
        #[case] value: i64,
        #[case] expected: &str,
        #[values(None, Some(Arc::from("UTC")))] timezone: Option<Arc<str>>,
    ) -> VortexResult<()> {
        let dtype = DType::Extension(Timestamp::new_with_tz(unit, timezone, Nullable).erased());
        let scalar = Scalar::try_new(dtype, Some(ScalarValue::from(value)))?;
        assert_eq!(scalar.as_extension().to_string(), expected);

        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[rstest]
    #[case("+01:00", "1970-01-01T01:00:00+01:00[+01:00]")]
    #[case("-05:30", "1969-12-31T18:30:00-05:30[-05:30]")]
    fn display_fixed_offset_timestamp(
        #[case] timezone: &str,
        #[case] expected: &str,
    ) -> VortexResult<()> {
        let dtype = DType::Extension(
            Timestamp::new_with_tz(TimeUnit::Seconds, Some(timezone.into()), Nullable).erased(),
        );
        let scalar = Scalar::try_new(dtype, Some(ScalarValue::Primitive(PValue::I64(0))))?;
        assert_eq!(format!("{}", scalar.as_extension()), expected);
        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn reject_timestamp_with_invalid_timezone() {
        assert!(
            Timestamp::try_new_with_tz(
                TimeUnit::Seconds,
                Some(Arc::from("Not/A/Timezone")),
                Nullable,
            )
            .is_err()
        );
    }

    #[test]
    fn test_reject_timestamp_days() {
        assert!(Timestamp::try_new_with_tz(TimeUnit::Days, None, Nullable).is_err());
    }

    #[rstest]
    #[case::seconds(TimeUnit::Seconds, i64::MAX)]
    #[case::milliseconds(TimeUnit::Milliseconds, i64::MAX)]
    #[case::microseconds(TimeUnit::Microseconds, i64::MAX)]
    #[case::nanoseconds(TimeUnit::Nanoseconds, i64::MIN)]
    fn test_accept_timestamp_storage_extremes(
        #[case] unit: TimeUnit,
        #[case] value: i64,
    ) -> VortexResult<()> {
        let dtype = DType::Extension(Timestamp::new(unit, Nullable).erased());
        Scalar::try_new(dtype, Some(ScalarValue::from(value)))?;

        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn display_timestamp_scalar() {
        // Local (no timezone) timestamp.
        let local_dtype = DType::Extension(Timestamp::new(TimeUnit::Seconds, Nullable).erased());
        let scalar =
            Scalar::try_new(local_dtype, Some(ScalarValue::Primitive(PValue::I64(0)))).unwrap();
        assert_eq!(format!("{}", scalar.as_extension()), "1970-01-01T00:00:00Z");

        // Zoned timestamp.
        let zoned_dtype = DType::Extension(
            Timestamp::new_with_tz(
                TimeUnit::Seconds,
                Some(Arc::from("America/New_York")),
                Nullable,
            )
            .erased(),
        );
        let scalar =
            Scalar::try_new(zoned_dtype, Some(ScalarValue::Primitive(PValue::I64(0)))).unwrap();
        assert_eq!(
            format!("{}", scalar.as_extension()),
            "1969-12-31T19:00:00-05:00[America/New_York]"
        );
    }

    #[rstest]
    #[case::compact(false)]
    #[case::pretty(true)]
    fn test_debug_preserves_metadata(#[case] pretty: bool) -> VortexResult<()> {
        let dtype =
            Timestamp::try_new_with_tz(TimeUnit::Milliseconds, Some("UTC".into()), Nullable)?
                .erased();
        let output = if pretty {
            format!("{dtype:#?}")
        } else {
            format!("{dtype:?}")
        };

        assert!(output.starts_with("ExtDType {"), "{output}");
        assert!(output.contains("metadata: TimestampOptions {"), "{output}");
        assert!(output.contains("unit: Milliseconds"), "{output}");
        assert_eq!(
            output.contains("metadata: TimestampOptions {\n"),
            pretty,
            "{output}"
        );
        assert_eq!(output.matches("UTC").count(), 1, "{output}");

        Ok(())
    }

    #[test]
    fn deserialize_empty_metadata_returns_error() {
        use vortex_array::dtype::extension::ExtVTable;

        let vtable = Timestamp;
        assert!(vtable.deserialize_metadata(&[]).is_err());
    }

    #[test]
    fn deserialize_too_short_metadata_returns_error() {
        use vortex_array::dtype::extension::ExtVTable;

        let vtable = Timestamp;
        // Only 2 bytes - too short for the required 3-byte header.
        assert!(vtable.deserialize_metadata(&[0x00, 0x01]).is_err());
    }

    #[test]
    fn deserialize_truncated_timezone_returns_error() {
        use vortex_array::dtype::extension::ExtVTable;

        let vtable = Timestamp;
        // Valid tag (0x00 = Nanoseconds), tz_len = 10 (little-endian: [0x0A, 0x00]),
        // but only 3 bytes of timezone data instead of the declared 10.
        let data = [0x00u8, 0x0A, 0x00, b'U', b'T', b'C'];
        assert!(vtable.deserialize_metadata(&data).is_err());
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn display_renders_fixed_offset() {
        let utc = Arc::from("+00:00");
        assert_eq!(
            TimestampValue::Seconds(1, Some(&utc)).to_string(),
            "1970-01-01T00:00:01+00:00[UTC]"
        );

        let tokyo = Arc::from("+09:00");
        assert_eq!(
            TimestampValue::Seconds(1, Some(&tokyo)).to_string(),
            "1970-01-01T09:00:01+09:00[+09:00]"
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn display_falls_back_on_unresolvable_timezone() {
        let bad = Arc::from("Not/A/Timezone");
        let unzoned = TimestampValue::Seconds(1, None).to_string();
        assert_eq!(TimestampValue::Seconds(1, Some(&bad)).to_string(), unzoned);
    }

    #[rstest]
    // 9999-12-31T00:00:00Z
    #[case(TimeUnit::Seconds, 253_402_214_400)]
    #[case(TimeUnit::Milliseconds, 253_402_214_400_000)]
    #[case(TimeUnit::Microseconds, 253_402_214_400_000_000)]
    // 9999-12-31T23:59:59.999999Z and 10000-01-01T00:00:00Z
    #[case(TimeUnit::Microseconds, 253_402_300_799_999_999)]
    #[case(TimeUnit::Seconds, 253_402_300_800)]
    // 0001-01-01T00:00:00Z
    #[case(TimeUnit::Seconds, -62_135_596_800)]
    #[case(TimeUnit::Microseconds, -62_135_596_800_000_000)]
    // -9999-01-01T00:00:00Z
    #[case(TimeUnit::Seconds, -377_705_116_800)]
    #[case(TimeUnit::Milliseconds, -377_705_116_800_000)]
    #[case(TimeUnit::Microseconds, -377_705_116_800_000_000)]
    #[case(TimeUnit::Seconds, i64::MAX)]
    #[case(TimeUnit::Seconds, i64::MIN)]
    #[case(TimeUnit::Milliseconds, i64::MAX)]
    #[case(TimeUnit::Milliseconds, i64::MIN)]
    #[case(TimeUnit::Microseconds, i64::MAX)]
    #[case(TimeUnit::Microseconds, i64::MIN)]
    fn every_i64_storage_value_is_a_valid_timestamp_scalar(
        #[case] unit: TimeUnit,
        #[case] storage_value: i64,
    ) {
        let dtype = DType::Extension(Timestamp::new(unit, Nullable).erased());
        let scalar = Scalar::try_new(dtype, Some(storage_value.into()))
            .expect("every i64 count is a timestamp storage value");
        // Rendering one past Jiff's range must not abort either.
        let _rendered = format!("{}", scalar.as_extension());
    }

    #[test]
    fn the_9999_12_31_sentinel_renders() {
        assert_eq!(
            TimestampValue::Microseconds(253_402_214_400_000_000, None).to_string(),
            "253402214400000000µs"
        );
        assert_eq!(
            TimestampValue::Seconds(253_402_207_200, None).to_string(),
            "9999-12-30T22:00:00Z"
        );
    }

    #[rstest]
    #[case(i64::MIN)]
    #[case(i64::MIN + 1)]
    #[case(0)]
    #[case(i64::MAX)]
    fn every_i64_is_a_valid_nanosecond_timestamp(#[case] storage_value: i64) {
        let dtype = DType::Extension(Timestamp::new(TimeUnit::Nanoseconds, Nullable).erased());
        Scalar::try_new(dtype, Some(storage_value.into()))
            .expect("every i64 nanosecond count is an instant a timestamp can represent");
    }

    #[rstest]
    #[case(
        TimestampValue::Nanoseconds(i64::MIN, None),
        "1677-09-21T00:12:43.145224192Z"
    )]
    #[case(
        TimestampValue::Nanoseconds(i64::MAX, None),
        "2262-04-11T23:47:16.854775807Z"
    )]
    #[case(TimestampValue::Nanoseconds(0, None), "1970-01-01T00:00:00Z")]
    #[case(TimestampValue::Seconds(1_709_251_200, None), "2024-03-01T00:00:00Z")]
    fn display_renders_every_instant_a_scalar_carries(
        #[case] value: TimestampValue<'_>,
        #[case] expected: &str,
    ) {
        assert_eq!(value.to_string(), expected);
    }

    #[rstest]
    #[case(TimestampValue::Seconds(i64::MAX, None), "9223372036854775807s")]
    #[case(TimestampValue::Seconds(i64::MIN, None), "-9223372036854775808s")]
    #[case(TimestampValue::Milliseconds(i64::MAX, None), "9223372036854775807ms")]
    #[case(TimestampValue::Seconds(253_402_300_800, None), "253402300800s")]
    fn display_falls_back_on_a_count_that_is_not_an_instant(
        #[case] value: TimestampValue<'_>,
        #[case] expected: &str,
    ) {
        assert_eq!(value.to_string(), expected);
    }

    #[cfg_attr(miri, ignore)]
    #[rstest]
    #[case("+00:00", true)]
    #[case("-05:30", true)]
    #[case("America/New_York", true)]
    #[case("Not/A/Timezone", false)]
    fn test_extension_scalar_at_resolves_timezone(
        #[case] timezone: &str,
        #[case] expected_ok: bool,
    ) {
        let ext_dtype = Timestamp::try_new_with_tz(
            TimeUnit::Microseconds,
            Some(Arc::from(timezone)),
            Nullability::NonNullable,
        );
        let Ok(ext_dtype) = ext_dtype else {
            assert!(!expected_ok, "{timezone} should resolve");
            return;
        };
        let array = ExtensionArray::new(
            ext_dtype.erased(),
            buffer![1_000_000i64, 2_000_000].into_array(),
        )
        .into_array();

        let mut ctx = VortexSession::empty().create_execution_ctx();
        assert_eq!(
            array.execute_scalar(0, &mut ctx).is_ok(),
            expected_ok,
            "for {timezone}"
        );
    }

    #[test]
    fn test_ext_scalar_cast_between_timestamp_units_is_refused() {
        let millis = Scalar::try_new(
            DType::Extension(
                Timestamp::new(TimeUnit::Milliseconds, Nullability::NonNullable).erased(),
            ),
            Some(1_709_251_200_000i64.into()),
        )
        .unwrap();

        let nanos = DType::Extension(
            Timestamp::new(TimeUnit::Nanoseconds, Nullability::NonNullable).erased(),
        );
        assert!(millis.cast(&nanos).is_err());
    }

    #[rstest]
    // Iceberg emits this form for every `timestamptz` column.
    #[case("+00:00", 0)]
    #[case("-00:00", 0)]
    #[case("+09:00", 9 * 60 * 60)]
    #[case("-05:30", -(5 * 60 * 60 + 30 * 60))]
    #[case("+14:00", 14 * 60 * 60)]
    // The abbreviated forms Arrow also permits.
    #[case("+0930", 9 * 60 * 60 + 30 * 60)]
    #[case("-08", -(8 * 60 * 60))]
    fn resolves_fixed_offset(
        #[case] timezone: &str,
        #[case] expected_seconds: i32,
    ) -> VortexResult<()> {
        let tz = resolve_time_zone(Some(timezone))?;
        assert_eq!(tz.to_fixed_offset()?.seconds(), expected_seconds);
        Ok(())
    }

    #[test]
    fn resolves_iana_name() -> VortexResult<()> {
        let tz = resolve_time_zone(Some("America/New_York"))?;
        assert_eq!(tz.iana_name(), Some("America/New_York"));
        assert_eq!(resolve_time_zone(Some("UTC"))?, jiff::tz::TimeZone::UTC);
        Ok(())
    }

    #[rstest]
    #[case("Not/A/Timezone")]
    #[case("")]
    // Missing sign.
    #[case("00:00")]
    // Wrong separator, and a bare separator in the abbreviated position.
    #[case("+00-00")]
    #[case("+0:000")]
    // Non-digits where digits are required.
    #[case("+aa:bb")]
    #[case("+ab")]
    // Minutes out of range.
    #[case("+00:60")]
    #[case("+0099")]
    // Hours beyond the ±25:59:59 offset range.
    #[case("+26:00")]
    #[case("-99")]
    fn rejects_invalid_timezone(#[case] timezone: &str) {
        assert!(
            resolve_time_zone(Some(timezone)).is_err(),
            "expected {timezone} to be rejected"
        );
    }
}
