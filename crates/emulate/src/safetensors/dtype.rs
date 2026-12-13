//! The types of a tensor's elements, and decoding the floating-point ones.

/// The type of a tensor's elements, by its name in the header.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Dtype {
    /// A byte, 0 for false and 1 for true.
    Bool,
    /// An unsigned 8-bit integer.
    U8,
    /// A signed 8-bit integer.
    I8,
    /// An 8-bit float with 5 exponent bits and 2 mantissa bits.
    F8E5M2,
    /// An 8-bit float with 4 exponent bits and 3 mantissa bits.
    F8E4M3,
    /// A signed 16-bit integer.
    I16,
    /// An unsigned 16-bit integer.
    U16,
    /// IEEE 754 half precision.
    F16,
    /// bfloat16: the upper half of an `f32`.
    BF16,
    /// A signed 32-bit integer.
    I32,
    /// An unsigned 32-bit integer.
    U32,
    /// IEEE 754 single precision.
    F32,
    /// IEEE 754 double precision.
    F64,
    /// A signed 64-bit integer.
    I64,
    /// An unsigned 64-bit integer.
    U64,
}

lambda_term::option::named_option! {
    Dtype: "element type" {
        Bool => "BOOL",
        U8 => "U8",
        I8 => "I8",
        F8E5M2 => "F8_E5M2",
        F8E4M3 => "F8_E4M3",
        I16 => "I16",
        U16 => "U16",
        F16 => "F16",
        BF16 => "BF16",
        I32 => "I32",
        U32 => "U32",
        F32 => "F32",
        F64 => "F64",
        I64 => "I64",
        U64 => "U64",
    }
}

impl Dtype {
    /// The bytes an element takes.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E5M2 | Self::F8E4M3 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// The format, if every element converts to an `f32` exactly.
    #[must_use]
    pub const fn float_format(self) -> Option<FloatFormat> {
        match self {
            Self::F32 => Some(FloatFormat::F32),
            Self::F16 => Some(FloatFormat::F16),
            Self::BF16 => Some(FloatFormat::BF16),
            Self::Bool
            | Self::U8
            | Self::I8
            | Self::F8E5M2
            | Self::F8E4M3
            | Self::I16
            | Self::U16
            | Self::I32
            | Self::U32
            | Self::F64
            | Self::I64
            | Self::U64 => None,
        }
    }
}

/// The element types whose every value is an `f32`, so that decoding them
/// changes no value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatFormat {
    /// IEEE 754 single precision, little-endian.
    F32,
    /// IEEE 754 half precision, little-endian.
    F16,
    /// bfloat16, little-endian.
    BF16,
}

impl FloatFormat {
    /// The type of element.
    #[must_use]
    pub const fn dtype(self) -> Dtype {
        match self {
            Self::F32 => Dtype::F32,
            Self::F16 => Dtype::F16,
            Self::BF16 => Dtype::BF16,
        }
    }

    /// The value of the element whose little-endian bytes are `bytes`.
    ///
    /// # Panics
    ///
    /// Panics unless `bytes` is one element long.
    #[must_use]
    pub fn decode_one(self, bytes: &[u8]) -> f32 {
        match self {
            Self::F32 => f32::from_le_bytes(bytes.try_into().expect("four bytes")),
            Self::F16 => f16_to_f32(u16::from_le_bytes(bytes.try_into().expect("two bytes"))),
            Self::BF16 => {
                let bits = u16::from_le_bytes(bytes.try_into().expect("two bytes"));
                f32::from_bits(u32::from(bits) << 16)
            }
        }
    }

    /// Decodes the elements whose bytes are `bytes` into `output`, one
    /// element an entry: infinities and NaNs as they are, NaN payloads kept
    /// where `f32` has room for them.
    ///
    /// The format is looked at once, and each has a loop of its own over
    /// elements of a fixed size, which the compiler can turn into wide
    /// instructions; asking for the format at every element, as
    /// [`decode_one`](Self::decode_one) does, keeps it from that.
    ///
    /// # Panics
    ///
    /// Panics unless `bytes` holds exactly `output.len()` elements.
    pub fn decode(self, bytes: &[u8], output: &mut [f32]) {
        let size = self.dtype().size();
        assert_eq!(bytes.len(), output.len() * size, "one element an entry");
        match self {
            Self::F32 => {
                for (out, element) in output.iter_mut().zip(bytes.chunks_exact(4)) {
                    *out = f32::from_le_bytes(element.try_into().expect("four bytes"));
                }
            }
            Self::F16 => {
                for (out, element) in output.iter_mut().zip(bytes.chunks_exact(2)) {
                    *out = f16_to_f32(u16::from_le_bytes(element.try_into().expect("two bytes")));
                }
            }
            Self::BF16 => {
                for (out, element) in output.iter_mut().zip(bytes.chunks_exact(2)) {
                    let bits = u16::from_le_bytes(element.try_into().expect("two bytes"));
                    *out = f32::from_bits(u32::from(bits) << 16);
                }
            }
        }
    }
}

/// The `f32` whose value the IEEE half-precision `bits` stand for, which
/// always exists: 11 bits of precision and exponents from −24 to 15 fit in
/// those of an `f32`.
#[must_use]
pub const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let magnitude = match (exponent, mantissa) {
        (0, 0) => 0,
        (0, _) => {
            // Subnormal: mantissa · 2^−24. Shift the leading one into the
            // implicit place, lowering the exponent once a shift.
            let shift = mantissa.leading_zeros() - 21;
            let normal = (mantissa << shift) & 0x3ff;
            ((127 - 15 + 1 - shift) << 23) | (normal << 13)
        }
        (0x1f, _) => (0xff << 23) | (mantissa << 13),
        _ => ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_dtype_has_its_name_from_the_format_and_reads_back() {
        for dtype in Dtype::ALL {
            assert_eq!(dtype.name().parse::<Dtype>(), Ok(dtype));
        }
        assert_eq!(Dtype::BF16.to_string(), "BF16");
        assert_eq!("F8_E4M3".parse::<Dtype>(), Ok(Dtype::F8E4M3));
        assert!("bf16".parse::<Dtype>().is_err());
        assert!("F4".parse::<Dtype>().is_err());
    }

    #[test]
    fn only_the_floats_an_f32_holds_exactly_decode() {
        let floats: Vec<Dtype> =
            Dtype::ALL.iter().copied().filter(|dtype| dtype.float_format().is_some()).collect();
        assert_eq!(floats, [Dtype::F16, Dtype::BF16, Dtype::F32]);
        for &dtype in &floats {
            assert_eq!(dtype.float_format().map(FloatFormat::dtype), Some(dtype));
        }
        assert_eq!(Dtype::U64.size(), 8);
        assert_eq!(Dtype::F8E5M2.size(), 1);
    }

    #[test]
    fn a_half_decodes_to_its_value_in_every_class() {
        let cases: [(u16, f32); 10] = [
            (0x0000, 0.0),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7bff, 65504.0),
            (0x0400, 6.103_515_6e-5),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
            (0x7c00, f32::INFINITY),
            (0xfc00, f32::NEG_INFINITY),
        ];
        for (bits, value) in cases {
            assert_eq!(f16_to_f32(bits), value, "{bits:#06x}");
        }
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x7c01).to_bits(), 0x7f80_2000);
    }

    #[test]
    fn every_half_decodes_to_the_value_its_fields_define() {
        for bits in 0..=u16::MAX {
            let exponent = i32::from((bits >> 10) & 0x1f);
            let mantissa = f64::from(bits & 0x3ff);
            let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
            let decoded = f16_to_f32(bits);
            match exponent {
                0x1f if mantissa == 0.0 => assert_eq!(f64::from(decoded), sign * f64::INFINITY),
                0x1f => assert!(decoded.is_nan()),
                0 => assert_eq!(f64::from(decoded), sign * mantissa * 2f64.powi(-24)),
                _ => assert_eq!(
                    f64::from(decoded),
                    sign * (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
                ),
            }
        }
    }

    #[test]
    fn a_row_of_each_format_decodes_element_by_element() {
        let mut output = [0.0_f32; 2];
        FloatFormat::F32.decode(&[0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0], &mut output);
        assert_eq!(output, [1.0, -2.0]);
        FloatFormat::F16.decode(&[0x00, 0x3c, 0x00, 0xc0], &mut output);
        assert_eq!(output, [1.0, -2.0]);
        FloatFormat::BF16.decode(&[0x80, 0x3f, 0x49, 0x40], &mut output);
        assert_eq!(output, [1.0, 3.140_625]);
    }

    #[test]
    fn decoding_a_row_is_decoding_every_element_alone_bit_for_bit() {
        // Every half and every bfloat16, NaNs and their payloads included.
        let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut output = vec![0.0_f32; 1 << 16];
        for format in [FloatFormat::F16, FloatFormat::BF16] {
            format.decode(&bytes, &mut output);
            for (element, value) in bytes.chunks_exact(2).zip(&output) {
                assert_eq!(value.to_bits(), format.decode_one(element).to_bits(), "{format:?}");
            }
        }
        // Singles that cover every exponent and both signs.
        let singles: Vec<u32> = (0..=u16::MAX).map(|high| u32::from(high) << 16 | 0x5a5a).collect();
        let bytes: Vec<u8> = singles.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        FloatFormat::F32.decode(&bytes, &mut output);
        for (&bits, value) in singles.iter().zip(&output) {
            assert_eq!(value.to_bits(), bits);
        }
    }

    #[test]
    #[should_panic(expected = "one element an entry")]
    fn decoding_bytes_of_another_length_is_a_broken_contract() {
        FloatFormat::BF16.decode(&[0; 3], &mut [0.0; 2]);
    }
}
