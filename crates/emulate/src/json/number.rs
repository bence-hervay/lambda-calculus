//! A JSON number, kept as its text and converted exactly on request.

use std::fmt;

/// A number as the text has it, which the grammar of JSON has checked.
///
/// The text is kept, not a float made of it, so that nothing is rounded
/// before the caller says what it needs: [`as_u64`](Self::as_u64) and
/// [`as_i64`](Self::as_i64) give the number only if it is exactly an
/// integer in range (`1.0` and `1e2` are, `1.5` is not), and
/// [`as_f32`](Self::as_f32) and [`as_f64`](Self::as_f64) round the
/// decimal once, to the nearest float of that width.
///
/// Two numbers are equal when their texts are: `1` and `1.0` are the same
/// integer but not the same number.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Number {
    text: Box<str>,
}

/// A number's text taken apart: its value is
/// `± integer.fraction × 10^exponent`.
struct Decimal<'a> {
    negative: bool,
    /// The digits before the point.
    integer: &'a str,
    /// The digits after the point, if any.
    fraction: &'a str,
    /// The exponent the text gives, saturated far beyond any that matters.
    exponent: i64,
}

/// Beyond this, an exponent's value no longer changes anything a number is
/// converted to: it is kept from growing without bound.
const EXPONENT_CAP: i64 = 1 << 40;

impl Number {
    /// The number whose text is `text`, which the caller has checked
    /// against the grammar.
    pub(super) fn from_checked_text(text: &str) -> Self {
        Self { text: text.into() }
    }

    /// The number's text, exactly as it stands in the file.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The number, if it is exactly an integer from 0 to `u64::MAX`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        let (negative, magnitude) = self.integer()?;
        if negative && magnitude != 0 {
            return None;
        }
        u64::try_from(magnitude).ok()
    }

    /// The number, if it is exactly an integer from `i64::MIN` to
    /// `i64::MAX`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        let (negative, magnitude) = self.integer()?;
        if negative {
            0_i128.checked_sub_unsigned(magnitude).and_then(|value| i64::try_from(value).ok())
        } else {
            i64::try_from(magnitude).ok()
        }
    }

    /// The nearest `f64`, ties to even, or `None` if the number is beyond
    /// the largest finite one.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        // The grammar of JSON numbers is a part of the one Rust's parser
        // reads, and that parser rounds correctly.
        self.text.parse::<f64>().ok().filter(|value| value.is_finite())
    }

    /// The nearest `f32`, rounded once from the decimal, ties to even, or
    /// `None` if the number is beyond the largest finite one.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        self.text.parse::<f32>().ok().filter(|value| value.is_finite())
    }

    /// The parts of the text.
    fn decimal(&self) -> Decimal<'_> {
        let text = &*self.text;
        let (negative, unsigned) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let (mantissa, exponent) = match unsigned.find(['e', 'E']) {
            Some(at) => (&unsigned[..at], parse_exponent(&unsigned[at + 1..])),
            None => (unsigned, 0),
        };
        let (integer, fraction) = match mantissa.find('.') {
            Some(at) => (&mantissa[..at], &mantissa[at + 1..]),
            None => (mantissa, ""),
        };
        Decimal { negative, integer, fraction, exponent }
    }

    /// The sign and magnitude, if the number is exactly an integer whose
    /// magnitude fits in a `u128` (the callers narrow it further).
    fn integer(&self) -> Option<(bool, u128)> {
        let Decimal { negative, integer, fraction, exponent } = self.decimal();
        // The significant digits, and the power of ten they are scaled by.
        let all = integer.bytes().chain(fraction.bytes());
        let leading = all.clone().take_while(|&digit| digit == b'0').count();
        let digits: Vec<u8> = all.skip(leading).collect();
        let trailing = digits.iter().rev().take_while(|&&digit| digit == b'0').count();
        let digits = &digits[..digits.len() - trailing];
        if digits.is_empty() {
            return Some((negative, 0));
        }
        let fraction_length = i64::try_from(fraction.len()).ok()?;
        let trailing = i64::try_from(trailing).ok()?;
        let scale = exponent - fraction_length + trailing;
        if scale < 0 {
            return None;
        }
        // u128 holds 38 decimal digits in full.
        let length = i64::try_from(digits.len()).ok()?;
        if length + scale > 39 {
            return None;
        }
        let mut magnitude: u128 = 0;
        for &digit in digits {
            magnitude = magnitude.checked_mul(10)?.checked_add(u128::from(digit - b'0'))?;
        }
        for _ in 0..scale {
            magnitude = magnitude.checked_mul(10)?;
        }
        Some((negative, magnitude))
    }
}

/// The value of an exponent's text (an optional sign and digits),
/// saturated at [`EXPONENT_CAP`] either way.
fn parse_exponent(text: &str) -> i64 {
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let magnitude = digits
        .bytes()
        .fold(0_i64, |value, digit| (value * 10 + i64::from(digit - b'0')).min(EXPONENT_CAP));
    if negative { -magnitude } else { magnitude }
}

impl fmt::Display for Number {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}

impl fmt::Debug for Number {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}
