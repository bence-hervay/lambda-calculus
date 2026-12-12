//! Numbers as decimal text, written and measured.

use super::sink::Sink;

/// The most digits a `u64` has.
const MOST_DIGITS: usize = 20;

/// Writes `value` in decimal.
pub(crate) fn write_decimal<S: Sink>(mut value: u64, sink: &mut S) -> Result<(), S::Error> {
    let mut digits = [b'0'; MOST_DIGITS];
    let mut first = MOST_DIGITS;
    loop {
        first -= 1;
        digits[first] += u8::try_from(value % 10).expect("a digit is below ten");
        value /= 10;
        if value == 0 {
            break;
        }
    }
    sink.text(std::str::from_utf8(&digits[first..]).expect("decimal digits are ASCII"))
}

/// The number of bytes [`write_decimal`] writes for `value`.
pub(crate) fn decimal_length(value: u64) -> u64 {
    value.checked_ilog10().map_or(1, |logarithm| u64::from(logarithm) + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(value: u64) -> String {
        let mut text = String::new();
        let Ok(()) = write_decimal(value, &mut text);
        text
    }

    #[test]
    fn numbers_are_written_as_the_standard_library_formats_them() {
        let mut values = vec![0, 1, 9, 10, 11, 99, 100, 12_345, u64::from(u32::MAX), u64::MAX];
        let mut power = 1_u64;
        while let Some(next) = power.checked_mul(10) {
            values.extend([next - 1, next, next + 1]);
            power = next;
        }
        for value in values {
            assert_eq!(written(value), value.to_string());
            assert_eq!(decimal_length(value), value.to_string().len() as u64, "{value}");
        }
    }
}
