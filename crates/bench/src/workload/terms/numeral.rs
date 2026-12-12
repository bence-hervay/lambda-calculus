//! Numbers as small terms.

/// The names of the Church numerals zero to ten in the
/// [prelude](super::PRELUDE).
const DIGITS: [&str; 11] =
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

/// A term over the [prelude](super::PRELUDE) that reduces to the Church
/// numeral of `number`, written in the named notation.
///
/// Up to ten it is the numeral itself. Past ten it is the number's decimal
/// expansion, `add digit (mul ten rest)`, so the text grows with the number
/// of digits, not with the number: a loop of a million iterations is a term
/// of a few dozen nodes that unfolds as it runs, not a numeral a million
/// nodes long that the engine would have to hold.
#[must_use]
pub fn church_numeral(number: u64) -> String {
    let mut digits = Vec::new();
    let mut rest = number;
    while rest > 10 {
        digits.push(rest % 10);
        rest /= 10;
    }
    // `rest` is the leading part, at most ten; the digits follow, lowest first.
    let mut text = digits_name(rest).to_owned();
    for digit in digits.into_iter().rev() {
        text = match digit {
            0 => format!("mul ten ({text})"),
            _ => format!("add {} (mul ten ({text}))", digits_name(digit)),
        };
    }
    text
}

fn digits_name(digit: u64) -> &'static str {
    DIGITS[usize::try_from(digit).expect("a digit is at most ten")]
}

#[cfg(test)]
mod tests {
    use lambda_reduce::machine::normalize;
    use lambda_reduce::{Fuel, ReadBackLimit};

    use super::*;
    use crate::workload::terms::Builder;
    use lambda_library::Encoding;
    use lambda_library::typed::Church;

    #[test]
    fn small_numbers_are_written_as_numerals_and_large_ones_by_their_digits() {
        assert_eq!(church_numeral(0), "zero");
        assert_eq!(church_numeral(10), "ten");
        assert_eq!(church_numeral(11), "add one (mul ten (one))");
        assert_eq!(church_numeral(20), "mul ten (two)");
        assert_eq!(church_numeral(100), "mul ten (ten)");
        assert_eq!(church_numeral(407), "add seven (mul ten (mul ten (four)))");
    }

    #[test]
    fn the_term_reduces_to_the_numeral_of_the_number() {
        for number in (0..=120).chain([999, 1_000, 1_001, 4_096, 65_535, 100_000]) {
            let mut builder = Builder::new().unwrap();
            let term = builder.parse(&church_numeral(number)).unwrap();
            let mut store = builder.into_store();
            let reduction =
                normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
            let result = reduction.finished().expect("the numeral is finished");
            assert_eq!(Church::decode(&store, result), Ok(number), "{number}");
        }
    }
}
