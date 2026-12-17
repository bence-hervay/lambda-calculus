//! Numbers as people read them.

use std::time::Duration;

/// A count with its digits in groups of three: `1,048,576`.
pub(super) fn grouped(count: u64) -> String {
    let digits = count.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (position, digit) in digits.chars().enumerate() {
        if position > 0 && (digits.len() - position).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// A time in milliseconds, to a tenth of a microsecond: `38.2140`.
pub(super) fn milliseconds(time: Duration) -> String {
    format!("{:.4}", time.as_secs_f64() * 1e3)
}

/// A fraction as a percentage with one decimal: `12.3%`.
pub(super) fn percent(fraction: f64) -> String {
    format!("{:.1}%", fraction * 100.0)
}

/// A rate per second in millions, with two decimals: `104.69`.
pub(super) fn millions(rate: f64) -> String {
    format!("{:.2}", rate / 1e6)
}

/// A rate per second of things that take a while each, with three
/// decimals: `0.238`.
pub(super) fn units(rate: f64) -> String {
    format!("{rate:.3}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_grouped_in_threes_from_the_right() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1_000), "1,000");
        assert_eq!(grouped(1_048_576), "1,048,576");
        assert_eq!(grouped(u64::MAX), "18,446,744,073,709,551,615");
    }

    #[test]
    fn times_fractions_and_rates_keep_a_fixed_number_of_decimals() {
        assert_eq!(milliseconds(Duration::from_micros(38_214)), "38.2140");
        assert_eq!(milliseconds(Duration::from_nanos(12_345)), "0.0123");
        assert_eq!(milliseconds(Duration::from_secs(5)), "5000.0000");
        assert_eq!(percent(0.1234), "12.3%");
        assert_eq!(percent(0.0), "0.0%");
        assert_eq!(millions(104_690_000.0), "104.69");
        assert_eq!(units(0.2384), "0.238");
    }
}
