//! How a count of beta-steps is written on the film: its digits in groups
//! of three, apart by a plain space, and the word for what it counts
//! after them.

/// `number` with its digits in groups of three from the right, apart by a
/// plain space.
#[must_use]
pub fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            text.push(' ');
        }
        text.push(digit);
    }
    text
}

/// How `steps` beta-steps are counted on the film: the number, grouped,
/// and `β-reduction`, or `β-reductions` for any number but one.
#[must_use]
pub fn counted(steps: u64) -> String {
    let word = if steps == 1 { "β-reduction" } else { "β-reductions" };
    format!("{} {word}", grouped(steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_grouped_in_threes_apart_by_a_space() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(1), "1");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1000), "1 000");
        assert_eq!(grouped(4926), "4 926");
        assert_eq!(grouped(32_927_808), "32 927 808");
        assert_eq!(grouped(u64::MAX), "18 446 744 073 709 551 615");
    }

    #[test]
    fn a_count_says_beta_reductions_but_of_one() {
        assert_eq!(counted(0), "0 β-reductions");
        assert_eq!(counted(1), "1 β-reduction");
        assert_eq!(counted(2), "2 β-reductions");
        assert_eq!(counted(999), "999 β-reductions");
        assert_eq!(counted(1000), "1 000 β-reductions");
        assert_eq!(counted(32_927_808), "32 927 808 β-reductions");
    }
}
