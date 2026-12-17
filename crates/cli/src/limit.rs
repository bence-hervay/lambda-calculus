//! Limits as they are typed on the command line.

use std::fmt;
use std::str::FromStr;

/// A limit as the command line states it: a whole number, or `unlimited`.
///
/// Every limit of the lower crates (fuel, bytes of text, bits, pixels,
/// segments) is a small type of its own with an `UNLIMITED` constant. This
/// is the one spelling they share on the command line; each is converted
/// to its own type where it is used.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Limit {
    /// No more than this many.
    AtMost(u64),
    /// As many as it takes.
    Unlimited,
}

impl Limit {
    /// The word that stands for no limit.
    pub const UNLIMITED: &'static str = "unlimited";

    /// The limit as a number, in which `u64::MAX` means none: the form the
    /// limits of the lower crates are built from.
    #[must_use]
    pub const fn get(self) -> u64 {
        match self {
            Self::AtMost(count) => count,
            Self::Unlimited => u64::MAX,
        }
    }

    /// The limit a number of the lower crates stands for.
    #[must_use]
    pub const fn of(count: u64) -> Self {
        match count {
            u64::MAX => Self::Unlimited,
            count => Self::AtMost(count),
        }
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtMost(count) => count.fmt(formatter),
            Self::Unlimited => formatter.write_str(Self::UNLIMITED),
        }
    }
}

/// Text that is neither a whole number nor `unlimited`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InvalidLimit {
    /// What was given.
    pub given: String,
}

impl fmt::Display for InvalidLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is not a limit: expected a whole number below 2^64 or `{}`",
            self.given,
            Limit::UNLIMITED
        )
    }
}

impl std::error::Error for InvalidLimit {}

impl FromStr for Limit {
    type Err = InvalidLimit;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == Self::UNLIMITED {
            return Ok(Self::Unlimited);
        }
        // `u64::from_str` accepts a sign; a limit has none.
        if !text.is_empty()
            && text.bytes().all(|byte| byte.is_ascii_digit())
            && let Ok(count) = text.parse()
        {
            return Ok(Self::AtMost(count));
        }
        Err(InvalidLimit { given: text.to_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_a_number_or_the_word_unlimited() {
        assert_eq!("0".parse(), Ok(Limit::AtMost(0)));
        assert_eq!("1000".parse(), Ok(Limit::AtMost(1000)));
        assert_eq!("18446744073709551615".parse(), Ok(Limit::AtMost(u64::MAX)));
        assert_eq!("unlimited".parse(), Ok(Limit::Unlimited));
    }

    #[test]
    fn anything_else_is_refused_with_what_was_expected() {
        for given in ["", "-1", "+1", "1.5", "1e3", "ten", "Unlimited", "18446744073709551616"] {
            let error = given.parse::<Limit>().unwrap_err();
            assert_eq!(error.given, given);
        }
        assert_eq!(
            "many".parse::<Limit>().unwrap_err().to_string(),
            "\"many\" is not a limit: expected a whole number below 2^64 or `unlimited`"
        );
    }

    #[test]
    fn a_limit_prints_as_it_is_typed() {
        for text in ["0", "42", "unlimited"] {
            assert_eq!(text.parse::<Limit>().unwrap().to_string(), text);
        }
    }

    #[test]
    fn the_largest_number_means_no_limit_to_the_lower_crates() {
        assert_eq!(Limit::Unlimited.get(), u64::MAX);
        assert_eq!(Limit::AtMost(7).get(), 7);
        assert_eq!(Limit::of(7), Limit::AtMost(7));
        assert_eq!(Limit::of(u64::MAX), Limit::Unlimited);
    }
}
