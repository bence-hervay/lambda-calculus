//! Marks: facts about a case that a test of a strategy must know.

use std::fmt;

/// A fact about a case that its expectation does not say: which strategy
/// cannot be asked to confirm it.
///
/// A file writes a mark as `beyond` and the name of a strategy, as
/// lambda-reduce names its strategies. A mark is a claim about the data
/// like the expectation itself: the tests of the engines hold the cases to
/// it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Mark {
    /// `beyond normal-order`: normal order reaches the normal form only
    /// after more steps than a test can spend, so another strategy has to
    /// confirm it.
    BeyondNormalOrder,
    /// `beyond applicative-order`: applicative order never reaches the
    /// normal form, because it reduces a part that normal order drops and
    /// that has no normal form.
    BeyondApplicativeOrder,
}

impl Mark {
    /// Every mark.
    pub const ALL: [Self; 2] = [Self::BeyondNormalOrder, Self::BeyondApplicativeOrder];

    /// The name of the strategy the mark is about, as it follows `beyond`
    /// in a file: `normal-order`.
    #[must_use]
    pub const fn strategy(self) -> &'static str {
        match self {
            Self::BeyondNormalOrder => "normal-order",
            Self::BeyondApplicativeOrder => "applicative-order",
        }
    }

    /// The mark that `beyond` followed by the name of `strategy` makes, if
    /// there is one.
    #[must_use]
    pub fn beyond(strategy: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mark| mark.strategy() == strategy)
    }
}

/// The mark as a file writes it: `beyond normal-order`.
impl fmt::Display for Mark {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "beyond {}", self.strategy())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mark_is_read_back_from_the_strategy_it_names() {
        for mark in Mark::ALL {
            assert_eq!(Mark::beyond(mark.strategy()), Some(mark));
            assert_eq!(mark.to_string(), format!("beyond {}", mark.strategy()));
        }
        for unknown in ["", "normal order", "Normal-order", "call-by-name"] {
            assert_eq!(Mark::beyond(unknown), None, "{unknown:?}");
        }
    }
}
