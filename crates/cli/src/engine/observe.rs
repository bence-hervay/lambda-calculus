//! Looking at a reduction while it runs.

use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;

use lambda_term::{TermId, TermStore};

use crate::error::Error;

/// How many beta-steps lie between two looks at a reduction.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Interval(NonZeroU64);

impl Interval {
    /// A look after every beta-step.
    pub const EVERY_STEP: Self = Self(NonZeroU64::MIN);

    /// A look after every `beta_steps` beta-steps, or `None` for zero.
    #[must_use]
    pub const fn new(beta_steps: u64) -> Option<Self> {
        match NonZeroU64::new(beta_steps) {
            Some(beta_steps) => Some(Self(beta_steps)),
            None => None,
        }
    }

    /// The number of beta-steps.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for Interval {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Text that is not a number of beta-steps of at least one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InvalidInterval {
    /// What was given.
    pub given: String,
}

impl fmt::Display for InvalidInterval {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} is not a number of beta-steps of at least 1", self.given)
    }
}

impl std::error::Error for InvalidInterval {}

impl FromStr for Interval {
    type Err = InvalidInterval;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
        digits
            .then(|| text.parse().ok().and_then(Self::new))
            .flatten()
            .ok_or_else(|| InvalidInterval { given: text.to_owned() })
    }
}

/// One look at a reduction: the term it has reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Observation {
    /// The beta-steps performed so far.
    pub beta_steps: u64,
    /// The term the reduction has reached: a real term in the store, which
    /// can be printed, measured and drawn like any other.
    pub term: TermId,
    /// The redex whose contraction led here, a subterm of the term of the
    /// look before: known when the engine contracts one redex of the term
    /// at a time and exactly one beta-step lies between the two looks.
    pub redex: Option<TermId>,
}

/// Whoever looks at a reduction while it runs: a trace that prints every
/// term, or a list of frames to draw.
pub trait Observer {
    /// Called with the term the reduction starts from, then with the term
    /// reached after every [`Interval`], and at last with the term the
    /// reduction ends at, unless that was the term of the call before.
    ///
    /// # Errors
    ///
    /// An error ends the reduction and is returned from it.
    fn observe(&mut self, store: &TermStore, observation: &Observation) -> Result<(), Error>;
}

impl<Function> Observer for Function
where
    Function: FnMut(&TermStore, &Observation) -> Result<(), Error>,
{
    fn observe(&mut self, store: &TermStore, observation: &Observation) -> Result<(), Error> {
        self(store, observation)
    }
}

/// An observer and how often it looks.
pub struct Watch<'observer> {
    /// The beta-steps between two looks.
    pub every: Interval,
    /// Who looks.
    pub observer: &'observer mut dyn Observer,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interval_is_a_whole_number_of_at_least_one() {
        assert_eq!("1".parse(), Ok(Interval::EVERY_STEP));
        assert_eq!("250".parse::<Interval>().map(Interval::get), Ok(250));
        assert_eq!(Interval::new(0), None);
        assert_eq!(Interval::new(7).map(|interval| interval.to_string()), Some("7".to_owned()));
        for given in ["0", "", "-1", "+1", "1.5", "many", "18446744073709551616"] {
            let error = given.parse::<Interval>().unwrap_err();
            assert_eq!(error.given, given);
        }
        assert_eq!(
            "0".parse::<Interval>().unwrap_err().to_string(),
            "\"0\" is not a number of beta-steps of at least 1"
        );
    }
}
