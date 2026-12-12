//! How a run ended, whichever engine ran it.

use lambda_reduce::Outcome;

/// How a run ended.
///
/// The stepper and the machine end in one of the two ways `lambda-reduce`
/// has an [`Outcome`] for. The specification, which is run within bounds
/// here, has a third: the term can grow out of them. In every case the run
/// has arrived at a term, and that term can be written.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ending {
    /// The engine has nothing left to do.
    Finished,
    /// The fuel was used up with work left.
    OutOfFuel,
    /// The specification stopped with work left: its next term is larger
    /// than the terms it is run on.
    Outgrown {
        /// The number of nodes of the term the next beta-step leads to.
        nodes: u64,
        /// The most nodes of a term the specification is run on.
        limit: u64,
    },
}

impl Ending {
    /// The stable, machine-readable name of the ending: `finished`,
    /// `out-of-fuel`, `outgrown`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Finished => "finished",
            Self::OutOfFuel => "out-of-fuel",
            Self::Outgrown { .. } => "outgrown",
        }
    }

    /// Why the run stopped, where the name of the ending does not say it
    /// all: what the term grew to and what the bound is.
    #[must_use]
    pub fn reason(self) -> Option<String> {
        match self {
            Self::Finished | Self::OutOfFuel => None,
            Self::Outgrown { nodes, limit } => Some(format!(
                "the next term has {nodes} nodes, and the specification is run on at most {limit}"
            )),
        }
    }

    /// What the user is told about a run that took `beta_steps` beta-steps
    /// and did not finish, or `None` for one that did. `reached` says
    /// where the term the run had reached is to be found: `the term
    /// written is the one it had reached`.
    #[must_use]
    pub fn note(self, beta_steps: u64, reached: &str) -> Option<String> {
        match self {
            Self::Finished => None,
            Self::OutOfFuel => Some(format!(
                "out of fuel after {beta_steps} beta-steps: the reduction is not finished, \
                 and {reached}; --fuel sets the limit"
            )),
            Self::Outgrown { nodes, limit } => Some(format!(
                "the specification stopped after {beta_steps} beta-steps: the next term has \
                 {nodes} nodes, and it is run on at most {limit}; the reduction is not \
                 finished, and {reached}"
            )),
        }
    }
}

impl From<Outcome> for Ending {
    fn from(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Finished => Self::Finished,
            Outcome::OutOfFuel => Self::OutOfFuel,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ending_has_a_name_of_its_own() {
        assert_eq!(Ending::Finished.name(), "finished");
        assert_eq!(Ending::OutOfFuel.name(), "out-of-fuel");
        assert_eq!(Ending::Outgrown { nodes: 2_500, limit: 2_000 }.name(), "outgrown");
        assert_eq!(Ending::from(Outcome::Finished), Ending::Finished);
        assert_eq!(Ending::from(Outcome::OutOfFuel), Ending::OutOfFuel);
    }

    #[test]
    fn only_an_ending_that_has_a_bound_of_its_own_gives_a_reason() {
        assert_eq!(Ending::Finished.reason(), None);
        assert_eq!(Ending::OutOfFuel.reason(), None);
        assert_eq!(
            Ending::Outgrown { nodes: 2_500, limit: 2_000 }.reason().unwrap(),
            "the next term has 2500 nodes, and the specification is run on at most 2000"
        );
    }

    #[test]
    fn a_run_that_did_not_finish_is_noted_with_what_stood_in_the_way_and_the_limit() {
        let reached = "the term written is the one it had reached";
        assert_eq!(Ending::Finished.note(7, reached), None);
        assert_eq!(
            Ending::OutOfFuel.note(7, reached).unwrap(),
            "out of fuel after 7 beta-steps: the reduction is not finished, and the term \
             written is the one it had reached; --fuel sets the limit"
        );
        let outgrown = Ending::Outgrown { nodes: 2_500, limit: 2_000 };
        assert_eq!(
            outgrown.note(3, "the last frame is the term it had reached").unwrap(),
            "the specification stopped after 3 beta-steps: the next term has 2500 nodes, and \
             it is run on at most 2000; the reduction is not finished, and the last frame is \
             the term it had reached"
        );
    }
}
