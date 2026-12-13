//! What a machine cannot hold.

use std::fmt;

use lambda_term::Depth;

use super::node_limit::TooManyNodes;

/// A limit of the machine that a term reached.
///
/// The first two limits come from the 29 bits in which the machine keeps a
/// binder's number or an instruction's position beside a tag; the third is
/// the caller's, on what writing the state out may build. They are limits
/// that valid input can reach, so they are reported, not panicked over: the
/// first by a single variable with a large enough index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MachineError {
    /// The term stands under more binders than the machine numbers, or
    /// reading its normal form back led under more.
    TooManyBinders {
        /// The binders outside the term that its free variables refer to:
        /// its free depth.
        free: Depth,
        /// The binders the machine was under while reading back when it
        /// would have had to enter one more. Zero when the term was refused
        /// before anything ran.
        entered: Depth,
        /// The number of binders the machine can number, the two kinds
        /// together.
        limit: Depth,
    },
    /// The term compiles to more instructions than the machine can address.
    ProgramTooLarge {
        /// The number of instructions the term needs: one for every
        /// distinct subterm and one more for every closed application that
        /// is shared.
        instructions: u64,
        /// The number of instructions a program may have.
        limit: u32,
    },
    /// Writing the state out as a term would build more nodes than the
    /// caller allowed.
    TooManyNodes(TooManyNodes),
}

impl fmt::Display for MachineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooManyBinders { free, entered, limit } if free.get() > limit.get() => {
                debug_assert_eq!(entered, Depth::ZERO, "nothing runs on such a term");
                write!(
                    formatter,
                    "the free variables of the term refer to {} binders, more than the {} the \
                     machine numbers",
                    free.get(),
                    limit.get()
                )
            }
            Self::TooManyBinders { free, entered, limit } => write!(
                formatter,
                "the normal form is more than {} binders deep under the {} that the free \
                 variables of the term refer to, and the machine numbers {} binders in all",
                entered.get(),
                free.get(),
                limit.get()
            ),
            Self::ProgramTooLarge { instructions, limit } => write!(
                formatter,
                "the term compiles to {instructions} instructions, more than the {limit} a \
                 program of the machine may have"
            ),
            Self::TooManyNodes(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for MachineError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_message_states_what_was_asked_for_and_what_the_limit_is() {
        let refused = MachineError::TooManyBinders {
            free: Depth::new(700),
            entered: Depth::ZERO,
            limit: Depth::new(512),
        };
        assert_eq!(
            refused.to_string(),
            "the free variables of the term refer to 700 binders, more than the 512 the machine \
             numbers"
        );
        let reached = MachineError::TooManyBinders {
            free: Depth::new(12),
            entered: Depth::new(500),
            limit: Depth::new(512),
        };
        assert_eq!(
            reached.to_string(),
            "the normal form is more than 500 binders deep under the 12 that the free variables \
             of the term refer to, and the machine numbers 512 binders in all"
        );
        let large = MachineError::ProgramTooLarge { instructions: 9, limit: 8 };
        assert_eq!(
            large.to_string(),
            "the term compiles to 9 instructions, more than the 8 a program of the machine may \
             have"
        );
    }

    #[test]
    fn it_is_an_error_like_any_other() {
        let error: Box<dyn std::error::Error + Send + Sync> =
            Box::new(MachineError::ProgramTooLarge { instructions: 9, limit: 8 });
        assert!(error.source().is_none());
    }
}
