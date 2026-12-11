//! The orders in which redexes can be contracted.

/// Which redex a [`Stepper`](super::Stepper) contracts next.
///
/// The strategies differ in whether they finish at all and in how many steps
/// they take, never in the result: by the Church–Rosser theorem, two
/// strategies that both reach a normal form reach the same one.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Strategy {
    /// The leftmost outermost redex first. Reduces everywhere, including
    /// under binders, and reaches the normal form whenever one exists.
    NormalOrder,
    /// The leftmost innermost redex first: arguments are normalised before
    /// they are substituted. Reduces everywhere, but can loop on a term that
    /// has a normal form, because it also normalises arguments that would be
    /// discarded.
    ApplicativeOrder,
    /// The redex at the head only, with the argument left unevaluated. Stops
    /// at weak head normal form: never reduces under a binder or inside an
    /// argument.
    CallByName,
    /// Like the evaluation order of a strict functional language: function
    /// and argument are evaluated, left to right, before the redex itself.
    /// Never reduces under a binder.
    CallByValue,
}

impl Strategy {
    /// Every strategy, for tests and tools that sweep over them.
    pub const ALL: [Self; 4] =
        [Self::NormalOrder, Self::ApplicativeOrder, Self::CallByName, Self::CallByValue];

    /// Whether the strategy stops only at beta-normal forms.
    #[must_use]
    pub const fn reduces_everywhere(self) -> bool {
        matches!(self, Self::NormalOrder | Self::ApplicativeOrder)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn all_lists_every_strategy_once() {
        let distinct: HashSet<Strategy> = Strategy::ALL.into_iter().collect();
        assert_eq!(distinct.len(), Strategy::ALL.len());
        for strategy in Strategy::ALL {
            // A new variant that is missing from `ALL` breaks this match first.
            match strategy {
                Strategy::NormalOrder
                | Strategy::ApplicativeOrder
                | Strategy::CallByName
                | Strategy::CallByValue => {}
            }
        }
    }

    #[test]
    fn the_weak_strategies_are_the_ones_that_do_not_reduce_everywhere() {
        assert!(Strategy::NormalOrder.reduces_everywhere());
        assert!(Strategy::ApplicativeOrder.reduces_everywhere());
        assert!(!Strategy::CallByName.reduces_everywhere());
        assert!(!Strategy::CallByValue.reduces_everywhere());
    }
}
