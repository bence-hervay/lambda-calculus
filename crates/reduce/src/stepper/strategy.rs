//! The orders in which redexes can be contracted.

use lambda_term::option::named_option;
use lambda_term::{Node, TermId, TermSet, TermStore};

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

named_option! {
    Strategy: "strategy" {
        NormalOrder => "normal-order",
        ApplicativeOrder => "applicative-order",
        CallByName => "call-by-name",
        CallByValue => "call-by-value",
    }
}

impl Strategy {
    /// Whether the strategy stops only at beta-normal forms.
    #[must_use]
    pub const fn reduces_everywhere(self) -> bool {
        matches!(self, Self::NormalOrder | Self::ApplicativeOrder)
    }

    /// Whether `term` is finished as far as this strategy is concerned: it
    /// has no redex that the strategy would contract.
    ///
    /// For the two strategies that reduce everywhere that is beta-normal
    /// form. Call by name stops at weak head normal form, an abstraction or
    /// a variable applied to anything at all. Call by value stops where no
    /// redex is left outside the abstractions: at a value, or at a term
    /// that is stuck on a variable.
    ///
    /// The answer for a full strategy is read off the store. For a weak one
    /// it costs a walk over the part of the term the strategy looks at,
    /// every distinct subterm once.
    #[must_use]
    pub fn is_normal_form(self, store: &TermStore, term: TermId) -> bool {
        match self {
            Self::NormalOrder | Self::ApplicativeOrder => store.is_normal(term),
            Self::CallByName => is_weak_head_normal(store, term),
            Self::CallByValue => has_no_redex_outside_abstractions(store, term),
        }
    }
}

/// Whether the chain of functions that starts at `term` ends in a variable,
/// or is no chain at all: only the whole term may be an abstraction, since
/// one in function position is a redex.
fn is_weak_head_normal(store: &TermStore, term: TermId) -> bool {
    let mut head = term;
    loop {
        match store.node(head) {
            Node::Var(_) => return true,
            Node::Abs(_) => return head == term,
            Node::App(function, _) => head = function,
        }
    }
}

fn has_no_redex_outside_abstractions(store: &TermStore, term: TermId) -> bool {
    // A shared subterm is looked at once, or the walk would be as long as
    // the term written out as a tree.
    let mut seen = TermSet::new();
    seen.attach(store);
    let mut pending = vec![term];
    while let Some(term) = pending.pop() {
        if let Node::App(function, argument) = store.node(term) {
            if store.is_abs(function) {
                return false;
            }
            if seen.insert(term) {
                pending.push(function);
                pending.push(argument);
            }
        }
    }
    true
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
    fn every_strategy_is_read_back_from_the_name_it_prints() {
        assert_eq!(
            Strategy::NAMES,
            ["normal-order", "applicative-order", "call-by-name", "call-by-value"]
        );
        for strategy in Strategy::ALL {
            assert_eq!(strategy.to_string(), strategy.name());
            assert_eq!(strategy.name().parse(), Ok(strategy));
        }
        let error = "lazy".parse::<Strategy>().unwrap_err();
        assert_eq!(
            error.to_string(),
            "unknown strategy \"lazy\": expected normal-order, applicative-order, \
             call-by-name or call-by-value"
        );
        // Names are exact: no other case, no other spelling.
        assert!("Normal-Order".parse::<Strategy>().is_err());
        assert!("normal_order".parse::<Strategy>().is_err());
    }

    fn parse(store: &mut TermStore, source: &str) -> TermId {
        let options = lambda_syntax::named::ParseOptions {
            free_variables: &["a", "b"],
            ..Default::default()
        };
        lambda_syntax::named::parse_with(source, store, &options).unwrap_or_else(|error| {
            panic!("test term does not parse:\n{}", error.render(source));
        })
    }

    #[test]
    fn each_strategy_has_its_own_notion_of_finished() {
        // Whether the term is finished for normal order, applicative order,
        // call by name and call by value, in the order of `ALL`.
        let cases = [
            ("a", [true, true, true, true]),
            ("λx. x", [true, true, true, true]),
            ("a (λx. x) b", [true, true, true, true]),
            // A redex under a binder is only seen by the full strategies.
            ("λz. (λi. i) z", [false, false, true, true]),
            ("a (λz. (λi. i) z)", [false, false, true, true]),
            // One in an argument of a variable also by call by value.
            ("a ((λi. i) b)", [false, false, true, false]),
            ("a b ((λi. i) b) a", [false, false, true, false]),
            // The head redex by everyone.
            ("(λi. i) a", [false, false, false, false]),
            ("(λi. i) a b b", [false, false, false, false]),
            ("(λx. a) ((λw. w w) (λw. w w))", [false, false, false, false]),
        ];
        for (source, expected) in cases {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let finished = Strategy::ALL.map(|strategy| strategy.is_normal_form(&store, term));
            assert_eq!(finished, expected, "{source}");
        }
    }

    #[test]
    fn a_term_is_finished_exactly_when_the_stepper_has_no_step_to_take() {
        use crate::stepper::Stepper;

        let sources = [
            "(λx. x x) ((λi. i) (λi. i)) ((λi. i) a)",
            "λy z. z ((λi. i) y) ((λi. i) (λi. i) z)",
            "a (λz. z ((λi. i) a)) ((λi. i) b)",
            "(λx. λy. y x) ((λi. i) a) (λz. z (λi. i) b)",
            "(λf. f (f a)) (λx. (λi. i) x b)",
        ];
        for source in sources {
            for strategy in Strategy::ALL {
                let mut store = TermStore::new();
                let mut term = parse(&mut store, source);
                let mut stepper = Stepper::new(strategy);
                // Every term on the way, and the one the strategy ends at.
                loop {
                    let step = stepper.step(&mut store, term).unwrap();
                    assert_eq!(
                        strategy.is_normal_form(&store, term),
                        step.is_none(),
                        "{strategy} on {source}"
                    );
                    let Some(step) = step else { break };
                    term = step.term;
                }
            }
        }
    }

    #[test]
    fn a_shared_subterm_is_looked_at_once() {
        // 2^200 nodes as a tree, two hundred as a graph, stuck on `a`.
        let mut store = TermStore::new();
        let mut term = parse(&mut store, "a");
        for _ in 0..200 {
            term = store.app(term, term);
        }
        for strategy in Strategy::ALL {
            assert!(strategy.is_normal_form(&store, term), "{strategy}");
        }
        let identity = parse(&mut store, "λi. i");
        let redex = store.app(identity, term);
        let around = store.app(term, redex);
        assert!(!Strategy::CallByValue.is_normal_form(&store, around));
        assert!(Strategy::CallByName.is_normal_form(&store, around));
    }

    #[test]
    fn the_weak_strategies_are_the_ones_that_do_not_reduce_everywhere() {
        assert!(Strategy::NormalOrder.reduces_everywhere());
        assert!(Strategy::ApplicativeOrder.reduces_everywhere());
        assert!(!Strategy::CallByName.reduces_everywhere());
        assert!(!Strategy::CallByValue.reduces_everywhere());
    }
}
