//! What a stepper run costs.

use crate::reduction::BetaSteps;

/// Costs of a reduction performed step by step.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StepperMetrics {
    /// The number of redexes contracted.
    pub beta_steps: u64,
    /// The number of variable occurrences replaced by an argument, summed
    /// over all steps: beta-steps weighted by how often each one copied its
    /// argument. Saturates at `u64::MAX`.
    pub substitutions: u64,
    /// The number of new nodes the run added to the store: the amount of
    /// term structure that had to be built.
    ///
    /// What has to be built depends on who is looking. A run that hands out
    /// every term on the way ([`Stepper::step`](super::Stepper::step) in a
    /// loop, or [`reduce_observed`](super::Stepper::reduce_observed)) builds
    /// each of them whole, from the contracted redex up to the root. A run
    /// that is asked for its last term only builds the contracta and that
    /// one term, so it reports fewer nodes for the same beta-steps.
    pub nodes_created: u64,
}

impl BetaSteps for StepperMetrics {
    fn beta_steps(&self) -> u64 {
        self.beta_steps
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named;
    use lambda_term::{Index, TermId, TermStore};

    use super::*;
    use crate::fuel::Fuel;
    use crate::reduction::Reducer;
    use crate::stepper::{Stepper, Strategy};

    fn parse(store: &mut TermStore, source: &str) -> TermId {
        let options = named::ParseOptions { free_variables: &["p", "q"], ..Default::default() };
        named::parse_with(source, store, &options).unwrap_or_else(|error| {
            panic!("test term does not parse:\n{}", error.render(source));
        })
    }

    fn metrics(source: &str, strategy: Strategy) -> StepperMetrics {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let reduction =
            Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(1_000)).unwrap();
        assert!(reduction.is_finished(), "{source}");
        reduction.metrics
    }

    #[test]
    fn a_fresh_count_is_zero_and_the_trait_reads_the_field() {
        let fresh = StepperMetrics::default();
        assert_eq!(fresh, StepperMetrics { beta_steps: 0, substitutions: 0, nodes_created: 0 });
        let counted = StepperMetrics { beta_steps: 7, substitutions: 9, nodes_created: 3 };
        assert_eq!(BetaSteps::beta_steps(&counted), 7);
    }

    #[test]
    fn a_normal_form_costs_nothing() {
        for strategy in Strategy::ALL {
            assert_eq!(metrics("λf x. f (f x)", strategy), StepperMetrics::default());
        }
    }

    #[test]
    fn normal_order_pays_for_the_copy_it_makes() {
        // (λx. x x) (I I)
        //   → (I I) (I I)   two occurrences of x replaced; one new node, the result
        //   → I (I I)       one occurrence;                one new node, the result
        //   → I I           one occurrence;                the term already exists
        //   → I             one occurrence;                the term already exists
        assert_eq!(
            metrics("(λx. x x) ((λy. y) (λy. y))", Strategy::NormalOrder),
            StepperMetrics { beta_steps: 4, substitutions: 5, nodes_created: 2 }
        );
    }

    #[test]
    fn applicative_order_reduces_the_argument_before_it_is_copied() {
        // (λx. x x) (I I)
        //   → (λx. x x) I   one occurrence;  one new node, the result
        //   → I I           two occurrences; the term already exists
        //   → I             one occurrence;  the term already exists
        assert_eq!(
            metrics("(λx. x x) ((λy. y) (λy. y))", Strategy::ApplicativeOrder),
            StepperMetrics { beta_steps: 3, substitutions: 4, nodes_created: 1 }
        );
    }

    #[test]
    fn a_discarded_argument_is_a_step_without_substitutions() {
        // (λx. q) p → q. Nothing is replaced. One node is new all the same:
        // outside the binder q is the variable with index 0, not 1.
        assert_eq!(
            metrics("(λx. q) p", Strategy::NormalOrder),
            StepperMetrics { beta_steps: 1, substitutions: 0, nodes_created: 1 }
        );
        // (λx y. x) p q → (λy. p) q → p. Only the first step replaces an
        // occurrence. It builds three nodes: p as seen from under λy, the
        // abstraction λy. p around it, and the application of that to q.
        // The second step arrives at p as the term began with it.
        assert_eq!(
            metrics("(λx y. x) p q", Strategy::NormalOrder),
            StepperMetrics { beta_steps: 2, substitutions: 1, nodes_created: 3 }
        );
    }

    #[test]
    fn substitutions_count_every_occurrence_of_every_step() {
        // The first step replaces three occurrences of x, the second two of y.
        let counted = metrics("(λx y. p x x x y y) q q", Strategy::NormalOrder);
        assert_eq!((counted.beta_steps, counted.substitutions), (2, 5));
        // Call by value performs the same two steps here.
        let counted = metrics("(λx y. p x x x y y) q q", Strategy::CallByValue);
        assert_eq!((counted.beta_steps, counted.substitutions), (2, 5));
    }

    #[test]
    fn nodes_created_counts_what_the_run_added_to_the_store() {
        let mut store = TermStore::new();
        let term = parse(&mut store, "(λf x. f (f x)) (λf x. f (f x))");
        let mut stepper = Stepper::new(Strategy::NormalOrder);
        let before = store.len();
        let first = stepper.reduce(&mut store, term, Fuel::steps(1_000)).unwrap();
        assert_eq!(first.metrics.nodes_created, (store.len() - before) as u64);
        assert!(first.metrics.nodes_created > 0);
        // Every term of the second run exists already.
        let second = stepper.reduce(&mut store, term, Fuel::steps(1_000)).unwrap();
        assert_eq!(second.term(), first.term());
        assert_eq!(second.metrics.beta_steps, first.metrics.beta_steps);
        assert_eq!(second.metrics.substitutions, first.metrics.substitutions);
        assert_eq!(second.metrics.nodes_created, 0);
    }

    #[test]
    fn substitutions_saturate() {
        // A body with 2^70 occurrences of its variable, built by doubling.
        let mut store = TermStore::new();
        let mut body = store.var(Index::ZERO);
        for _ in 0..70 {
            body = store.app(body, body);
        }
        let function = store.abs(body);
        let argument = parse(&mut store, "p");
        // Two such steps in a row: (λy. (λx. body) y) p.
        let variable = store.var(Index::ZERO);
        let inner = store.app(function, variable);
        let outer = store.abs(inner);
        let term = store.app(outer, argument);
        let reduction =
            Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::steps(10)).unwrap();
        assert!(reduction.is_finished());
        assert_eq!(reduction.metrics.beta_steps, 2);
        assert_eq!(reduction.metrics.substitutions, u64::MAX);
    }
}
