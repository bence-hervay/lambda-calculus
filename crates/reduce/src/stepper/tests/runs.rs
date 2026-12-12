use super::*;

#[test]
fn zero_fuel_performs_no_step() {
    let mut store = TermStore::new();
    let reducible = parse(&mut store, &format!("{IDENTITY} a"));
    let normal = parse(&mut store, "λx. x a");
    for strategy in Strategy::ALL {
        let mut stepper = Stepper::new(strategy);
        let stopped = stepper.reduce(&mut store, reducible, Fuel::steps(0));
        assert_eq!(stopped.outcome, Outcome::OutOfFuel, "{strategy:?}");
        assert_eq!(stopped.term, reducible);
        assert_eq!(stopped.metrics, StepperMetrics::default());
        // A term with nothing to do is finished, fuel or no fuel.
        let finished = stepper.reduce(&mut store, normal, Fuel::steps(0));
        assert_eq!(finished.finished(), Some(normal), "{strategy:?}");
    }
}

#[test]
fn fuel_for_exactly_the_steps_needed_is_enough() {
    let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
    let (exact, result) = reduce(&source, Strategy::NormalOrder, 4);
    assert_eq!(exact.outcome, Outcome::Finished);
    assert_eq!(exact.metrics.beta_steps, 4);
    assert_eq!(result, "λc. c");

    let (short, result) = reduce(&source, Strategy::NormalOrder, 3);
    assert_eq!(short.outcome, Outcome::OutOfFuel);
    assert_eq!(short.metrics.beta_steps, 3);
    assert_eq!(result, "(λc. c) (λc. c)", "the term as it stood when the fuel ran out");
}

#[test]
fn every_amount_of_fuel_buys_exactly_that_many_steps() {
    let source = format!("(λx. x x x) ({IDENTITY} {IDENTITY} {IDENTITY})");
    for strategy in Strategy::ALL {
        let (whole, _) = reduce(&source, strategy, 1_000);
        assert_eq!(whole.outcome, Outcome::Finished);
        let needed = whole.metrics.beta_steps;
        assert!(needed >= 5, "{strategy:?} needs {needed} steps");
        for fuel in 0..needed {
            let (part, _) = reduce(&source, strategy, fuel);
            assert_eq!(part.outcome, Outcome::OutOfFuel, "{strategy:?} with {fuel}");
            assert_eq!(part.metrics.beta_steps, fuel, "{strategy:?} with {fuel}");
        }
        let (exact, _) = reduce(&source, strategy, needed);
        assert_eq!(exact.outcome, Outcome::Finished, "{strategy:?}");
    }
}

#[test]
fn a_run_can_be_continued_from_where_the_fuel_ran_out() {
    let source = format!("(λx. x x x) ({IDENTITY} {IDENTITY} {IDENTITY})");
    for strategy in Strategy::ALL {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let mut stepper = Stepper::new(strategy);
        let whole = stepper.reduce(&mut store, term, Fuel::steps(1_000));

        let mut current = term;
        let mut steps = 0;
        loop {
            let part = stepper.reduce(&mut store, current, Fuel::steps(2));
            steps += part.metrics.beta_steps;
            current = part.term;
            if part.outcome == Outcome::Finished {
                break;
            }
            assert_eq!(part.metrics.beta_steps, 2);
        }
        assert_eq!(current, whole.term, "{strategy:?}");
        assert_eq!(steps, whole.metrics.beta_steps, "{strategy:?}");
    }
}

#[test]
fn the_observer_sees_every_intermediate_term_in_order() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("(λx. x x) ({IDENTITY} {IDENTITY})"));
    let mut seen = Vec::new();
    let reduction = Stepper::new(Strategy::NormalOrder).reduce_observed(
        &mut store,
        term,
        Fuel::steps(100),
        |store, step| seen.push((print(store, step.redex), print(store, step.term))),
    );
    let expected = [
        ("(λc. c c) ((λc. c) (λc. c))", "(λc. c) (λc. c) ((λc. c) (λc. c))"),
        ("(λc. c) (λc. c)", "(λc. c) ((λc. c) (λc. c))"),
        ("(λc. c) ((λc. c) (λc. c))", "(λc. c) (λc. c)"),
        ("(λc. c) (λc. c)", "λc. c"),
    ];
    let seen: Vec<(&str, &str)> =
        seen.iter().map(|(redex, term)| (redex.as_str(), term.as_str())).collect();
    assert_eq!(seen, expected);
    assert_eq!(reduction.metrics.beta_steps, 4);
}

#[test]
fn observed_steps_chain_from_the_term_to_the_result() {
    let source = format!("(λf. f (f a)) (λy. {IDENTITY} y b) ({IDENTITY} b)");
    for strategy in Strategy::ALL {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let mut steps: Vec<Step> = Vec::new();
        let reduction = Stepper::new(strategy).reduce_observed(
            &mut store,
            term,
            Fuel::steps(100),
            |store, step| {
                assert!(store.is_redex(step.redex), "every step contracts a redex");
                steps.push(*step);
            },
        );
        assert_eq!(reduction.outcome, Outcome::Finished, "{strategy:?}");
        assert_eq!(steps.len() as u64, reduction.metrics.beta_steps);
        assert_eq!(steps.last().map(|step| step.term), Some(reduction.term));
        let occurrences: u64 = steps.iter().map(|step| step.occurrences).sum();
        assert_eq!(occurrences, reduction.metrics.substitutions);

        // Replaying the run one step at a time gives the same steps.
        let mut stepper = Stepper::new(strategy);
        let mut current = term;
        for step in &steps {
            assert_eq!(stepper.step(&mut store, current), Some(*step), "{strategy:?}");
            current = step.term;
        }
        assert_eq!(stepper.step(&mut store, current), None);
    }
}

#[test]
fn the_observer_is_not_called_when_nothing_happens() {
    let mut store = TermStore::new();
    let normal = parse(&mut store, "λx. x a");
    let reducible = parse(&mut store, &format!("{IDENTITY} a"));
    let mut calls = 0;
    let mut stepper = Stepper::new(Strategy::NormalOrder);
    stepper.reduce_observed(&mut store, normal, Fuel::steps(10), |_, _| calls += 1);
    stepper.reduce_observed(&mut store, reducible, Fuel::steps(0), |_, _| calls += 1);
    assert_eq!(calls, 0);
}

#[test]
fn reducing_through_the_trait_is_reducing_unobserved() {
    let source = format!("(λx. x x) ({IDENTITY} {IDENTITY}) ({IDENTITY} a)");
    for strategy in Strategy::ALL {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let through_trait =
            Reducer::reduce(&mut Stepper::new(strategy), &mut store, term, Fuel::steps(3));
        let direct =
            Stepper::new(strategy).reduce_observed(&mut store, term, Fuel::steps(3), |_, _| {});
        assert_eq!(through_trait.term, direct.term);
        assert_eq!(through_trait.outcome, direct.outcome);
        assert_eq!(through_trait.metrics.beta_steps, direct.metrics.beta_steps);
        assert_eq!(through_trait.metrics.substitutions, direct.metrics.substitutions);
    }
}

#[test]
fn a_stepper_serves_one_term_after_another() {
    let first = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
    let second = format!("a ({IDENTITY} b) (λz. {IDENTITY} z)");
    for strategy in Strategy::ALL {
        let mut store = TermStore::new();
        let terms = [parse(&mut store, &first), parse(&mut store, &second)];
        let fresh: Vec<_> = terms
            .iter()
            .map(|&term| Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(100)))
            .collect();
        let mut reused = Stepper::new(strategy);
        for _ in 0..2 {
            for (term, fresh) in terms.iter().zip(&fresh) {
                let again = reused.reduce(&mut store, *term, Fuel::steps(100));
                assert_eq!(again.term, fresh.term, "{strategy:?}");
                assert_eq!(again.metrics.beta_steps, fresh.metrics.beta_steps);
            }
        }
    }
}

#[test]
fn a_stepper_may_move_from_one_store_to_another() {
    // Handles mean different terms in different stores. In the first
    // store the third node is the normal term `b a`; in the second it is
    // the redex `I b`. What a stepper learned about the one must not be
    // held against the other.
    for strategy in Strategy::ALL {
        let mut stepper = Stepper::new(strategy);

        let mut first = TermStore::new();
        let stuck = parse(&mut first, "b a");
        assert_eq!(stepper.reduce(&mut first, stuck, Fuel::steps(10)).finished(), Some(stuck));

        let mut second = TermStore::new();
        let redex = parse(&mut second, &format!("{IDENTITY} b"));
        assert_eq!(stuck, redex, "the two terms have the same handle, each in its store");
        let reduction = stepper.reduce(&mut second, redex, Fuel::steps(10));
        assert_eq!(reduction.outcome, Outcome::Finished, "{strategy:?}");
        assert_eq!(reduction.metrics.beta_steps, 1, "{strategy:?}");
        assert_eq!(print(&second, reduction.term), "b", "{strategy:?}");

        // The same through single steps.
        let mut stepper = Stepper::new(strategy);
        assert_eq!(stepper.step(&mut first, stuck), None);
        assert!(stepper.step(&mut second, redex).is_some(), "{strategy:?}");
    }
}
