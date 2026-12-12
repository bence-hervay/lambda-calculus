use super::*;

#[test]
fn a_discarded_diverging_argument_decides_between_the_strategies() {
    let source = format!("(λx. a) {OMEGA}");
    // The lazy strategies never look at the argument.
    for strategy in [Strategy::NormalOrder, Strategy::CallByName] {
        assert_reduces(strategy, &source, 1, "a");
    }
    // The eager ones reduce it first, and it reduces to itself for ever.
    for strategy in [Strategy::ApplicativeOrder, Strategy::CallByValue] {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let reduction = Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(250)).unwrap();
        assert!(!reduction.is_finished(), "{strategy:?}");
        assert_eq!(reduction.metrics.beta_steps, 250, "{strategy:?}");
        assert_eq!(reduction.term(), term, "{strategy:?}: the term never changes");
        assert_eq!(reduction.finished(), None);
    }
}

#[test]
fn copying_an_unevaluated_argument_costs_normal_order_a_step() {
    let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
    // (λx. x x) (I I) → (I I) (I I) → I (I I) → I I → I
    assert_reduces(Strategy::NormalOrder, &source, 4, "λc. c");
    assert_reduces(Strategy::CallByName, &source, 4, "λc. c");
    // (λx. x x) (I I) → (λx. x x) I → I I → I
    assert_reduces(Strategy::ApplicativeOrder, &source, 3, "λc. c");
    assert_reduces(Strategy::CallByValue, &source, 3, "λc. c");
}

#[test]
fn the_full_strategies_stop_only_at_normal_forms() {
    let sources = [
        format!("λz. {IDENTITY} z"),
        format!("a ({IDENTITY} b)"),
        format!("λf. f ({IDENTITY} f) (λx. {IDENTITY} (x a))"),
        format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
    ];
    for source in &sources {
        for strategy in [Strategy::NormalOrder, Strategy::ApplicativeOrder] {
            assert!(strategy.reduces_everywhere());
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let reduction =
                Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(100)).unwrap();
            assert!(reduction.is_finished());
            assert!(store.is_normal(reduction.term()), "{strategy:?} on {source}");
        }
    }
    assert_reduces(Strategy::NormalOrder, &sources[2], 2, "λc. c c (λd. d a)");
    assert_reduces(Strategy::ApplicativeOrder, &sources[2], 2, "λc. c c (λd. d a)");
}

#[test]
fn call_by_name_stops_at_weak_head_normal_form() {
    let strategy = Strategy::CallByName;
    // An abstraction is a value, whatever its body holds.
    assert_reduces(strategy, &format!("λz. {IDENTITY} z"), 0, "λc. (λd. d) c");
    // A variable in head position ends the reduction; its arguments are
    // left alone, even when they have no normal form.
    assert_reduces(strategy, &format!("a ({IDENTITY} b)"), 0, "a ((λc. c) b)");
    assert_reduces(strategy, &format!("a {OMEGA}"), 0, "a ((λc. c c) (λc. c c))");
    // Arguments are substituted unevaluated …
    assert_reduces(
        strategy,
        &format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
        1,
        "λc. (λd. d) ((λd. d) a)",
    );
    // … and stay unevaluated when the head turns out to be a variable.
    assert_reduces(strategy, &format!("{IDENTITY} a ({IDENTITY} b)"), 1, "a ((λc. c) b)");
    // Only the head is reduced, as often as it takes.
    assert_reduces(strategy, &format!("{IDENTITY} {IDENTITY} {IDENTITY} a"), 3, "a");
}

#[test]
fn call_by_value_evaluates_arguments_but_never_enters_an_abstraction() {
    let strategy = Strategy::CallByValue;
    assert_reduces(strategy, &format!("λz. {IDENTITY} z"), 0, "λc. (λd. d) c");
    // The argument is evaluated before it is passed; the body the
    // function returns is not touched.
    assert_reduces(strategy, &format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"), 2, "λc. (λd. d) a");
    // An abstraction passed as an argument is passed as it is.
    assert_reduces(strategy, &format!("{IDENTITY} (λz. {IDENTITY} z)"), 1, "λc. (λd. d) c");
    // The arguments of a variable are evaluated as well: the result has
    // no redex outside abstractions.
    assert_reduces(
        strategy,
        &format!("a ({IDENTITY} b) (λz. {IDENTITY} z)"),
        1,
        "a b (λc. (λd. d) c)",
    );
    // A redex whose argument is stuck on a variable is contracted all
    // the same, once the argument has nothing left to do.
    assert_reduces(strategy, &format!("(λx. x x) (a ({IDENTITY} b))"), 2, "a b (a b)");
}

#[test]
fn call_by_value_goes_left_to_right() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{IDENTITY} a ({IDENTITY} b) ({IDENTITY} a)"));
    let mut contracted = Vec::new();
    let reduction = Stepper::new(Strategy::CallByValue)
        .reduce_observed(&mut store, term, Fuel::steps(10), |store, step| {
            contracted.push(print(store, step.redex));
        })
        .unwrap();
    assert_eq!(contracted, ["(λc. c) a", "(λc. c) b", "(λc. c) a"]);
    assert_eq!(print(&store, reduction.term()), "a b a");
}

#[test]
fn what_a_weak_strategy_returns_is_its_notion_of_a_value() {
    let sources = [
        format!("{IDENTITY} (λz. {IDENTITY} z) a"),
        format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
        format!("(λf. f ({IDENTITY} a)) (λy. λz. {IDENTITY} y)"),
        format!("a ({IDENTITY} b) ({IDENTITY} {IDENTITY})"),
        format!("(λx. x ({IDENTITY} x)) a"),
        format!("(λx. x x) ({IDENTITY} {IDENTITY}) ({IDENTITY} a) b"),
    ];
    let mut strictly_weak = 0;
    for source in &sources {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);

        let by_name =
            Stepper::new(Strategy::CallByName).reduce(&mut store, term, Fuel::steps(100)).unwrap();
        assert!(by_name.is_finished(), "{source}");
        assert!(Strategy::CallByName.is_normal_form(&store, by_name.term()), "{source}");

        let by_value =
            Stepper::new(Strategy::CallByValue).reduce(&mut store, term, Fuel::steps(100)).unwrap();
        assert!(by_value.is_finished(), "{source}");
        assert!(Strategy::CallByValue.is_normal_form(&store, by_value.term()), "{source}");
        // Every such term is also in weak head normal form.
        assert!(Strategy::CallByName.is_normal_form(&store, by_value.term()), "{source}");

        // Neither result need be normal, but both normalise to what the
        // term normalises to.
        let normal =
            Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::steps(100)).unwrap();
        for weak in [by_name, by_value] {
            strictly_weak += usize::from(store.has_redex(weak.term()));
            let finished = Stepper::new(Strategy::NormalOrder)
                .reduce(&mut store, weak.term(), Fuel::steps(100))
                .unwrap();
            assert_eq!(finished.finished(), normal.finished(), "{source}");
        }
    }
    assert!(strictly_weak >= 4, "the examples must show results that are not normal");
}
