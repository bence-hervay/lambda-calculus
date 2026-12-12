use super::*;

#[test]
fn a_stepper_remembers_its_strategy() {
    for strategy in Strategy::ALL {
        assert_eq!(Stepper::new(strategy).strategy(), strategy);
    }
}

#[test]
fn a_step_reports_the_redex_its_contractum_and_the_copies_made() {
    let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let argument = parse(&mut store, &format!("{IDENTITY} {IDENTITY}"));
    let identity = parse(&mut store, IDENTITY);

    // Outermost first: the whole term is the redex, and the argument is
    // copied to both occurrences of x.
    let copied = parse(&mut store, &format!("{IDENTITY} {IDENTITY} ({IDENTITY} {IDENTITY})"));
    for strategy in [Strategy::NormalOrder, Strategy::CallByName] {
        let step = Stepper::new(strategy).step(&mut store, term).unwrap();
        assert_eq!(
            step,
            Some(Step { term: copied, redex: term, contractum: copied, occurrences: 2 }),
            "{strategy:?}"
        );
    }

    // Argument first: the redex is `I I`, and the term around it stays.
    let reduced_argument = parse(&mut store, &format!("(λx. x x) {IDENTITY}"));
    for strategy in [Strategy::ApplicativeOrder, Strategy::CallByValue] {
        let step = Stepper::new(strategy).step(&mut store, term).unwrap();
        assert_eq!(
            step,
            Some(Step {
                term: reduced_argument,
                redex: argument,
                contractum: identity,
                occurrences: 1,
            }),
            "{strategy:?}"
        );
    }
}

#[test]
fn a_discarded_argument_is_reported_as_zero_occurrences() {
    let source = format!("(λx. a) {OMEGA}");
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let result = parse(&mut store, "a");
    let step = Stepper::new(Strategy::NormalOrder).step(&mut store, term).unwrap();
    assert_eq!(step, Some(Step { term: result, redex: term, contractum: result, occurrences: 0 }));
}

#[test]
fn a_step_inside_a_term_rebuilds_the_term_around_the_contractum() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("λz. z ({IDENTITY} (a z)) b"));
    let redex = parse_under(&mut store, &format!("{IDENTITY} (a z)"), &["z"]);
    let contractum = parse_under(&mut store, "a z", &["z"]);
    let after = parse(&mut store, "λz. z (a z) b");
    let step = Stepper::new(Strategy::NormalOrder).step(&mut store, term).unwrap();
    assert_eq!(step, Some(Step { term: after, redex, contractum, occurrences: 1 }));
    // The term before the step is still there, untouched.
    assert_eq!(print(&store, term), "λc. c ((λd. d) (a c)) b");
}

#[test]
fn a_step_that_changes_nothing_is_still_a_step() {
    // Omega contracts to itself.
    let mut store = TermStore::new();
    let term = parse(&mut store, OMEGA);
    for strategy in Strategy::ALL {
        let step = Stepper::new(strategy).step(&mut store, term).unwrap();
        assert_eq!(
            step,
            Some(Step { term, redex: term, contractum: term, occurrences: 2 }),
            "{strategy:?}"
        );
    }
}

#[test]
fn there_is_no_step_where_the_strategy_has_no_redex() {
    let mut store = TermStore::new();
    let normal = parse(&mut store, "λf. f (λx. x) a");
    let under_binder = parse(&mut store, &format!("λz. {IDENTITY} z"));
    let in_argument = parse(&mut store, &format!("a ({IDENTITY} b)"));
    for strategy in Strategy::ALL {
        assert_eq!(Stepper::new(strategy).step(&mut store, normal).unwrap(), None, "{strategy:?}");
    }
    for strategy in [Strategy::NormalOrder, Strategy::ApplicativeOrder] {
        assert!(Stepper::new(strategy).step(&mut store, under_binder).unwrap().is_some());
        assert!(Stepper::new(strategy).step(&mut store, in_argument).unwrap().is_some());
    }
    for strategy in [Strategy::CallByName, Strategy::CallByValue] {
        assert_eq!(Stepper::new(strategy).step(&mut store, under_binder).unwrap(), None);
    }
    assert_eq!(Stepper::new(Strategy::CallByName).step(&mut store, in_argument).unwrap(), None);
    assert!(Stepper::new(Strategy::CallByValue).step(&mut store, in_argument).unwrap().is_some());
}

#[test]
fn a_step_that_cannot_renumber_its_argument_is_an_error_and_the_stepper_goes_on() {
    use lambda_term::Index;
    use lambda_term::operations::IndexOverflow;

    use crate::stepper::{StepError, StepErrorKind};

    // (λx. λy. x) v, with v at the largest index there is: v has to go
    // under λy, and there is no index left for it.
    let mut store = TermStore::new();
    let last = store.var(Index::MAX);
    let outer = store.var(Index::new(1));
    let constant = store.abs_many(2, outer);
    let redex = store.app(constant, last);
    let error = StepError {
        term: redex,
        redex,
        kind: StepErrorKind::IndexOverflow(IndexOverflow {
            index: Index::MAX,
            binders: lambda_term::Depth::new(1),
        }),
    };
    for strategy in Strategy::ALL {
        let mut stepper = Stepper::new(strategy);
        assert_eq!(stepper.step(&mut store, redex), Err(error), "{strategy}");
        // Under a binder, the whole term is reported with the redex in it.
        let around = store.abs(redex);
        if strategy.reduces_everywhere() {
            let run = stepper.reduce(&mut store, around, Fuel::UNLIMITED);
            assert_eq!(
                run.map(|reduction| reduction.outcome),
                Err(crate::Error::Step(StepError { term: around, ..error })),
                "{strategy}"
            );
        }
        // The same stepper then steps another term as if nothing happened.
        let term = parse(&mut store, &format!("{IDENTITY} ({IDENTITY} a)"));
        let reduction = stepper.reduce(&mut store, term, Fuel::UNLIMITED).unwrap();
        assert_eq!(print(&store, reduction.term()), "a", "{strategy}");
        assert_eq!(reduction.metrics.beta_steps, 2, "{strategy}");
    }
    assert_eq!(
        error.to_string(),
        "the redex cannot be contracted: free variable 2147483646 of the argument cannot be \
         moved under 1 binders: its index would pass the index limit of 2147483646"
    );
    assert!(std::error::Error::source(&error).is_some());
}
