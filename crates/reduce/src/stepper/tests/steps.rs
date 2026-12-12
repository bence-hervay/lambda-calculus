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
        let step = Stepper::new(strategy).step(&mut store, term);
        assert_eq!(
            step,
            Some(Step { term: copied, redex: term, contractum: copied, occurrences: 2 }),
            "{strategy:?}"
        );
    }

    // Argument first: the redex is `I I`, and the term around it stays.
    let reduced_argument = parse(&mut store, &format!("(λx. x x) {IDENTITY}"));
    for strategy in [Strategy::ApplicativeOrder, Strategy::CallByValue] {
        let step = Stepper::new(strategy).step(&mut store, term);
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
    let step = Stepper::new(Strategy::NormalOrder).step(&mut store, term);
    assert_eq!(step, Some(Step { term: result, redex: term, contractum: result, occurrences: 0 }));
}

#[test]
fn a_step_inside_a_term_rebuilds_the_term_around_the_contractum() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("λz. z ({IDENTITY} (a z)) b"));
    let redex = parse_under(&mut store, &format!("{IDENTITY} (a z)"), &["z"]);
    let contractum = parse_under(&mut store, "a z", &["z"]);
    let after = parse(&mut store, "λz. z (a z) b");
    let step = Stepper::new(Strategy::NormalOrder).step(&mut store, term);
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
        let step = Stepper::new(strategy).step(&mut store, term);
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
        assert_eq!(Stepper::new(strategy).step(&mut store, normal), None, "{strategy:?}");
    }
    for strategy in [Strategy::NormalOrder, Strategy::ApplicativeOrder] {
        assert!(Stepper::new(strategy).step(&mut store, under_binder).is_some());
        assert!(Stepper::new(strategy).step(&mut store, in_argument).is_some());
    }
    for strategy in [Strategy::CallByName, Strategy::CallByValue] {
        assert_eq!(Stepper::new(strategy).step(&mut store, under_binder), None);
    }
    assert_eq!(Stepper::new(Strategy::CallByName).step(&mut store, in_argument), None);
    assert!(Stepper::new(Strategy::CallByValue).step(&mut store, in_argument).is_some());
}
