//! Every engine on every case of the hand-written suites of the corpus,
//! the collections in `corpus/reductions`.
//!
//! The expectations were written down by hand and are independent of every
//! engine tested here except the specification, which was used to check
//! them (see `corpus/README.md`).
//!
//! For a case with a normal form:
//!
//! * the specification, when the term is small enough for it, arrives at
//!   the expected form;
//! * normal order arrives at it too, in as many steps as the specification,
//!   unless the case is marked `beyond normal-order`: then applicative order
//!   must arrive at it instead;
//! * applicative order arrives at it whenever it finishes, and never
//!   finishes a case marked `beyond applicative-order`;
//! * call by name finishes, its steps being the first of normal order's,
//!   and normal order carries on from its result to the expected form in
//!   exactly the remaining steps;
//! * what call by value returns, when it finishes, normalises to the
//!   expected form;
//! * the machine returns the expected form under every configuration, in
//!   no more beta-steps than normal order, and in no more with closed
//!   subterms shared than without.
//!
//! For a case that diverges, every engine runs out of fuel and is left
//! holding a term that is well scoped and can still be reduced, and the
//! case has no marks: a mark speaks of a normal form.

mod support;

use lambda_corpus::{Case, Expectation, Mark, Origin, SUITES, Suite};
use lambda_reduce::{
    Fuel, MachineOptions, Outcome, Reducer, Reduction, Stepper, StepperMetrics, Strategy,
};
use lambda_term::{TermId, TermStore};
use support::describe::describe;
use support::machines::{self, MACHINE_OPTIONS};
use support::specification::{self, Limits};

/// What the specification is asked to do in the default run. It copies the
/// whole tree at every step, so its cost is the product of the two numbers,
/// and the cases that grow beyond this are left to
/// [`the_specification_confirms_the_largest_cases_too`].
const SPECIFICATION: Limits = Limits { steps: 1_500, nodes: 1_200 };

/// Fuel for normal order. The longest case, the factorial of four, takes
/// 3,873 steps.
const NORMAL_ORDER_FUEL: u64 = 20_000;

/// Fuel for the strategies that may diverge on a term with a normal form.
/// When they do, the term often grows with every step, so this stays small.
const EAGER_FUEL: u64 = 1_000;

/// Fuel for the machine where normal order sets no bound.
const MACHINE_FUEL: u64 = 20_000;

/// Fuel for a case that is expected to diverge.
const DIVERGENCE_FUEL: u64 = 500;

/// What a suite added up to.
#[derive(Default, Debug)]
struct Tally {
    cases: usize,
    diverging: usize,
    confirmed_by_specification: usize,
    finished_by_applicative_order: usize,
    finished_by_call_by_value: usize,
    normal_order_steps: u64,
    /// Beta-steps of the machine, by configuration, over the cases normal
    /// order finished.
    machine_steps: [u64; MACHINE_OPTIONS.len()],
    failures: Vec<String>,
}

/// One case under examination.
struct Examination<'run> {
    case: &'run Case,
    store: &'run mut TermStore,
    term: TermId,
    tally: &'run mut Tally,
}

impl Examination<'_> {
    fn fail(&mut self, engine: &str, message: &str) {
        self.tally.failures.push(format!(
            "{}: case `{}` (line {}): {engine}: {message}",
            self.case.suite(),
            self.case.name(),
            self.case.line()
        ));
    }

    fn show(&self, term: TermId) -> String {
        describe(self.store, term, self.case.free_variables())
    }

    fn step(
        &mut self,
        strategy: Strategy,
        from: TermId,
        fuel: u64,
    ) -> Reduction<StepperMetrics, TermId> {
        Stepper::new(strategy).reduce(self.store, from, Fuel::steps(fuel)).unwrap()
    }

    /// Records a failure unless `term` is the expected normal form.
    fn expect_normal_form(&mut self, engine: &str, term: TermId, expected: TermId) {
        if term != expected {
            let message = format!("arrived at {}", self.show(term));
            self.fail(engine, &message);
        }
    }

    /// Records a failure unless `term`, where a diverging run stopped, is a
    /// term the run could have carried on from.
    fn expect_unfinished_term(&mut self, engine: &str, term: TermId) {
        if self.store.free_depth(term) > self.store.free_depth(self.term) {
            self.fail(engine, "stopped at a term with more free variables than it began with");
        }
        if !self.store.has_redex(term) {
            let message = format!("stopped at the normal form {}", self.show(term));
            self.fail(engine, &message);
        }
    }

    fn normalizes_to(&mut self, expected: TermId) {
        let beyond_normal_order = self.case.marks().contains(&Mark::BeyondNormalOrder);
        let beyond_applicative_order = self.case.marks().contains(&Mark::BeyondApplicativeOrder);

        let specified = specification::normalize(self.store, self.term, SPECIFICATION);
        if let Some(verdict) = specified {
            self.tally.confirmed_by_specification += 1;
            self.expect_normal_form("specification", verdict.normal_form, expected);
        }

        // Normal order.
        let fuel = if beyond_normal_order { EAGER_FUEL } else { NORMAL_ORDER_FUEL };
        let normal_order = self.step(Strategy::NormalOrder, self.term, fuel);
        let normal_order_steps = match (normal_order.outcome, beyond_normal_order) {
            (Outcome::Finished(_), false) => {
                self.expect_normal_form("normal order", normal_order.term(), expected);
                let steps = normal_order.metrics.beta_steps;
                if specified.is_some_and(|verdict| verdict.beta_steps != steps) {
                    self.fail(
                        "normal order",
                        "took a different number of steps than the specification",
                    );
                }
                self.tally.normal_order_steps += steps;
                Some(steps)
            }
            (Outcome::OutOfReadBack(_), _) => {
                unreachable!("only the machine stops for reading back")
            }
            (Outcome::OutOfFuel(_), true) => None,
            (Outcome::Finished(_), true) => {
                self.fail("normal order", "finished a case marked beyond it");
                None
            }
            (Outcome::OutOfFuel(_), false) => {
                self.fail("normal order", &format!("ran out of fuel after {fuel} steps"));
                None
            }
        };

        // Applicative order.
        let applicative_order = self.step(Strategy::ApplicativeOrder, self.term, EAGER_FUEL);
        match applicative_order.outcome {
            Outcome::Finished(_) => {
                self.tally.finished_by_applicative_order += 1;
                self.expect_normal_form("applicative order", applicative_order.term(), expected);
                if beyond_applicative_order {
                    self.fail("applicative order", "finished a case marked beyond it");
                }
            }
            Outcome::OutOfReadBack(_) => unreachable!("only the machine stops for reading back"),
            Outcome::OutOfFuel(_) => {
                if beyond_normal_order {
                    self.fail("applicative order", "no stepper confirms the expectation");
                }
            }
        }

        // Call by name: the first steps of normal order, up to the weak
        // head normal form that every term with a normal form has.
        if let Some(steps) = normal_order_steps {
            let by_name = self.step(Strategy::CallByName, self.term, steps);
            match by_name.outcome {
                Outcome::Finished(_) => {
                    let rest = self.step(Strategy::NormalOrder, by_name.term(), steps);
                    self.expect_normal_form(
                        "normal order after call by name",
                        rest.term(),
                        expected,
                    );
                    if by_name.metrics.beta_steps + rest.metrics.beta_steps != steps {
                        self.fail("call by name", "is not a prefix of normal order");
                    }
                }
                Outcome::OutOfReadBack(_) => {
                    unreachable!("only the machine stops for reading back")
                }
                Outcome::OutOfFuel(_) => {
                    self.fail("call by name", "took more steps than normal order");
                }
            }
        }

        // Call by value, which like applicative order may not finish.
        let by_value = self.step(Strategy::CallByValue, self.term, EAGER_FUEL);
        if by_value.is_finished() {
            self.tally.finished_by_call_by_value += 1;
            let finisher = if beyond_normal_order {
                Strategy::ApplicativeOrder
            } else {
                Strategy::NormalOrder
            };
            let rest = self.step(finisher, by_value.term(), NORMAL_ORDER_FUEL);
            match rest.outcome {
                Outcome::Finished(_) => {
                    self.expect_normal_form(
                        "call by value, then normalised",
                        rest.term(),
                        expected,
                    );
                }
                Outcome::OutOfReadBack(_) => {
                    unreachable!("only the machine stops for reading back")
                }
                Outcome::OutOfFuel(_) => {
                    self.fail("call by value", "returned a term that does not normalise in time");
                }
            }
        }

        // The machine.
        let mut steps_by_configuration = [0; MACHINE_OPTIONS.len()];
        for (position, options) in MACHINE_OPTIONS.into_iter().enumerate() {
            let engine = machines::name(options);
            let fuel = normal_order_steps.unwrap_or(MACHINE_FUEL);
            let reduction = machines::normalize(self.store, self.term, options, fuel);
            match reduction.outcome {
                Outcome::Finished(_) => {
                    self.expect_normal_form(&engine, reduction.term(), expected);
                    if !self.store.is_normal(reduction.term()) {
                        self.fail(&engine, "returned a term that is not normal");
                    }
                }
                Outcome::OutOfReadBack(_) => {
                    unreachable!("nothing here reads back past the default limit")
                }
                Outcome::OutOfFuel(_) => {
                    self.fail(
                        &engine,
                        &format!(
                            "not finished after {fuel} beta-steps, which is enough for normal order"
                        ),
                    );
                }
            }
            steps_by_configuration[position] = reduction.metrics.beta_steps;
            if normal_order_steps.is_some() {
                self.tally.machine_steps[position] += reduction.metrics.beta_steps;
            }
        }
        for (position, options) in MACHINE_OPTIONS.into_iter().enumerate() {
            let unshared = MachineOptions { share_closed_subterms: false, ..options };
            let unshared_position =
                MACHINE_OPTIONS.iter().position(|other| *other == unshared).expect("listed");
            if steps_by_configuration[position] > steps_by_configuration[unshared_position] {
                self.fail(&machines::name(options), "took more beta-steps than without sharing");
            }
        }
    }

    fn diverges(&mut self) {
        self.tally.diverging += 1;
        if !self.case.marks().is_empty() {
            let message = format!("marked {:?}, which speaks of a normal form", self.case.marks());
            self.fail("the case", &message);
        }
        let limits = Limits { steps: DIVERGENCE_FUEL, ..SPECIFICATION };
        if let Some(verdict) = specification::normalize(self.store, self.term, limits) {
            let message = format!("found the normal form {}", self.show(verdict.normal_form));
            self.fail("specification", &message);
        }
        for strategy in Strategy::ALL {
            let engine = format!("{strategy:?}");
            let reduction = self.step(strategy, self.term, DIVERGENCE_FUEL);
            match (reduction.outcome, strategy.reduces_everywhere()) {
                (Outcome::OutOfReadBack(_), _) => {
                    unreachable!("only the machine stops for reading back")
                }
                (Outcome::OutOfFuel(_), _) => {
                    if reduction.metrics.beta_steps != DIVERGENCE_FUEL {
                        self.fail(&engine, "stopped before the fuel was used up");
                    }
                }
                // A weak strategy may stop at a value that has no normal form.
                (Outcome::Finished(_), false) => {}
                (Outcome::Finished(_), true) => self.fail(&engine, "finished"),
            }
            self.expect_unfinished_term(&engine, reduction.term());
        }
        for options in MACHINE_OPTIONS {
            let engine = machines::name(options);
            let reduction = machines::normalize(self.store, self.term, options, DIVERGENCE_FUEL);
            match reduction.outcome {
                Outcome::OutOfReadBack(_) => {
                    unreachable!("nothing here reads back past the default limit")
                }
                Outcome::OutOfFuel(_) => {
                    if reduction.metrics.beta_steps != DIVERGENCE_FUEL {
                        self.fail(&engine, "stopped before the fuel was used up");
                    }
                }
                Outcome::Finished(_) => self.fail(&engine, "finished"),
            }
            self.expect_unfinished_term(&engine, reduction.term());
        }
    }
}

/// Runs every case of a suite through every engine.
fn examine(suite: &Suite) -> Tally {
    let mut tally = Tally::default();
    for case in suite.cases() {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        // A store for each case: no engine profits from another's work.
        let mut store = TermStore::new();
        let decoded =
            case.decode(&mut store).unwrap_or_else(|error| panic!("{}: {error}", case.suite()));
        tally.cases += 1;
        let mut examination =
            Examination { case: &case, store: &mut store, term: decoded.term, tally: &mut tally };
        match decoded.expectation {
            Expectation::NormalForm(expected) => examination.normalizes_to(expected),
            Expectation::Diverges => examination.diverges(),
        }
    }
    tally
}

fn check(name: &str) {
    let suite = Suite::named(name).expect("the suite is embedded");
    let tally = examine(suite);
    // Shown by `cargo test -- --nocapture`.
    println!(
        "{name}: {} cases, {} diverging; the specification confirms {}; applicative order \
         finishes {}, call by value {}; normal order takes {} steps, the machine {:?}",
        tally.cases,
        tally.diverging,
        tally.confirmed_by_specification,
        tally.finished_by_applicative_order,
        tally.finished_by_call_by_value,
        tally.normal_order_steps,
        tally.machine_steps,
    );
    assert!(
        tally.failures.is_empty(),
        "{} failures in {name}:\n{}",
        tally.failures.len(),
        tally.failures.join("\n")
    );
    assert_eq!(tally.cases, suite.case_count());
}

/// One test for each hand-written suite, and one that none is left out.
macro_rules! suites {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                check(stringify!($name));
            }
        )*

        #[test]
        fn every_hand_written_suite_has_its_test() {
            let tested = [$(stringify!($name)),*];
            let written: Vec<&str> = SUITES
                .iter()
                .filter(|suite| suite.origin() == Origin::HandWritten)
                .map(Suite::name)
                .collect();
            assert_eq!(tested.as_slice(), written.as_slice());
        }
    };
}

suites!(
    combinators,
    booleans,
    numerals,
    data,
    recursion,
    strategies,
    binders,
    capture,
    sharing,
    divergence,
);

/// The specification on the cases the default run leaves out, with limits
/// that reach all of them but those marked beyond normal order, whose
/// normal forms cannot be written out as trees.
#[test]
#[ignore = "the specification needs about half a minute for the largest cases"]
fn the_specification_confirms_the_largest_cases_too() {
    let limits = Limits { steps: 5_000, nodes: 1_000_000 };
    let mut unconfirmed = Vec::new();
    let mut beyond_normal_order = Vec::new();
    for suite in SUITES.iter().filter(|suite| suite.origin() == Origin::HandWritten) {
        for case in suite.cases() {
            let case = case.expect("the case reads");
            if case.marks().contains(&Mark::BeyondNormalOrder) {
                beyond_normal_order.push((suite.name(), case.name().to_owned()));
            }
            let mut store = TermStore::new();
            let decoded = case.decode(&mut store).expect("the case decodes");
            let Expectation::NormalForm(expected) = decoded.expectation else {
                continue;
            };
            if specification::normalize(&mut store, decoded.term, SPECIFICATION).is_some() {
                continue;
            }
            match specification::normalize(&mut store, decoded.term, limits) {
                Some(verdict) => {
                    assert_eq!(verdict.normal_form, expected, "{}: {}", case.suite(), case.name());
                }
                None => unconfirmed.push((suite.name(), case.name().to_owned())),
            }
        }
    }
    assert!(!beyond_normal_order.is_empty());
    assert_eq!(unconfirmed, beyond_normal_order);
}
