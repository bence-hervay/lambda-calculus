//! Every engine on the 1,197 cases of the vendored suite
//! `corpus/external/strong-reduction-tests`.
//!
//! The expected normal forms come with the suite and were computed by
//! another implementation, so agreement here is agreement with an
//! independent reducer on terms nobody on this project wrote.
//!
//! * The machine finds every normal form under every configuration.
//! * Normal order finds the same forms wherever it finishes within its
//!   fuel, and no configuration of the machine takes more beta-steps than
//!   normal order does.
//! * The specification, on the cases small enough for it, agrees as well.
//! * A machine stopped in the middle of a case holds a closed term that
//!   normalises to the expected form, and carries on to that form itself in
//!   the steps an uninterrupted run takes.

mod support;

use std::time::{Duration, Instant};

use lambda_corpus::external::strong_reduction_tests;
use lambda_corpus::{Expectation, Suite};
use lambda_reduce::{Fuel, MachineMetrics, MachineOptions, Outcome, Reducer, Stepper, Strategy};
use lambda_term::{TermId, TermStore};
use support::machines::{self, MACHINE_OPTIONS};
use support::specification::{self, Limits};

/// More fuel than the machine needs for any case: the longest takes 118,499
/// beta-steps.
const MACHINE_FUEL: u64 = 1_000_000;

/// Fuel for normal order in the default run. Five cases in six finish
/// within it; the others copy too much unfinished work to be worth the wait.
const NORMAL_ORDER_FUEL: u64 = 2_000;

/// What the specification is asked to do: the small cases only.
const SPECIFICATION: Limits = Limits { steps: 300, nodes: 600 };

/// One case of the suite, decoded.
struct Loaded {
    /// The position of the case in the suite, from zero.
    position: usize,
    /// The suite and the case, as a failure names them.
    name: String,
    term: TermId,
    normal_form: TermId,
}

/// Calls `examine` with every case of the suite in turn, each decoded into
/// a store of its own, so that the memory in use is that of one case.
fn for_every_case(mut examine: impl FnMut(&mut TermStore, &Loaded)) {
    let suite = Suite::named(strong_reduction_tests::NAME).expect("the suite is embedded");
    let mut count = 0;
    for (position, case) in suite.cases().enumerate() {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        let name = format!("{}: case {}", case.suite(), case.name());
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{name}: {error}"));
        let Expectation::NormalForm(normal_form) = decoded.expectation else {
            panic!("{name}: every case of this suite has a normal form");
        };
        examine(&mut store, &Loaded { position, name, term: decoded.term, normal_form });
        count += 1;
    }
    assert_eq!(count, suite.case_count());
}

/// Fails with every collected complaint, if there are any.
#[track_caller]
fn assert_none(failures: &[String]) {
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The position of a configuration in [`MACHINE_OPTIONS`].
fn position_of(options: MachineOptions) -> usize {
    MACHINE_OPTIONS
        .iter()
        .position(|listed| *listed == options)
        .expect("the configuration is listed")
}

#[test]
fn the_machine_finds_every_normal_form_under_every_configuration() {
    let mut failures = Vec::new();
    let mut names = Vec::new();
    // By configuration, then by case.
    let mut metrics: [Vec<MachineMetrics>; MACHINE_OPTIONS.len()] = Default::default();
    let mut times: [Vec<Duration>; MACHINE_OPTIONS.len()] = Default::default();
    for_every_case(|store, case| {
        names.push(case.name.clone());
        for (number, options) in MACHINE_OPTIONS.into_iter().enumerate() {
            let started = Instant::now();
            let reduction = machines::normalize(store, case.term, options, MACHINE_FUEL);
            times[number].push(started.elapsed());
            metrics[number].push(reduction.metrics);
            if reduction.finished() != Some(case.normal_form) {
                failures.push(format!(
                    "{}: {}: {:?}, and not with the expected form",
                    case.name,
                    machines::name(options),
                    reduction.outcome
                ));
            }
        }
    });
    assert_none(&failures);

    // Shown by `cargo test -- --nocapture`.
    for (number, options) in MACHINE_OPTIONS.into_iter().enumerate() {
        println!(
            "{}: {} beta-steps, {} instructions, {} collections, {:?}",
            machines::name(options),
            metrics[number].iter().map(|metrics| metrics.beta_steps).sum::<u64>(),
            metrics[number].iter().map(|metrics| metrics.instructions).sum::<u64>(),
            metrics[number].iter().map(|metrics| metrics.collections).sum::<u64>(),
            times[number].iter().sum::<Duration>(),
        );
    }
    let mut slowest: Vec<usize> = (0..names.len()).collect();
    slowest.sort_by_key(|&case| std::cmp::Reverse(times[0][case]));
    println!("the slowest cases of the {}:", machines::name(MACHINE_OPTIONS[0]));
    for &case in slowest.iter().take(10) {
        println!(
            "  {}: {} beta-steps, {} instructions, {:?}",
            names[case], metrics[0][case].beta_steps, metrics[0][case].instructions, times[0][case],
        );
    }

    // Settings change cost in an orderly way: sharing closed subterms never
    // adds a beta-step, and when memory is reclaimed changes no work at all.
    for (number, options) in MACHINE_OPTIONS.into_iter().enumerate() {
        let unshared = position_of(MachineOptions { share_closed_subterms: false, ..options });
        let relaxed =
            position_of(MachineOptions { collection: MACHINE_OPTIONS[0].collection, ..options });
        for (case, name) in names.iter().enumerate() {
            let spent = metrics[number][case];
            if spent.beta_steps > metrics[unshared][case].beta_steps {
                failures.push(format!("{name}: sharing closed subterms added beta-steps"));
            }
            let calm = metrics[relaxed][case];
            if (spent.beta_steps, spent.instructions, spent.thunks_created, spent.thunks_forced)
                != (calm.beta_steps, calm.instructions, calm.thunks_created, calm.thunks_forced)
            {
                failures.push(format!("{name}: collecting more often changed the work done"));
            }
        }
    }
    assert_none(&failures);
    // The suite is not so small that the collector would never run.
    let stressed =
        position_of(MachineOptions { share_closed_subterms: true, ..MACHINE_OPTIONS[2] });
    assert!(metrics[stressed].iter().map(|metrics| metrics.collections).sum::<u64>() > 1_000);
}

/// Checks one stepper run against the expectation, the machine and the
/// specification, and returns whether it finished.
fn check_normal_order(
    store: &mut TermStore,
    case: &Loaded,
    fuel: u64,
    failures: &mut Vec<String>,
) -> bool {
    let specified = specification::normalize(store, case.term, SPECIFICATION);
    if let Some(verdict) = specified {
        if verdict.normal_form != case.normal_form {
            failures.push(format!("{}: the specification finds another normal form", case.name));
        }
    }
    let reduction =
        Stepper::new(Strategy::NormalOrder).reduce(store, case.term, Fuel::steps(fuel)).unwrap();
    let steps = reduction.metrics.beta_steps;
    match reduction.outcome {
        Outcome::Finished(_) => {
            if reduction.term() != case.normal_form {
                failures.push(format!("{}: normal order finds another normal form", case.name));
            }
            if specified.is_some_and(|verdict| verdict.beta_steps != steps) {
                failures.push(format!(
                    "{}: normal order and the specification count differently",
                    case.name
                ));
            }
            // The machine must manage on the fuel that was enough here.
            for options in MACHINE_OPTIONS {
                let machine = machines::normalize(store, case.term, options, steps);
                if machine.finished() != Some(case.normal_form) {
                    failures.push(format!(
                        "{}: {} needs more than normal order's {steps} beta-steps",
                        case.name,
                        machines::name(options)
                    ));
                }
            }
            true
        }
        Outcome::OutOfReadBack(_) => unreachable!("only the machine stops for reading back"),
        Outcome::OutOfFuel(_) => {
            if specified.is_some() {
                failures.push(format!(
                    "{}: normal order is out of fuel where the specification finished",
                    case.name
                ));
            }
            if !store.is_closed(reduction.term()) || !store.has_redex(reduction.term()) {
                failures.push(format!(
                    "{}: normal order stopped at a term it could not go on from",
                    case.name
                ));
            }
            false
        }
    }
}

#[test]
fn normal_order_and_the_specification_agree_wherever_they_finish() {
    let mut failures = Vec::new();
    let mut finished = 0;
    for_every_case(|store, case| {
        finished += usize::from(check_normal_order(store, case, NORMAL_ORDER_FUEL, &mut failures));
    });
    assert_none(&failures);
    println!("normal order finishes {finished} cases within {NORMAL_ORDER_FUEL} steps");
    assert!(finished >= 1_000, "normal order finishes only {finished} cases");
}

#[test]
#[ignore = "normal order needs about a minute for the cases that copy the most work"]
fn normal_order_agrees_on_the_long_cases_too() {
    let fuel = 50_000;
    let mut failures = Vec::new();
    let mut finished = 0;
    for_every_case(|store, case| {
        finished += usize::from(check_normal_order(store, case, fuel, &mut failures));
    });
    assert_none(&failures);
    println!("normal order finishes {finished} cases within {fuel} steps");
    assert!(finished >= 1_100, "normal order finishes only {finished} cases");
}

#[test]
fn a_paused_machine_holds_a_term_that_normalises_to_the_same_form() {
    let mut failures = Vec::new();
    let mut pauses = 0_u64;
    for_every_case(|store, case| {
        for (number, options) in MACHINE_OPTIONS.into_iter().enumerate() {
            // Every case under the default configuration, and a different
            // third of them under each of the others.
            if number != 0 && case.position % 3 != number - 1 {
                continue;
            }
            let whole = machines::normalize(store, case.term, options, MACHINE_FUEL);
            let steps = whole.metrics.beta_steps;
            // Two pauses, a third and two thirds of the way.
            let slice = steps / 3 + 1;
            let (machine, outcome) = machines::run_in_slices(
                store,
                case.term,
                options,
                &[slice],
                MACHINE_FUEL,
                |store, machine| {
                    pauses += 1;
                    let reached = machine.snapshot(store).unwrap().term;
                    if !store.is_closed(reached) {
                        failures.push(format!("{}: a pause shows an open term", case.name));
                    }
                    let resumed =
                        machines::normalize(store, reached, MACHINE_OPTIONS[0], MACHINE_FUEL);
                    if resumed.finished() != Some(case.normal_form) {
                        failures.push(format!(
                            "{}: {} paused after {} beta-steps at a term with another normal form",
                            case.name,
                            machines::name(options),
                            machine.metrics().beta_steps
                        ));
                    }
                },
            );
            if outcome.finished() != Some(case.normal_form) {
                failures.push(format!("{}: a paused run does not arrive", case.name));
            }
            if machine.metrics().beta_steps != steps {
                failures.push(format!("{}: pausing changed the number of beta-steps", case.name));
            }
        }
    });
    assert_none(&failures);
    println!("{pauses} pauses examined");
    assert!(pauses > 2 * strong_reduction_tests::CASE_COUNT as u64);
}
