//! The machine's shared form at every pause, on the hand-written corpus and
//! on the terms of the faithfulness campaign's four families.
//!
//! At every pause:
//!
//! * contracting exactly the bindings of the shared form gives the reduct
//!   of the same state, as the same term of the store;
//! * the shared form reduces to the normal form of the start, on the
//!   machine and, where it is small, by normal order;
//! * the machine resumed from it takes the beta-steps the paused machine
//!   had left, and one for each binding, when closed subterms are not
//!   shared; when they are, it can share what the paused machine computes
//!   twice, and takes at most as many. That is unless the form writes an
//!   abstraction as what the machine has read back of it
//!   ([`SharedForm::abstractions_read_back`]): the resumed machine then
//!   applies that where the paused one applies the closure, and only its
//!   normal form is checked;
//! * taking it changes nothing the machine counts, so forms taken along one
//!   run cost what they cost and the run ends as it would have.

#[allow(unused_imports, reason = "the watch over a round of the campaign is not used here")]
mod campaign;
mod support;

use campaign::options::{self, every_option};
use campaign::{Family, Recipe, configuration};
use lambda_corpus::{Expectation, Origin, SUITES};
use lambda_reduce::machine::MachineError;
use lambda_reduce::{
    Contractor, Fuel, Machine, MachineOptions, Outcome, ReadBackLimit, Reducer, SharedForm,
    Stepper, Strategy, TooManyNodes,
};
use lambda_term::analysis::measure;
use lambda_term::{NodeLimit, TermId, TermStore};
use proptest::prelude::*;
use support::machines::MACHINE_OPTIONS;

/// The fuel of a resumed run beyond what the paused run had left.
const RESUME_FUEL: u64 = 100_000;

/// The steps of reading back a resumed run is given. A normal form the
/// machine built is a graph that it read back once; the machine resumed
/// from a term that holds it reads it back as the tree it stands for.
const RESUME_READ_BACK: ReadBackLimit = ReadBackLimit::steps(1 << 22);

/// What a run resumed from a shared form took, against what was left.
#[derive(Clone, Copy, Default, Debug)]
struct Resumed {
    exact: u64,
    fewer: u64,
    /// Runs from a form that writes an abstraction as what the machine
    /// read back of it, to which the law does not apply.
    read_back: u64,
    /// Runs that read back past [`RESUME_READ_BACK`].
    unfinished: u64,
}

/// Checks the shared form of the paused `machine`: its contraction is the
/// reduct, and the machine resumed from it ends at `normal_form`, if known,
/// after `left` more beta-steps, if known.
fn check_pause(
    store: &mut TermStore,
    machine: &mut Machine,
    options: MachineOptions,
    normal_form: Option<TermId>,
    left: Option<u64>,
    resumed: &mut Resumed,
) -> Result<SharedForm, String> {
    let name = options::name(options);
    let at = machine.metrics().beta_steps;
    let fail = |error: MachineError| format!("{name} after {at} steps: {error}");
    let nodes = machine.shared_form_nodes(store).map_err(fail)?;
    let before = store.len();
    let form = machine.shared_form(store, NodeLimit::nodes(nodes)).map_err(fail)?;
    if form.nodes() != nodes || (store.len() - before) as u64 > nodes {
        return Err(format!("{name} after {at} steps counts {nodes} nodes and builds more"));
    }
    let mut contractor = Contractor::new();
    if let Ok(contraction_nodes) = contractor.nodes(store, &form, NodeLimit::nodes(50_000)) {
        let before = store.len();
        let contracted = contractor
            .contract(store, &form, NodeLimit::nodes(contraction_nodes))
            .map_err(|error| format!("{name} after {at} steps: {error}"))?;
        if (store.len() - before) as u64 > contraction_nodes {
            return Err(format!("{name} after {at} steps: the contraction builds past its count"));
        }
        let reduct = machine.reduct(store).map_err(fail)?.term;
        if contracted != reduct {
            return Err(format!(
                "{name} after {at} steps: the contraction of {} is not the reduct {}",
                campaign::describe(store, form.term()),
                campaign::describe(store, reduct)
            ));
        }
        if contraction_nodes > 0 {
            let limit = NodeLimit::nodes(contraction_nodes - 1);
            let refused = Err(TooManyNodes { nodes: contraction_nodes, limit });
            let before = store.len();
            if contractor.contract(store, &form, limit).map(|_| ()) != refused.map(|_: u64| ())
                || contractor.nodes(store, &form, limit) != refused
                || store.len() != before
            {
                return Err(format!("{name} after {at} steps: a contraction past its limit"));
            }
        }
    }
    let mut again = Machine::new(store, form.term(), options).map_err(fail)?;
    let bindings = form.bindings().len() as u64;
    // The steps the law allows, where it holds.
    let left = left.filter(|_| form.abstractions_read_back() == 0);
    if left.is_none() {
        resumed.read_back += 1;
    }
    let fuel = left.map_or(RESUME_FUEL, |left| left + bindings + 1);
    let ran = again.run(store, Fuel::steps(fuel), RESUME_READ_BACK).map_err(fail)?;
    match ran {
        Outcome::Finished(_) => {}
        Outcome::OutOfFuel(()) if left.is_some() => {
            let bindings = form.bindings().len();
            return Err(format!(
                "{name} after {at} steps: resumed from the shared form {} with {bindings} \
                 bindings, the machine takes more than {fuel} beta-steps where {} were left",
                campaign::describe(store, form.term()),
                left.unwrap_or_default()
            ));
        }
        Outcome::OutOfFuel(()) | Outcome::OutOfReadBack(()) => {
            resumed.unfinished += 1;
            return Ok(form);
        }
    }
    if normal_form.is_some_and(|normal_form| ran.finished() != Some(normal_form)) {
        return Err(format!(
            "{name} after {at} steps: the shared form {} has another normal form",
            campaign::describe(store, form.term())
        ));
    }
    if let Some(left) = left {
        let took = again.metrics().beta_steps;
        if took == left + bindings {
            resumed.exact += 1;
        } else if took < left + bindings && options.share_closed_subterms {
            resumed.fewer += 1;
        } else {
            return Err(format!(
                "{name} after {at} steps: resumed from the shared form with {bindings} \
                 bindings, the machine takes {took} beta-steps where {left} were left"
            ));
        }
    }
    Ok(form)
}

#[test]
fn every_shared_form_of_the_corpus_contracts_to_the_reduct_and_resumes_to_the_end() {
    let mut pauses = 0;
    let mut bound = 0;
    let mut resumed = Resumed::default();
    for suite in SUITES.iter().filter(|suite| suite.origin() == Origin::HandWritten) {
        for case in suite.cases() {
            let case = case.expect("the case reads");
            for options in MACHINE_OPTIONS {
                let mut store = TermStore::new();
                let decoded = case.decode(&mut store).expect("the case decodes");
                let Expectation::NormalForm(expected) = decoded.expectation else { continue };
                let mut whole = Machine::new(&store, decoded.term, options).unwrap();
                let fuel = Fuel::steps(200_000);
                let total = match whole.run(&mut store, fuel, ReadBackLimit::DEFAULT).unwrap() {
                    Outcome::Finished(_) => Some(whole.metrics().beta_steps),
                    _ => None,
                };
                // Pauses after every beta-step, and inside reading back.
                for inside_read_back in [false, true] {
                    let mut machine = Machine::new(&store, decoded.term, options).unwrap();
                    for _ in 0..300 {
                        let limit = if inside_read_back {
                            ReadBackLimit::steps(machine.metrics().read_back_steps + 3)
                        } else {
                            ReadBackLimit::DEFAULT
                        };
                        if machine.run(&mut store, Fuel::steps(1), limit).unwrap().is_finished() {
                            break;
                        }
                        let left = total.map(|total| total - machine.metrics().beta_steps);
                        let form = check_pause(
                            &mut store,
                            &mut machine,
                            options,
                            Some(expected),
                            left,
                            &mut resumed,
                        )
                        .unwrap_or_else(|error| {
                            panic!("{} {}: {error}", case.suite(), case.name())
                        });
                        pauses += 1;
                        bound += usize::from(!form.bindings().is_empty());
                    }
                }
            }
        }
    }
    assert!(pauses > 10_000 && bound > pauses / 2, "{pauses} pauses, {bound} with bindings");
    assert_eq!(resumed.unfinished, 0, "{resumed:?}");
    assert!(resumed.exact > 10_000, "{resumed:?}");
}

#[test]
fn small_shared_forms_of_the_corpus_reach_the_normal_form_by_normal_order() {
    let mut confirmed = 0;
    for suite in SUITES.iter().filter(|suite| suite.origin() == Origin::HandWritten) {
        for case in suite.cases() {
            let case = case.expect("the case reads");
            let mut store = TermStore::new();
            let decoded = case.decode(&mut store).expect("the case decodes");
            let Expectation::NormalForm(expected) = decoded.expectation else { continue };
            let mut machine = Machine::new(&store, decoded.term, MachineOptions::DEFAULT).unwrap();
            for pause in 0..40 {
                if machine
                    .run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT)
                    .unwrap()
                    .is_finished()
                {
                    break;
                }
                if pause % 5 != 0 {
                    continue;
                }
                let form = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
                if measure(&store, form.term()).tree_nodes > 2_000 {
                    continue;
                }
                let mut stepper = Stepper::new(Strategy::NormalOrder);
                let reduction =
                    stepper.reduce(&mut store, form.term(), Fuel::steps(20_000)).unwrap();
                if let Some(normal_form) = reduction.finished() {
                    assert_eq!(
                        normal_form,
                        expected,
                        "{} {} at {pause}",
                        case.suite(),
                        case.name()
                    );
                    confirmed += 1;
                }
            }
        }
    }
    assert!(confirmed > 200, "{confirmed}");
}

#[test]
fn forms_taken_along_one_run_change_nothing_it_counts() {
    for suite in SUITES.iter().filter(|suite| suite.origin() == Origin::HandWritten) {
        for case in suite.cases().take(12) {
            let case = case.expect("the case reads");
            for options in MACHINE_OPTIONS {
                let mut store = TermStore::new();
                let decoded = case.decode(&mut store).expect("the case decodes");
                let fuel = Fuel::steps(5_000);
                let mut whole = Machine::new(&store, decoded.term, options).unwrap();
                let ended = whole.run(&mut store, fuel, ReadBackLimit::DEFAULT).unwrap();
                let mut paused = Machine::new(&store, decoded.term, options).unwrap();
                let mut effort = 0;
                let mut left = 5_000;
                let ended_paused = loop {
                    let slice = left.min(25);
                    left -= slice;
                    let ran = paused.run(&mut store, Fuel::steps(slice), ReadBackLimit::DEFAULT);
                    let ran = ran.unwrap();
                    if ran.is_finished() || left == 0 {
                        break ran;
                    }
                    let metrics = *paused.metrics();
                    effort +=
                        paused.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap().effort();
                    assert_eq!(*paused.metrics(), metrics);
                };
                assert_eq!(ended_paused.finished(), ended.finished(), "{}", case.name());
                assert_eq!(
                    paused.metrics(),
                    whole.metrics(),
                    "{} after effort {effort}",
                    case.name()
                );
            }
        }
    }
}

/// The beta-steps after which a run pauses: the slices one after another,
/// for as long as the run goes, at most `pauses` of them.
fn pause_points(slices: &[u64], fuel: u64, pauses: usize) -> Vec<u64> {
    slices
        .iter()
        .cycle()
        .scan(0, |reached, slice| {
            *reached += slice;
            Some(*reached)
        })
        .take_while(|&point| point < fuel)
        .take(pauses)
        .collect()
}

/// Checks every pause of every option on the term of `recipe`, at most
/// `pauses` of them in a run.
fn holds(
    family: Family,
    recipe: &Recipe,
    slices: &[u64],
    pauses: usize,
) -> Result<(), TestCaseError> {
    let mut sample = recipe.sample();
    if sample.beyond_normal_order {
        return Ok(());
    }
    let (store, term) = (&mut sample.store, sample.term);
    let fuel = family.fuel();
    let mut resumed = Resumed::default();
    for options in every_option() {
        let name = options::name(options);
        let fail = |error: MachineError| TestCaseError::fail(format!("{name}: {error}"));
        let mut whole = Machine::new(store, term, options).map_err(fail)?;
        let read_back = ReadBackLimit::steps(1 << 20);
        let ended = whole.run(store, Fuel::steps(fuel), read_back).map_err(fail)?;
        let normal_form = ended.finished();
        let total = normal_form.map(|_| whole.metrics().beta_steps);
        let mut paused = Machine::new(store, term, options).map_err(fail)?;
        for point in pause_points(slices, total.unwrap_or(fuel), pauses) {
            let slice = point - paused.metrics().beta_steps;
            if paused.run(store, Fuel::steps(slice), read_back).map_err(fail)?.is_finished() {
                break;
            }
            let left = total.map(|total| total - point);
            check_pause(store, &mut paused, options, normal_form, left, &mut resumed)
                .map_err(|error| TestCaseError::fail(format!("{}: {error}", sample.text)))?;
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(configuration(24))]

    #[test]
    fn uniform_terms_show_shared_forms_that_contract_to_their_reducts(
        recipe in Family::Uniform.recipes(),
        slices in proptest::collection::vec(1_u64..=8, 1..6),
    ) {
        holds(Family::Uniform, &recipe, &slices, 32)?;
    }

    #[test]
    fn deep_terms_show_shared_forms_that_contract_to_their_reducts(
        recipe in Family::Deep.recipes(),
        slices in proptest::collection::vec(1_u64..=8, 1..6),
    ) {
        holds(Family::Deep, &recipe, &slices, 32)?;
    }
}

proptest! {
    #![proptest_config(configuration(8))]

    #[test]
    fn pieces_of_the_corpus_show_shared_forms_that_contract_to_their_reducts(
        recipe in Family::Pieces.recipes(),
        slices in proptest::collection::vec(4_u64..=24, 1..6),
    ) {
        holds(Family::Pieces, &recipe, &slices, 8)?;
    }

    #[test]
    fn programs_show_shared_forms_that_contract_to_their_reducts(
        recipe in Family::Programs.recipes(),
        slices in proptest::collection::vec(4_u64..=24, 1..6),
    ) {
        holds(Family::Programs, &recipe, &slices, 8)?;
    }
}

#[test]
fn a_finished_machine_shows_its_normal_form_and_builds_nothing_more() {
    // `(λx y. y x x) (λz. z)`, whose normal form `λy. y (λz. z) (λz. z)`
    // the machine has read back when it finishes. The shared form after
    // that is the same term, with no bindings, and costs no node: what a
    // timelapse reports as the nodes of its last frame.
    let mut store = TermStore::new();
    let z = store.var(lambda_term::Index::new(0));
    let identity = store.abs(z);
    let x = store.var(lambda_term::Index::new(1));
    let y_x = store.app(z, x);
    let y_x_x = store.app(y_x, x);
    let function = store.abs_many(2, y_x_x);
    let term = store.app(function, identity);
    let y_i = store.app(z, identity);
    let y_i_i = store.app(y_i, identity);
    let expected = store.abs(y_i_i);
    for options in MACHINE_OPTIONS {
        let mut machine = Machine::new(&store, term, options).unwrap();
        let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
        assert_eq!(outcome, Outcome::Finished(expected), "{options:?}");
        let form = machine.shared_form(&mut store, NodeLimit::nodes(0)).unwrap();
        assert_eq!(form.term(), expected, "{options:?}");
        assert!(form.bindings().is_empty(), "{options:?}");
        assert_eq!(form.nodes(), 0, "{options:?}");
    }
}
