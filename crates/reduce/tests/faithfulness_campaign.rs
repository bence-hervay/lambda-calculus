//! The machine paused anywhere shows a term on the way, at the scale of a
//! campaign: the faithfulness principle of `AGENTS.md`, that whatever an
//! engine is doing, its state decodes to an actual lambda term.
//!
//! A term of one of the four families ([`campaign::Family`]) runs on the
//! machine in slices of random small fuel, under each of the machine's ten
//! options: closed subterms shared and not, with collections from as often
//! as possible to never. At every pause the machine is asked for a
//! [`snapshot`](lambda_reduce::Machine::snapshot), and
//!
//! * the snapshot decodes, to a closed term that still has a redex;
//! * normal order reduces that term to the normal form normal order
//!   reaches from the start, wherever it reaches one within ten times the
//!   family's fuel. Where it does not, and the machine finishes all the
//!   same, the plainest machine (sharing nothing a beta-step does not, and
//!   never collecting) carries on from the pause to the same end, if it
//!   gets there within ten times the fuel;
//! * the pauses at the same beta-steps show the same terms whenever memory
//!   is reclaimed, since a collection may free only what nothing can
//!   reach: a binding freed while still in use shows up here first;
//! * the run that paused ends where the run that did not ends, with every
//!   count the same.
//!
//! The slices are small on a short run. On a long one they are scaled up
//! so that a run pauses at most a few dozen times, each pause costing a
//! run of normal order.
//!
//! # The campaign
//!
//! ```sh
//! for family in uniform deep pieces programs; do
//!   PROPTEST_CASES=5000 nice -n 19 cargo test --release -p lambda-reduce \
//!     --test faithfulness_campaign -- "${family}_"
//! done
//! ```
//!
//! What the campaign finds is minimised by proptest and kept in [`FOUND`],
//! which every run of the suite checks again.

mod campaign;
mod support;

use std::collections::HashSet;

use campaign::judge::{self, Run};
use campaign::options::{self, NEVER, POLICIES, SHARING};
use campaign::{Family, Recipe, Sample, configuration, describe};
use lambda_reduce::machine::Machine;
use lambda_reduce::{Fuel, MachineOptions};
use lambda_term::{TermId, TermStore};
use proptest::prelude::*;
use proptest::strategy::ValueTree as _;
use proptest::test_runner::TestCaseError;
use support::machines::run_in_slices;

/// What the campaign has found, as (family, term, slices, lesson): each
/// term in the named notation, with the components of the library by name.
const FOUND: [(Family, &str, &[u64], &str); 0] = [];

/// About how many times a long run pauses. Each pause costs a run of
/// normal order on the term it shows, which for a program is a large one.
const PAUSES: u64 = 16;

/// The slices of fuel a run is cut into, before scaling: small, because
/// most terms of the uniform family take only a few steps.
fn slices() -> impl proptest::strategy::Strategy<Value = Vec<u64>> {
    proptest::collection::vec(1_u64..=6, 1..6)
}

/// A pause: how far the machine had come, and the term it showed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Pause {
    beta_steps: u64,
    term: TermId,
}

/// What one term showed, for the test that the families are worth the
/// campaign.
#[derive(Clone, Copy, Default, Debug)]
struct Findings {
    /// Pauses, over every option.
    pauses: usize,
    /// Distinct terms shown at a pause and confirmed by normal order.
    confirmed: usize,
    /// The collections of the machine sharing closed subterms and
    /// collecting as often as possible.
    collections: u64,
}

/// Checks every pause of the machine on the term of `sample`, a term of
/// `family`, cut into `slices`.
fn check(sample: &mut Sample, family: Family, slices: &[u64]) -> Result<Findings, String> {
    let (store, term) = (&mut sample.store, sample.term);
    let mut findings = Findings::default();
    let fuel = family.fuel();
    let reference = judge::normal_order(store, term, 10 * fuel);
    let machine_fuel = match reference {
        Run::Stopped { beta_steps, .. } => beta_steps.max(fuel),
        Run::OutOfFuel | Run::TooLarge => fuel,
    };
    let mut seen = HashSet::new();
    for sharing in SHARING {
        let mut first: Option<(MachineOptions, Vec<Pause>)> = None;
        for collection in POLICIES {
            let options = MachineOptions { share_closed_subterms: sharing, collection };
            let name = options::name(options);
            let mut whole =
                Machine::new(store, term, options).map_err(|error| format!("{name}: {error}"))?;
            let result = whole
                .run(store, Fuel::steps(machine_fuel))
                .map_err(|error| format!("{name}: {error}"))?
                .finished();
            // The slices are 3.5 steps long on average before scaling.
            let scale = whole.metrics().beta_steps.div_ceil(3 * PAUSES).max(1);
            let scaled: Vec<u64> = slices.iter().map(|slice| slice * scale).collect();
            let mut pauses = Vec::new();
            let mut failure = None;
            let (mut paused, _) =
                run_in_slices(store, term, options, &scaled, machine_fuel, |store, machine| {
                    let beta_steps = machine.metrics().beta_steps;
                    match machine.snapshot(store) {
                        Ok(snapshot) => pauses.push(Pause { beta_steps, term: snapshot.term }),
                        Err(error) => {
                            failure.get_or_insert(format!(
                                "{name} paused after {beta_steps} beta-steps cannot be shown: \
                                 {error}"
                            ));
                        }
                    }
                });
            if let Some(failure) = failure {
                return Err(failure);
            }
            // Pausing changes nothing.
            if paused.result() != result || paused.metrics() != whole.metrics() {
                return Err(format!(
                    "{name} paused {} times ends at {:?} with {:?}, and without pausing at \
                     {result:?} with {:?}",
                    pauses.len(),
                    paused.result(),
                    paused.metrics(),
                    whole.metrics()
                ));
            }
            if result.is_none() {
                let one = paused.snapshot(store).map(|snapshot| snapshot.term);
                let other = whole.snapshot(store).map(|snapshot| snapshot.term);
                if one.is_err() || one != other {
                    return Err(format!(
                        "{name} out of fuel shows {one:?} after pausing and {other:?} without"
                    ));
                }
            }
            findings.pauses += pauses.len();
            if sharing && collection == POLICIES[0] {
                findings.collections = whole.metrics().collections;
            }
            for pause in &pauses {
                if seen.insert(pause.term) {
                    findings.confirmed +=
                        usize::from(check_pause(store, *pause, reference, result, fuel, &name)?);
                }
            }
            // The same pauses show the same terms whenever memory is
            // reclaimed.
            match &first {
                None => first = Some((options, pauses)),
                Some((first_options, first_pauses)) => {
                    if let Some((one, other)) =
                        pauses.iter().zip(first_pauses).find(|(one, other)| one != other)
                    {
                        return Err(format!(
                            "{name} shows {} after {} beta-steps, where {} shows {} after {}",
                            describe(store, one.term),
                            one.beta_steps,
                            options::name(*first_options),
                            describe(store, other.term),
                            other.beta_steps
                        ));
                    }
                    if pauses.len() != first_pauses.len() {
                        return Err(format!(
                            "{name} pauses {} times, and {} {} times",
                            pauses.len(),
                            options::name(*first_options),
                            first_pauses.len()
                        ));
                    }
                }
            }
        }
    }
    Ok(findings)
}

/// Checks the term shown at `pause`: whether normal order confirmed it.
fn check_pause(
    store: &mut TermStore,
    pause: Pause,
    reference: Run,
    result: Option<TermId>,
    fuel: u64,
    name: &str,
) -> Result<bool, String> {
    let Pause { beta_steps, term } = pause;
    let shown = || format!("{name} paused after {beta_steps} beta-steps shows");
    if !store.is_closed(term) {
        return Err(format!("{} an open term: {}", shown(), describe(store, term)));
    }
    if !store.has_redex(term) {
        return Err(format!("{} a normal form, and goes on: {}", shown(), describe(store, term)));
    }
    match reference {
        Run::Stopped { term: normal_form, .. } => {
            match judge::normal_order(store, term, 10 * fuel) {
                Run::Stopped { term: reached, .. } if reached == normal_form => Ok(true),
                other => Err(format!(
                    "{} {}, from which normal order comes to {other:?}, not to {}",
                    shown(),
                    describe(store, term),
                    describe(store, normal_form)
                )),
            }
        }
        Run::OutOfFuel | Run::TooLarge => {
            // Only what the machine finishes with can be contradicted. Normal
            // order did not get there from the start, and from a pause it
            // would spend its fuel in vain; the plainest machine, which
            // shares nothing a beta-step does not and never collects, does.
            let Some(result) = result else {
                return Ok(false);
            };
            let plain = MachineOptions { share_closed_subterms: false, collection: NEVER };
            let mut machine = Machine::new(store, term, plain)
                .map_err(|error| format!("{}: {error}", options::name(plain)))?;
            let reached = machine
                .run(store, Fuel::steps(10 * fuel))
                .map_err(|error| format!("{}: {error}", options::name(plain)))?
                .finished();
            match reached {
                Some(reached) if reached != result => Err(format!(
                    "{} {}, from which {} comes to {}, where the run finishes with {}",
                    shown(),
                    describe(store, term),
                    options::name(plain),
                    describe(store, reached),
                    describe(store, result)
                )),
                Some(_) | None => Ok(false),
            }
        }
    }
}

/// Runs [`check`] on a term of `family` made from `recipe`.
fn holds(family: Family, recipe: &Recipe, slices: &[u64]) -> Result<Findings, TestCaseError> {
    let mut sample = recipe.sample();
    check(&mut sample, family, slices)
        .map_err(|failure| TestCaseError::fail(format!("{failure}\nthe term: {}", sample.text)))
}

proptest! {
    #![proptest_config(configuration(32))]

    #[test]
    fn uniform_terms_show_terms_on_the_way_at_every_pause(
        recipe in Family::Uniform.recipes(),
        slices in slices(),
    ) {
        holds(Family::Uniform, &recipe, &slices)?;
    }

    #[test]
    fn deep_terms_show_terms_on_the_way_at_every_pause(
        recipe in Family::Deep.recipes(),
        slices in slices(),
    ) {
        holds(Family::Deep, &recipe, &slices)?;
    }
}

proptest! {
    #![proptest_config(configuration(8))]

    #[test]
    fn pieces_of_the_corpus_show_terms_on_the_way_at_every_pause(
        recipe in Family::Pieces.recipes(),
        slices in slices(),
    ) {
        holds(Family::Pieces, &recipe, &slices)?;
    }

    #[test]
    fn programs_show_terms_on_the_way_at_every_pause(
        recipe in Family::Programs.recipes(),
        slices in slices(),
    ) {
        holds(Family::Programs, &recipe, &slices)?;
    }
}

#[test]
fn every_term_that_taught_the_campaign_something_shows_terms_on_the_way_at_every_pause() {
    for (family, text, slices, lesson) in FOUND {
        if let Err(failure) = check(&mut campaign::read(text), family, slices) {
            panic!("{lesson}: {failure}\nthe term: {text}");
        }
    }
}

#[test]
fn every_family_gives_runs_worth_pausing() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for family in Family::ALL {
        let start = std::time::Instant::now();
        let recipes = family.recipes();
        let mut findings = Vec::new();
        for _ in 0..16 {
            let recipe = recipes.new_tree(&mut runner).expect("a recipe is drawn").current();
            let slices = slices().new_tree(&mut runner).expect("slices are drawn").current();
            findings.push(
                holds(family, &recipe, &slices).unwrap_or_else(|failure| panic!("{failure}")),
            );
        }
        let paused = findings.iter().filter(|found| found.pauses > 0).count();
        let confirmed = findings.iter().filter(|found| found.confirmed > 0).count();
        let collected = findings.iter().filter(|found| found.collections > 0).count();
        println!(
            "{family:?}: of {} terms {paused} pause, {confirmed} have a pause confirmed by normal \
             order, {collected} are collected, in {:.1?}",
            findings.len(),
            start.elapsed()
        );
    }
}
