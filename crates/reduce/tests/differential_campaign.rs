//! The three tiers of reduction on random closed terms, at the scale of a
//! campaign.
//!
//! The terms come from four families ([`campaign::Family`]): small terms
//! drawn uniformly; terms with runs of more than 63 binders, made for the
//! machine's record of which bindings code can use; the corpus's own terms
//! and normal forms applied to each other; and the library's linked
//! components applied to small encoded arguments, which is where real
//! programs live. Each family has its fuel, and normal order is given ten
//! times as much and judges the rest:
//!
//! * the specification, wherever the term is small enough for it, takes as
//!   many steps as normal order to the same normal form, and runs out
//!   where it runs out;
//! * every engine that reaches a normal form reaches the same one:
//!   applicative order, the machine under each of its ten options, and
//!   normal order carrying on from where call by value stops;
//! * call by name takes normal order's first steps: where it stops is where
//!   normal order has come after as many;
//! * the machine finishes wherever normal order does, in no more
//!   beta-steps, and in no more with closed subterms shared than without.
//!   When memory is reclaimed changes neither its result nor its
//!   beta-steps, instructions and thunks, nor the term a run out of fuel
//!   shows;
//! * no engine finishes where normal order runs out of ten times its fuel.
//!   Normal order can be slow without being wrong, since copying an
//!   argument instead of sharing it can cost exponentially many steps, so
//!   such a finish is held to normal order with a hundred times the fuel
//!   and must be confirmed by it.
//!
//! # The campaign
//!
//! In the suite every property runs on a few dozen terms. The campaign
//! runs them on as many as `PROPTEST_CASES` asks for, one family at a time
//! so that each gets its share:
//!
//! ```sh
//! for family in uniform deep pieces programs; do
//!   PROPTEST_CASES=20000 nice -n 19 cargo test --release -p lambda-reduce \
//!     --test differential_campaign -- "${family}_"
//! done
//! ```
//!
//! What the campaign finds is minimised by proptest and kept in [`FOUND`],
//! which every run of the suite checks again.

mod campaign;

use campaign::judge::{self, Run};
use campaign::options::{self, POLICIES, SHARING, Work};
use campaign::{Family, Recipe, Sample, configuration, describe};
use lambda_reduce::machine::Machine;
use lambda_reduce::specification::{self, SizeLimit, Unfinished};
use lambda_reduce::{Fuel, MachineMetrics, MachineOptions, Strategy};
use lambda_term::analysis::measure;
use lambda_term::{Index, TermId, TermStore};
use proptest::prelude::*;
use proptest::strategy::{Strategy as _, ValueTree as _};
use proptest::test_runner::TestCaseError;

/// What the campaign has found, as (family, term, lesson): each term in
/// the named notation, with the components of the library by name.
const FOUND: [(Family, &str, &str); 0] = [];

/// How many times the family's fuel normal order is given before a finish
/// it cannot match counts against the engine that finished.
const PATIENCE: u64 = 100;

/// The largest tree the specification carries on with.
const SPECIFICATION_NODES: usize = 3_000;

/// The most work the specification is given, as nodes of the term times
/// steps: it copies the whole tree at every step.
const SPECIFICATION_WORK: u64 = 3_000_000;

/// What one term showed, for the test that the families are worth the
/// campaign.
#[derive(Clone, Copy, Default, Debug)]
struct Findings {
    /// Normal order's beta-steps, if it finished.
    normal_order_steps: Option<u64>,
    /// Whether the specification was run.
    specified: bool,
    /// Whether the machine finished.
    machine_finished: bool,
    /// The collections of the machine sharing closed subterms and
    /// collecting as often as possible.
    collections: u64,
    /// Whether normal order needed more than ten times the fuel to confirm
    /// what another engine found.
    confirmed_with_patience: bool,
}

/// The normal forms the engines claim, which must all be one.
#[derive(Default)]
struct Claims {
    first: Option<(String, TermId)>,
}

impl Claims {
    fn add(&mut self, store: &TermStore, engine: &str, normal_form: TermId) -> Result<(), String> {
        match &self.first {
            None => self.first = Some((engine.to_owned(), normal_form)),
            Some((_, claimed)) if *claimed == normal_form => {}
            Some((other, claimed)) => {
                return Err(format!(
                    "{engine} reaches {} where {other} reaches {}",
                    describe(store, normal_form),
                    describe(store, *claimed)
                ));
            }
        }
        Ok(())
    }
}

/// Where a machine stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct MachineRun {
    /// The normal form, if it finished.
    result: Option<TermId>,
    /// What the run did.
    metrics: MachineMetrics,
    /// The term it shows, if it ran out of fuel.
    paused_at: Option<TermId>,
}

fn run_machine(
    store: &mut TermStore,
    term: TermId,
    options: MachineOptions,
    fuel: u64,
) -> Result<MachineRun, String> {
    let name = options::name(options);
    let mut machine =
        Machine::new(store, term, options).map_err(|error| format!("{name}: {error}"))?;
    let outcome =
        machine.run(store, Fuel::steps(fuel)).map_err(|error| format!("{name}: {error}"))?;
    let paused_at = match outcome.finished() {
        Some(_) => None,
        None => Some(
            machine
                .snapshot(store)
                .map_err(|error| format!("{name} paused cannot be shown: {error}"))?
                .term,
        ),
    };
    Ok(MachineRun { result: outcome.finished(), metrics: *machine.metrics(), paused_at })
}

/// Checks every engine on the term of `sample`, a term of `family`,
/// against normal order.
fn check(sample: &mut Sample, family: Family) -> Result<Findings, String> {
    let Sample { store, term, beyond_normal_order, .. } = sample;
    let (store, term) = (store, *term);
    let mut findings = Findings::default();
    let mut claims = Claims::default();
    let fuel = family.fuel();
    let judge_fuel = 10 * fuel;
    let (reference, path) = judge::normal_order_path(store, term, judge_fuel);
    if let Run::Stopped { term: normal_form, beta_steps } = reference {
        claims.add(store, "normal order", normal_form)?;
        findings.normal_order_steps = Some(beta_steps);
    }
    findings.specified = check_specification(store, term, reference, judge_fuel, &mut claims)?;

    // The engines that reach a normal form within the family's fuel.
    let mut finishers = Vec::new();
    let eager_fuel = family.eager_fuel();
    if let Run::Stopped { term: normal_form, .. } =
        judge::run(Strategy::ApplicativeOrder, store, term, eager_fuel)
    {
        claims.add(store, "applicative order", normal_form)?;
        finishers.push("applicative order".to_owned());
    }
    check_call_by_name(store, term, fuel, reference, &path)?;
    if let Run::Stopped { term: value, .. } =
        judge::run(Strategy::CallByValue, store, term, eager_fuel)
    {
        if let Run::Stopped { term: normal_form, .. } =
            judge::normal_order(store, value, judge_fuel)
        {
            claims.add(store, "normal order after call by value", normal_form)?;
        }
    }

    let machine_fuel = match reference {
        Run::Stopped { beta_steps, .. } => beta_steps.max(fuel),
        Run::OutOfFuel | Run::TooLarge => fuel,
    };
    let mut steps_to_finish = [None; SHARING.len()];
    for (sharing, steps) in SHARING.into_iter().zip(&mut steps_to_finish) {
        let mut first: Option<(MachineOptions, MachineRun)> = None;
        for collection in POLICIES {
            let options = MachineOptions { share_closed_subterms: sharing, collection };
            let name = options::name(options);
            let run = run_machine(store, term, options, machine_fuel)?;
            if let Some(normal_form) = run.result {
                claims.add(store, &name, normal_form)?;
            }
            if let Some((first_options, first_run)) = &first {
                // When memory is reclaimed makes no difference.
                if run.result != first_run.result
                    || Work::of(&run.metrics) != Work::of(&first_run.metrics)
                    || run.paused_at != first_run.paused_at
                {
                    return Err(format!(
                        "{name} and {} differ: {run:?} against {first_run:?}",
                        options::name(*first_options)
                    ));
                }
                continue;
            }
            if let Run::Stopped { beta_steps, .. } = reference {
                if run.result.is_none() {
                    return Err(format!(
                        "{name} does not finish in the {beta_steps} steps normal order takes"
                    ));
                }
                if run.metrics.beta_steps > beta_steps {
                    return Err(format!(
                        "{name} takes {} beta-steps where normal order takes {beta_steps}",
                        run.metrics.beta_steps
                    ));
                }
            }
            if run.result.is_some() {
                *steps = Some(run.metrics.beta_steps);
                findings.machine_finished = true;
                if run.metrics.beta_steps <= fuel {
                    finishers.push(name);
                }
            }
            if sharing {
                findings.collections = run.metrics.collections;
            }
            first = Some((options, run));
        }
    }
    // Sharing closed subterms never adds a beta-step.
    match steps_to_finish {
        [Some(shared), Some(unshared)] if shared > unshared => {
            return Err(format!(
                "the machine takes {shared} beta-steps sharing closed subterms and {unshared} \
                 without"
            ));
        }
        [None, Some(unshared)] => {
            return Err(format!(
                "the machine finishes in {unshared} beta-steps without sharing closed subterms, \
                 and not at all with"
            ));
        }
        _ => {}
    }

    // No engine finishes where normal order runs out, unless the term is
    // known to be beyond it.
    if reference == Run::OutOfFuel && !finishers.is_empty() && !*beyond_normal_order {
        match judge::normal_order(store, term, PATIENCE * fuel) {
            Run::Stopped { term: normal_form, .. } => {
                claims.add(store, "normal order with more fuel", normal_form)?;
                findings.confirmed_with_patience = true;
            }
            Run::OutOfFuel => {
                return Err(format!(
                    "{} finish within {fuel} steps where normal order runs out of {}",
                    finishers.join(" and "),
                    PATIENCE * fuel
                ));
            }
            Run::TooLarge => {}
        }
    }
    Ok(findings)
}

/// The specification on `term`, where it is small enough: whether it ran.
fn check_specification(
    store: &mut TermStore,
    term: TermId,
    reference: Run,
    judge_fuel: u64,
    claims: &mut Claims,
) -> Result<bool, String> {
    let nodes = measure(store, term).tree_nodes;
    let steps = match reference {
        Run::Stopped { beta_steps, .. } => beta_steps,
        Run::OutOfFuel | Run::TooLarge => judge_fuel,
    };
    if nodes > SPECIFICATION_NODES as u64 || nodes.saturating_mul(steps.max(1)) > SPECIFICATION_WORK
    {
        return Ok(false);
    }
    let tree = store.extract_tree(term);
    let limit = SizeLimit::nodes(SPECIFICATION_NODES);
    match (specification::normalize(&tree, Fuel::steps(steps), limit), reference) {
        (Ok(normalized), _) => {
            let normal_form = store.insert_tree(&normalized.tree);
            claims.add(store, "the specification", normal_form)?;
            match reference {
                Run::Stopped { beta_steps, .. } if beta_steps == normalized.beta_steps => {}
                Run::Stopped { beta_steps, .. } => {
                    return Err(format!(
                        "the specification takes {} steps where normal order takes {beta_steps}",
                        normalized.beta_steps
                    ));
                }
                Run::OutOfFuel => {
                    return Err(format!(
                        "the specification finishes in {} steps where normal order runs out of \
                         {steps}",
                        normalized.beta_steps
                    ));
                }
                Run::TooLarge => {}
            }
        }
        (Err(Unfinished::OutOfFuel { .. }), Run::Stopped { beta_steps, .. }) => {
            return Err(format!(
                "the specification runs out of the {beta_steps} steps normal order finishes in"
            ));
        }
        (Err(Unfinished::OutOfFuel { .. } | Unfinished::TooLarge { .. }), _) => {}
    }
    Ok(true)
}

/// Call by name takes normal order's first steps: it stops where normal
/// order's `path` has come after as many.
fn check_call_by_name(
    store: &mut TermStore,
    term: TermId,
    fuel: u64,
    reference: Run,
    path: &[TermId],
) -> Result<(), String> {
    let Run::Stopped { term: head_normal, beta_steps: taken } =
        judge::run(Strategy::CallByName, store, term, fuel)
    else {
        return Ok(());
    };
    match path.get(taken as usize) {
        Some(&on_the_way) if on_the_way == head_normal => Ok(()),
        None if reference == Run::TooLarge => Ok(()),
        on_the_way => Err(format!(
            "call by name stops after {taken} steps at {}, where normal order has come to {}",
            describe(store, head_normal),
            on_the_way
                .map_or_else(|| format!("its end, {reference:?}"), |term| describe(store, *term))
        )),
    }
}

/// Runs [`check`] on a term of `family` made from `recipe`.
fn holds(family: Family, recipe: &Recipe) -> Result<Findings, TestCaseError> {
    let mut sample = recipe.sample();
    check(&mut sample, family)
        .map_err(|failure| TestCaseError::fail(format!("{failure}\nthe term: {}", sample.text)))
}

proptest! {
    #![proptest_config(configuration(64))]

    #[test]
    fn uniform_terms_reach_one_normal_form_by_every_engine(recipe in Family::Uniform.recipes()) {
        holds(Family::Uniform, &recipe)?;
    }

    #[test]
    fn deep_terms_reach_one_normal_form_by_every_engine(recipe in Family::Deep.recipes()) {
        holds(Family::Deep, &recipe)?;
    }
}

proptest! {
    #![proptest_config(configuration(16))]

    #[test]
    fn pieces_of_the_corpus_reach_one_normal_form_by_every_engine(
        recipe in Family::Pieces.recipes(),
    ) {
        holds(Family::Pieces, &recipe)?;
    }
}

proptest! {
    // A program that does not finish costs normal order ten thousand steps
    // on a term of thousands of nodes.
    #![proptest_config(configuration(8))]

    #[test]
    fn programs_reach_one_normal_form_by_every_engine(recipe in Family::Programs.recipes()) {
        holds(Family::Programs, &recipe)?;
    }
}

#[test]
fn every_term_that_taught_the_campaign_something_reaches_one_normal_form_by_every_engine() {
    for (family, text, lesson) in FOUND {
        if let Err(failure) = check(&mut campaign::read(text), family) {
            panic!("{lesson}: {failure}\nthe term: {text}");
        }
    }
}

/// The indices a closure in a wide environment uses, where it is wide
/// enough: both sides of 63, where the machine's record of the variables
/// code uses changes from exact to one bit for all beyond.
const WIDE_INDICES: [u32; 12] = [0, 1, 31, 32, 61, 62, 63, 64, 65, 66, 126, 127];

/// The widths of the environments: functions of this many arguments.
const WIDE_ARITIES: [u32; 5] = [63, 64, 65, 66, 128];

#[test]
fn every_binding_of_a_wide_environment_reaches_the_code_that_uses_it() {
    let mut checked = 0;
    for arity in WIDE_ARITIES {
        let reachable = || WIDE_INDICES.into_iter().filter(move |&index| index < arity);
        for first in reachable().chain([arity - 1]) {
            for second in [0, 62, 63, 64, arity - 1].into_iter().filter(|&index| index < arity) {
                for term_of in [wide_and_applied, wide_and_selected, wide_and_read_back] {
                    let mut store = TermStore::new();
                    let term = term_of(&mut store, arity, first, second);
                    let mut sample = Sample::described(store, term, false);
                    if let Err(failure) = check(&mut sample, Family::Deep) {
                        panic!("{failure}\nthe term: {}", sample.text);
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 600, "{checked} terms checked");
}

/// `λs. s xᵢ xⱼ` under the binders of a function of `arity` arguments:
/// a closure that keeps two bindings of its environment and needs no
/// other.
fn wide_closure(store: &mut TermStore, first: u32, second: u32) -> TermId {
    let handler = store.var(Index::ZERO);
    let first = store.var(Index::new(first + 1));
    let second = store.var(Index::new(second + 1));
    let body = store.app_many(handler, [first, second]);
    store.abs(body)
}

/// A function of `arity` arguments applied to the Church numerals from
/// zero, whose body is `body`.
fn applied_to_numerals(store: &mut TermStore, arity: u32, body: TermId) -> TermId {
    let function = store.abs_many(arity, body);
    let numerals: Vec<TermId> =
        (0..arity).map(|value| lambda_term::testing::church_numeral(store, value)).collect();
    store.app_many(function, numerals)
}

/// `(λx₀ … xₙ. (λy. y) (λs. s xᵢ xⱼ)) 0 1 … n`: the closure passes through
/// a beta-step, and a collection, before it is read back.
fn wide_and_applied(store: &mut TermStore, arity: u32, first: u32, second: u32) -> TermId {
    let closure = wide_closure(store, first, second);
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    let body = store.app(identity, closure);
    applied_to_numerals(store, arity, body)
}

/// `(λx₀ … xₙ. (λp. p (λu v. v)) (λs. s xᵢ xⱼ)) 0 1 … n`: the closure is
/// taken apart, and the binding it selects looked up from what a
/// collection kept.
fn wide_and_selected(store: &mut TermStore, arity: u32, first: u32, second: u32) -> TermId {
    let closure = wide_closure(store, first, second);
    let second_of_two = {
        let variable = store.var(Index::ZERO);
        store.abs_many(2, variable)
    };
    let pair = store.var(Index::ZERO);
    let selection = store.app(pair, second_of_two);
    let selector = store.abs(selection);
    let body = store.app(selector, closure);
    applied_to_numerals(store, arity, body)
}

/// `λx₀ … xₙ. (λy. y) (λs. s xᵢ xⱼ)`: the bindings are the machine's own
/// variables for the binders it reads back under.
fn wide_and_read_back(store: &mut TermStore, arity: u32, first: u32, second: u32) -> TermId {
    let closure = wide_closure(store, first, second);
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    let body = store.app(identity, closure);
    store.abs_many(arity, body)
}

/// A fixed sample of each family's terms, with what they showed.
fn survey(family: Family, size: usize) -> Vec<Findings> {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let recipes = family.recipes();
    (0..size)
        .map(|_| {
            let recipe = recipes.new_tree(&mut runner).expect("a recipe is drawn").current();
            holds(family, &recipe).unwrap_or_else(|failure| panic!("{failure}"))
        })
        .collect()
}

#[test]
fn every_family_gives_terms_worth_reducing() {
    for family in Family::ALL {
        let start = std::time::Instant::now();
        let findings = survey(family, 32);
        let elapsed = start.elapsed();
        let count =
            |test: fn(&Findings) -> bool| findings.iter().filter(|found| test(found)).count();
        let long = count(|found| found.normal_order_steps.is_some_and(|steps| steps >= 3));
        let unfinished = count(|found| found.normal_order_steps.is_none());
        let specified = count(|found| found.specified);
        let collected = count(|found| found.collections > 0);
        let patient = count(|found| found.confirmed_with_patience);
        println!(
            "{family:?}: of {} terms {long} take three steps or more, {unfinished} are not \
             finished, {specified} are specified, {collected} are collected, {patient} needed \
             patience, in {elapsed:.1?}",
            findings.len()
        );
    }
}
