//! The machine paused anywhere shows a term on the way, at the scale of a
//! campaign: the faithfulness principle of `AGENTS.md`, that whatever an
//! engine is doing, its state decodes to an actual lambda term.
//!
//! A term of one of the four families ([`campaign::Family`]) runs on the
//! machine in slices of random small fuel, under each of the machine's ten
//! options: closed subterms shared and not, with collections from as often
//! as possible to never. At every pause the machine is asked for a
//! [`reduct`](lambda_reduce::Machine::reduct), and
//!
//! * the reduct decodes, to a closed term that still has a redex;
//! * normal order reduces the term shown at the first and at the last
//!   pause of a run to no normal form but the one normal order reaches
//!   from the start, wherever it reaches one within ten times the family's
//!   fuel. The term shown has lost the machine's sharing and can take
//!   normal order longer, so running out from a pause is no failure.
//!   Where normal order runs out from the start, and the machine finishes
//!   all the same, the plainest machine (sharing nothing a beta-step does
//!   not, and never collecting) carries on from the pause to the same end,
//!   if it gets there within ten times the fuel;
//! * the pauses at the same beta-steps show the same terms whenever memory
//!   is reclaimed, since a collection may free only what nothing can
//!   reach: a binding freed while still in use shows up here first;
//! * the run that paused ends where the run that did not ends, with every
//!   count the same.
//!
//! A run pauses at most 24 times, within its first 64 beta-steps, after
//! slices of one to six beta-steps stretched by a stride of one, two or
//! four, and then runs on to the end. A reduct is faithful but not
//! frugal (`decoding_growth.rs`; the shared form is, and `shared_form.rs`
//! runs the families on it): what it builds, and the time it takes, are
//! not bounded by the machine's state or by the effort it counts, and grow
//! fast with the beta-steps behind the pause. So the pauses are the
//! early ones of a run, and a run that shows a term of more than 50,000
//! new nodes pauses no more. Nor is the term shown cheap to run: it has
//! lost the machine's sharing, and the machine resumed from it can need
//! millions of instructions before its next beta-step, so the machine is
//! resumed only from a term of at most 65,536 nodes as a tree.
//!
//! Neither engine counts all it does. A step of normal order can search
//! far for its redex, at a millisecond a step on terms the machine
//! reduces in microseconds, so only the first and the last pause of a run
//! are judged by a run of their own. And the machine's read-back of a
//! normal form takes no fuel and no limit, so a term on which normal order
//! or applicative order outgrows the store's limit at a term of more than
//! 2^24 nodes as a tree, whose normal form may be beyond any read-back, is
//! not run on the machine at all. Nor does the read-back count all it
//! does within the fuel: it moves a normal form it has read before to
//! another depth without an instruction (`read_back_cost.rs`), which can
//! take a run of a thousand beta-steps a minute. A run that adds to the
//! store far more nodes than it counts instructions
//! ([`judge::outruns_its_count`]) ends the case.
//!
//! Every case counts what it spends, in beta-steps, instructions, nodes
//! added to the store and decoding tasks, and fails beyond a budget that
//! follows from its family's fuel ([`budget`]): a round of so many cases
//! has a size known in advance in all that the machine counts. What a
//! reduct does beyond its effort is not counted, and the horizon is what
//! keeps it small.
//!
//! # The campaign
//!
//! In the suite every property runs on a few dozen terms. The campaign
//! runs them on as many as `PROPTEST_CASES` asks for, one family to a
//! process, with `--nocapture` so that the watch ([`campaign::watch`]) can
//! say where a round is:
//!
//! ```sh
//! run() { PROPTEST_CASES=$2 nice -n 19 cargo test --release -p lambda-reduce \
//!   --test faithfulness_campaign -- --nocapture "$1_"; }
//! run uniform 200000 & run deep 200000 & run pieces 10000 & run programs 8000 & wait
//! ```
//!
//! A round of that size took about seven minutes at the lowest priority on
//! the shared build machine, under a load of twenty to thirty threads; the
//! pieces vary most with the cases drawn, from under half a minute to four
//! minutes for five thousand of them.
//!
//! What the campaign finds is minimised by proptest and kept in [`FOUND`],
//! which every run of the suite checks again.

mod campaign;

use std::collections::HashSet;

use campaign::effort::Effort;
use campaign::judge::{self, Run};
use campaign::options::{self, NEVER, POLICIES, SHARING};
use campaign::{Family, Recipe, Sample, configuration, describe};
use lambda_reduce::machine::{Machine, MachineError};
use lambda_reduce::{Fuel, MachineOptions, ReadBackLimit};
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};
use proptest::prelude::*;
use proptest::strategy::ValueTree as _;
use proptest::test_runner::TestCaseError;

/// What the campaign has found, as (family, term, slices, lesson): each
/// term in the named notation, with the components of the library by name.
const FOUND: [(Family, &str, &[u64], &str); 5] = [
    (
        Family::Deep,
        "λa b c d e f g h i j k l m n o p q r s t u v w x y z a1 b1 c1 d1 e1 f1 g1 h1 i1 j1 k1 \
         l1 m1 n1 o1 p1 q1 r1 s1 t1 u1 v1 w1 x1 y1 z1 a2 b2 c2 d2 e2 f2 g2 h2 i2. (λj2. j2) \
         ((λj2. j2 (j2 j2)) ((λj2. j2 (j2 j2)) (λj2 k2 l2 m2 n2 o2 p2 q2 r2 s2 t2 u2 v2 w2 x2 \
         y2 z2 a3 b3 c3 d3 e3 f3 g3 h3 i3 j3 k3 l3 m3 n3 o3 p3 q3 r3 s3 t3 u3 v3 w3 x3 y3 z3 a4 \
         b4 c4 d4 e4 f4 g4 h4 i4 j4 k4 l4 m4 n4 o4 p4 q4 r4 s4 t4 u4 v4. (λw4. w4) ((λw4 x4 y4 \
         z4 a5 b5 c5 d5 e5 f5 g5 h5 i5 j5 k5 l5 m5 n5 o5 p5 q5 r5 s5 t5 u5 v5 w5 x5 y5 z5 a6 b6 \
         c6 d6 e6 f6 g6 h6 i6 j6 k6 l6 m6 n6 o6 p6 q6 r6 s6 t6 u6 v6 w6 x6 y6 z6 a7 b7 c7 d7 e7 \
         f7 g7 h7. (λi7 j7 k7 l7 m7 n7 o7 p7 q7 r7 s7 t7 u7 v7 w7 x7 y7 z7 a8 b8 c8 d8 e8 f8 g8 \
         h8 i8 j8 k8 l8 m8 n8 o8 p8 q8 r8 s8 t8 u8 v8 w8 x8 y8 z8 a9 b9 c9 d9 e9 f9 g9 h9 i9 j9 \
         k9 l9 m9 n9 o9 p9 q9 r9 s9. s9) j2 k2 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 a h7 h7 h7 \
         h7 h7 k2 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 k2 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 \
         h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7 h7) v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 \
         v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 \
         v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4 v4))))",
        &[4, 10, 12],
        "the term shown after four beta-steps has lost the machine's sharing, and normal order \
         outgrows the store from it where it does not from the start: only another normal form \
         contradicts a pause",
    ),
    (
        Family::Pieces,
        "(λa b. a a b) ((λa b c d. a c (b c d)) (λa b. b) (λa b. a (a (a (a b))))) (λa. (λb. b (λc. \
         b (λd. b))) a)",
        &[2, 4, 3],
        "four to the fourth applications of a function that uses its argument three times: the \
         machine's read-back of the normal form ran on without end, so a term on which normal \
         order outgrows the store at a vast tree is not run on the machine",
    ),
    (
        Family::Deep,
        "(λa. a (a a)) (λa b. (λc. c (c c)) ((λc. (λd. d (d a)) ((λd. d (d b)) a)) (λc. (λd. d \
         (d a)) ((λd. d (d c)) a ((λd e f g h i j k l m n o p q r s t u v w x y z a1 b1 c1 d1 e1 \
         f1 g1 h1 i1 j1 k1 l1 m1 n1 o1 p1 q1 r1 s1 t1 u1 v1 w1 x1 y1 z1 a2 b2 c2 d2 e2 f2 g2 h2 \
         i2 j2 k2 l2 m2. h1) c b c b a b a c a a a b b a b a a b b b a a a b a a a a b a a a a b \
         c a c a c c a a a b a a b c c c c c c c c c c c c c c c)) c)))",
        &[4, 6, 2, 4],
        "the term a reduct shows has lost the machine's sharing, and the machine resumed from \
         it after 74 beta-steps exhausted memory: it is resumed only from a term small as a tree",
    ),
    (
        Family::Uniform,
        "λa. (λb. b b) (λb c. b b ((λd e. d) (λd e f. c) (λd. (λe f. d) ((λe f g. c ((λh i j. j j) \
         ((λh. h) (λh. h) c g) g)) d d)) c)) a a a",
        &[12, 8, 16, 8, 4],
        "a reduct takes time far beyond the decoding it counts, and more with every step \
         behind it: a run pauses only early",
    ),
    (
        Family::Pieces,
        "(λa b c d. a b (a d c)) ((λa b c. (λd e. e d) (λd. d) (a (λd. (λe f. f e) (d b)) (λd. \
         c))) (λa b. a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a \
         (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a (a b))))))))))))))))))))))))))))))))))))))))))) \
         (λa. a (λb. b ((λc. c) (λc. c))) ((λb c. b) a ((λb. b b) (λb. b b))))",
        &[24, 20, 12],
        "the machine resumed from a pause exhausted memory: it is resumed only from a term small \
         as a tree",
    ),
];

/// The most pauses a run makes: after them it runs on to the end at once.
const PAUSES: usize = 24;

/// The largest term shown, in nodes of its tree, that the machine is
/// resumed from. The term has lost the machine's sharing, and lives on
/// only as the store's sharing of identical subterms: the machine pays for
/// it by its tree, which can be astronomical where the graph is small.
const RESUMABLE_TREE_NODES: u64 = 1 << 16;

/// The last beta-step after which a run may pause. A reduct takes time,
/// and builds terms, that grow fast with the steps behind it, beyond what
/// its effort counts and what the machine's state would suggest.
const HORIZON: u64 = 64;

/// The most nodes one reduct may add to the store before a run stops
/// pausing. What a reduct builds is not bounded by the machine's state,
/// and on some programs grows exponentially with the beta-steps behind the
/// pause, so the pauses that are shown are the early ones.
const REDUCT_NODES: u64 = 50_000;

/// The slices of fuel a run is cut into: small, because most terms of the
/// uniform family take only a few steps, and stretched by a stride of one,
/// two or four so that the pauses of a longer run reach further.
fn slices() -> impl proptest::strategy::Strategy<Value = Vec<u64>> {
    let stride = prop_oneof![Just(1_u64), Just(2), Just(4)];
    (proptest::collection::vec(1_u64..=6, 1..6), stride)
        .prop_map(|(slices, stride)| slices.into_iter().map(|slice| slice * stride).collect())
}

/// The beta-steps after which a run of `fuel` pauses: the slices one after
/// another, as often as it takes, at most [`PAUSES`] of them and none after
/// [`HORIZON`].
fn pause_points(slices: &[u64], fuel: u64) -> Vec<u64> {
    slices
        .iter()
        .cycle()
        .scan(0, |reached, slice| {
            *reached += slice;
            Some(*reached)
        })
        .take_while(|&point| point < fuel && point <= HORIZON)
        .take(PAUSES)
        .collect()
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
    /// What checking it cost.
    effort: Effort,
    /// Pauses, over every option.
    pauses: usize,
    /// Distinct terms shown at a pause and confirmed by normal order.
    confirmed: usize,
    /// The collections of the machine sharing closed subterms and
    /// collecting as often as possible.
    collections: u64,
    /// Whether a reduct outgrew [`REDUCT_NODES`], and the run stopped
    /// pausing there.
    cut_short: bool,
    /// Whether normal or applicative order outgrew the store's limit at a
    /// vast tree, and the machine was not run ([`judge::explodes`]).
    explosive: bool,
    /// Whether the machine's first run read back far more than it counted,
    /// and the machine was run no more ([`judge::outruns_its_count`]).
    outrun: bool,
}

/// The most a case of `family` may cost. Normal order runs from the start
/// and from each distinct pause, and the plainest machine from each pause,
/// at ten times the family's fuel; each of the ten options runs twice,
/// whole and paused, on no more. The nodes are a stepper's growth per run
/// of normal order and the reducts' budget with room for the last to
/// overshoot it.
const fn budget(family: Family) -> Effort {
    let fuel = 10 * family.fuel();
    // The pauses of the ten options show at most the terms of the first
    // option of each setting of sharing, and the first and the last of
    // those are run on, by normal order or by the machine.
    let pauses = 2 * PAUSES as u64;
    let judged = 2 * 2;
    let machine_runs = 2 * 10 + judged;
    Effort {
        beta_steps: (1 + 2 * 10 + judged) * fuel + family.eager_fuel(),
        instructions: machine_runs * (100 * fuel + 16 * RESUMABLE_TREE_NODES),
        nodes: (2 + judged) * judge::GROWTH as u64 + pauses * 4 * REDUCT_NODES,
        decoding: 10 * PAUSES as u64 * 4 * REDUCT_NODES,
    }
}

/// Checks every pause of the machine on the term of `sample`, a term of
/// `family`, cut into `slices`, within the budget of the family.
fn check(sample: &mut Sample, family: Family, slices: &[u64]) -> Result<Findings, String> {
    let (store, term) = (&mut sample.store, sample.term);
    let start = store.len();
    let mut findings = check_pauses(store, term, family, slices)?;
    findings.effort.nodes = (store.len() - start) as u64;
    findings.effort = findings.effort.check(budget(family))?;
    Ok(findings)
}

/// [`check`] without the budget.
fn check_pauses(
    store: &mut TermStore,
    term: TermId,
    family: Family,
    slices: &[u64],
) -> Result<Findings, String> {
    let mut findings = Findings::default();
    let effort = &mut findings.effort;
    let fuel = family.fuel();
    let reference = judge::normal_order(store, term, 10 * fuel, effort);
    let eager = lambda_reduce::Strategy::ApplicativeOrder;
    let applicative = judge::run(eager, store, term, family.eager_fuel(), effort);
    if judge::explodes(store, reference) || judge::explodes(store, applicative) {
        findings.explosive = true;
        return Ok(findings);
    }
    let machine_fuel = match reference {
        Run::Stopped { beta_steps, .. } => beta_steps.max(fuel),
        Run::OutOfFuel | Run::TooLarge { .. } => fuel,
    };
    let mut seen = HashSet::new();
    for sharing in SHARING {
        // The first policy decides where the runs pause; the others pause
        // at the same steps and must show the same terms.
        let mut points = pause_points(slices, machine_fuel);
        let mut first: Option<(MachineOptions, Vec<Pause>)> = None;
        for collection in POLICIES {
            let options = MachineOptions { share_closed_subterms: sharing, collection };
            let name = options::name(options);
            let fail = |error: MachineError| format!("{name}: {error}");
            let mut whole = Machine::new(store, term, options).map_err(fail)?;
            let before = store.len();
            let result = whole
                .run(store, Fuel::steps(machine_fuel), ReadBackLimit::DEFAULT)
                .map_err(fail)?
                .finished();
            effort.machine(whole.metrics());
            if judge::outruns_its_count(store.len() - before, whole.metrics()) {
                findings.outrun = true;
                return Ok(findings);
            }

            let mut paused = Machine::new(store, term, options).map_err(fail)?;
            let mut pauses = Vec::new();
            for &point in &points {
                let slice = point - paused.metrics().beta_steps;
                if paused
                    .run(store, Fuel::steps(slice), ReadBackLimit::DEFAULT)
                    .map_err(fail)?
                    .is_finished()
                {
                    break;
                }
                if paused.metrics().beta_steps != point {
                    return Err(format!(
                        "{name} runs out of fuel after {:?}, not {point} beta-steps",
                        paused.metrics()
                    ));
                }
                let before = store.len();
                let reduct = paused.reduct(store).map_err(|error| {
                    format!("{name} paused after {point} beta-steps cannot be shown: {error}")
                })?;
                effort.decoding += reduct.effort;
                pauses.push(Pause { beta_steps: point, term: reduct.term });
                if first.is_none() && (store.len() - before) as u64 > REDUCT_NODES {
                    findings.cut_short = true;
                    break;
                }
            }
            if first.is_none() {
                points.truncate(pauses.len());
            }
            let left = machine_fuel - paused.metrics().beta_steps;
            paused.run(store, Fuel::steps(left), ReadBackLimit::DEFAULT).map_err(fail)?;
            effort.machine(paused.metrics());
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
            findings.pauses += pauses.len();
            if sharing && collection == POLICIES[0] {
                findings.collections = whole.metrics().collections;
            }
            for (position, pause) in pauses.iter().enumerate() {
                if seen.insert(pause.term) {
                    check_pause(store, *pause, &name)?;
                    if position == 0 || position + 1 == pauses.len() {
                        findings.confirmed += usize::from(judge_pause(
                            store, *pause, reference, result, fuel, &name, effort,
                        )?);
                    }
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

/// Checks that the term shown at `pause` is one on the way.
fn check_pause(store: &TermStore, pause: Pause, name: &str) -> Result<(), String> {
    let Pause { beta_steps, term } = pause;
    let shown = || format!("{name} paused after {beta_steps} beta-steps shows");
    if !store.is_closed(term) {
        return Err(format!("{} an open term: {}", shown(), describe(store, term)));
    }
    if !store.has_redex(term) {
        return Err(format!("{} a normal form, and goes on: {}", shown(), describe(store, term)));
    }
    Ok(())
}

/// Checks that the term shown at `pause` comes to the end the run comes
/// to: whether normal order confirmed it.
fn judge_pause(
    store: &mut TermStore,
    pause: Pause,
    reference: Run,
    result: Option<TermId>,
    fuel: u64,
    name: &str,
    effort: &mut Effort,
) -> Result<bool, String> {
    let Pause { beta_steps, term } = pause;
    let shown = || format!("{name} paused after {beta_steps} beta-steps shows");
    match reference {
        Run::Stopped { term: normal_form, .. } => {
            match judge::normal_order(store, term, 10 * fuel, effort) {
                Run::Stopped { term: reached, .. } if reached == normal_form => Ok(true),
                Run::Stopped { term: reached, .. } => Err(format!(
                    "{} {}, from which normal order comes to {}, not to {}",
                    shown(),
                    describe(store, term),
                    describe(store, reached),
                    describe(store, normal_form)
                )),
                // The term shown has lost the machine's sharing, and can
                // take normal order longer than the term it came from.
                Run::OutOfFuel | Run::TooLarge { .. } => Ok(false),
            }
        }
        Run::OutOfFuel | Run::TooLarge { .. } => {
            // Only what the machine finishes with can be contradicted. Normal
            // order did not get there from the start, and from a pause it
            // would spend its fuel in vain; the plainest machine, which
            // shares nothing a beta-step does not and never collects, does,
            // where the term shown is small as a tree.
            let Some(result) = result else {
                return Ok(false);
            };
            if measure(store, term).tree_nodes > RESUMABLE_TREE_NODES {
                return Ok(false);
            }
            let plain = MachineOptions { share_closed_subterms: false, collection: NEVER };
            let mut machine = Machine::new(store, term, plain)
                .map_err(|error| format!("{}: {error}", options::name(plain)))?;
            let reached = machine
                .run(store, Fuel::steps(10 * fuel), ReadBackLimit::DEFAULT)
                .map_err(|error| format!("{}: {error}", options::name(plain)))?
                .finished();
            effort.machine(machine.metrics());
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
    let _watched = campaign::watch(&format!("{recipe:?} in slices {slices:?}"));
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
        let cut_short = findings.iter().filter(|found| found.cut_short).count();
        let explosive = findings.iter().filter(|found| found.explosive).count();
        let outrun = findings.iter().filter(|found| found.outrun).count();
        let most = findings.iter().fold(Effort::default(), |most, found| Effort {
            beta_steps: most.beta_steps.max(found.effort.beta_steps),
            instructions: most.instructions.max(found.effort.instructions),
            nodes: most.nodes.max(found.effort.nodes),
            decoding: most.decoding.max(found.effort.decoding),
        });
        println!(
            "{family:?}: of {} terms {paused} pause, {confirmed} have a pause confirmed by normal \
             order, {collected} are collected, {cut_short} stop pausing at a large reduct, \
             {explosive} outgrow the store, {outrun} outrun the machine's count; at most {most:?} against a budget of {:?}, in {:.1?}",
            findings.len(),
            budget(family),
            start.elapsed()
        );
        assert!(paused > 0, "no term of {} pauses", findings.len());
        assert!(
            collected + explosive + outrun == findings.len(),
            "{collected} of {} terms are collected",
            findings.len()
        );
    }
}
