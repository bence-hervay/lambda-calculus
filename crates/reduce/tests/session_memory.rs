//! A session's memory follows what its roots reach: a long run of entering,
//! applying, normalising and releasing that holds a bounded set of roots
//! stays within a bound on the nodes of its store, the instructions of its
//! program and the entries of its table of roots, under a fixed policy of
//! compaction and collection.

use lambda_reduce::{
    CollectionPolicy, CompactionMetrics, CompactionPolicy, Fuel, MachineOptions, ReadBackLimit,
    Session, SessionOptions, SessionSize,
};
use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

fn parse(store: &mut TermStore, source: &str) -> TermId {
    named::parse(source, store).expect("the term parses")
}

fn church(number: u32) -> String {
    format!("(λf x. {}x{})", "f (".repeat(number as usize), ")".repeat(number as usize))
}

/// A row of twelve booleans, the bits of `number`, the lowest first: as
/// large for every number below 4096, a term of its own for each, and
/// sharing no application with the row of the number after it.
fn row(number: u32) -> String {
    let bits: String = (0..12)
        .map(|bit| if number >> bit & 1 == 1 { " (λt f. t)" } else { " (λt f. f)" })
        .collect();
    format!("(λx. x{bits})")
}

/// A definition that prepares its first argument before it takes the
/// second, which it gives back: it finds that `m m` is even, in beta-steps
/// in proportion to it.
const PREPARING: &str =
    "(λm. (λp. λv. p v (λx. x)) ((λa b f. a (b f)) m m (λb. b (λx y. y) (λx y. x)) (λx y. x)))";

/// The most a session held at any moment of a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Peaks {
    nodes: usize,
    instructions: usize,
    root_entries: usize,
}

impl Peaks {
    fn note(&mut self, size: SessionSize) {
        self.nodes = self.nodes.max(size.nodes);
        self.instructions = self.instructions.max(size.instructions);
        self.root_entries = self.root_entries.max(size.root_entries);
    }
}

/// A run of `steps` steps, each of which enters a row of its own, from a
/// store of its own, applies the definition prepared with a constant to
/// it, normalises that and releases both: the peaks of the session's
/// size, the beta-steps of each step and what the compactions cost.
fn long_run(steps: u32, options: SessionOptions) -> (Peaks, Vec<u64>, CompactionMetrics) {
    let mut session = Session::new(options);
    let mut constants = TermStore::new();
    let matrix = parse(&mut constants, &church(6));
    let definition = parse(&mut constants, PREPARING);
    let matrix = session.enter(&constants, matrix).unwrap();
    let definition = session.enter(&constants, definition).unwrap();
    let prepared = session.apply(definition, &[matrix]).unwrap();
    let mut peaks = Peaks::default();
    let mut beta_steps = Vec::new();
    for step in 0..steps {
        let mut scratch = TermStore::new();
        let term = parse(&mut scratch, &row(step));
        let entered = session.enter(&scratch, term).unwrap();
        let applied = session.apply(prepared, &[entered]).unwrap();
        peaks.note(session.size());
        let reduction =
            session.normalize(applied, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        assert!(reduction.is_finished());
        beta_steps.push(reduction.metrics.beta_steps);
        assert_eq!(session.read(applied, &mut scratch).unwrap(), Some(term), "step {step}");
        peaks.note(session.size());
        session.release(applied).unwrap();
        session.release(entered).unwrap();
    }
    (peaks, beta_steps, *session.compaction_metrics())
}

fn options(compaction: CompactionPolicy) -> SessionOptions {
    let machine =
        MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
    SessionOptions { machine, compaction }
}

#[test]
fn a_run_holding_a_bounded_set_of_roots_stays_within_a_bound() {
    let doubling = CompactionPolicy { minimum_nodes: 0, growth_factor: 2 };
    for policy in [CompactionPolicy::STRESS, doubling] {
        let (short, short_steps, _) = long_run(40, options(policy));
        let (long, long_steps, compactions) = long_run(400, options(policy));
        // Ten times the steps, and no more of anything at any moment.
        assert!(long.nodes <= short.nodes, "{policy:?}: {long:?} against {short:?}");
        assert!(long.instructions <= short.instructions, "{policy:?}: {long:?} against {short:?}");
        assert!(long.root_entries <= 5, "{policy:?}: {long:?}");
        assert!(compactions.compactions > 10, "{policy:?}: {compactions:?}");
        // The definition is prepared once, in the first step, and what it
        // prepared survives every compaction after it.
        assert_eq!(long_steps[..40], short_steps[..]);
        assert!(long_steps[0] > long_steps[1] + 100, "{long_steps:?}");
        assert!(long_steps[1..].iter().all(|&steps| steps == long_steps[1]));
    }
    let (_, _, compactions) = long_run(40, options(CompactionPolicy::STRESS));
    assert_eq!(compactions.compactions, 40, "one compaction a run");
}

#[test]
fn without_compaction_the_store_and_the_program_grow_with_the_run() {
    let (short, short_steps, _) = long_run(40, options(CompactionPolicy::NEVER));
    let (long, long_steps, compactions) = long_run(400, options(CompactionPolicy::NEVER));
    assert_eq!(compactions, CompactionMetrics::default());
    assert!(long.nodes > 4 * short.nodes, "{long:?} against {short:?}");
    assert!(long.instructions > 4 * short.instructions, "{long:?} against {short:?}");
    // Its table of roots does not: a root takes the entry of one released.
    assert!(long.root_entries <= 5, "{long:?}");
    // And the beta-steps are those of the run that compacts.
    let (_, compacted, _) = long_run(400, options(CompactionPolicy::STRESS));
    assert_eq!(long_steps, compacted);
    assert_eq!(long_steps[..40], short_steps[..]);
}

/// A tuple of the rows of the numbers below `count`: a closed term that
/// adds about ten nodes a row to a store.
fn rows(count: u32) -> String {
    let rows: String = (0..count).map(|number| format!(" {}", row(number))).collect();
    format!("(λf. f{rows})")
}

/// The compactions a session has made after each of `steps` steps, when it
/// first enters and holds `held`, then at each step enters a row of its
/// own, normalises the row applied to the identity and releases both: and
/// the most nodes its store held.
fn compactions_holding(held: &str, steps: u32, compaction: CompactionPolicy) -> (Vec<u64>, usize) {
    let mut session = Session::new(options(compaction));
    let mut constants = TermStore::new();
    let held = parse(&mut constants, held);
    let identity = parse(&mut constants, "(λx. x)");
    let _held = session.enter(&constants, held).unwrap();
    let identity = session.enter(&constants, identity).unwrap();
    let mut compactions = Vec::new();
    let mut peak = 0;
    for step in 0..steps {
        let mut scratch = TermStore::new();
        let term = parse(&mut scratch, &row(2048 + step));
        let entered = session.enter(&scratch, term).unwrap();
        let applied = session.apply(entered, &[identity]).unwrap();
        peak = peak.max(session.size().nodes);
        let reduction =
            session.normalize(applied, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        assert!(reduction.is_finished());
        session.release(applied).unwrap();
        session.release(entered).unwrap();
        compactions.push(session.compaction_metrics().compactions);
    }
    (compactions, peak)
}

#[test]
fn a_large_term_entered_and_held_is_not_compacted_for_nothing() {
    let policy = CompactionPolicy { minimum_nodes: 500, growth_factor: 2 };
    let held = rows(200);
    let (holding_large, peak) = compactions_holding(&held, 1_000, policy);
    let (holding_small, _) = compactions_holding(&rows(2), 1_000, policy);
    for (step, (large, small)) in holding_large.iter().zip(&holding_small).enumerate() {
        assert!(large <= small, "step {step}: {large} compactions against {small}");
    }
    // Both still give back the rows they released: the small one each time
    // they reach the minimum, the large one once they reach what it holds.
    let (large, small) = (holding_large[999], holding_small[999]);
    assert!(small >= 4, "{small}");
    assert!(large >= 1, "{large}");
    let mut store = TermStore::new();
    parse(&mut store, &held);
    assert!(peak <= 3 * store.len(), "{peak} nodes at most, holding {}", store.len());
}
