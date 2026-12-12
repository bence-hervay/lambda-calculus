use super::*;

#[test]
fn before_the_first_step_the_snapshot_is_the_term_itself() {
    let sources = [
        "λx. x".to_owned(),
        format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
        format!("λz. z ({IDENTITY} z) (λw. {IDENTITY} {IDENTITY} w)"),
        "p (λx. q x) ((λy. y) q)".to_owned(),
        OMEGA.to_owned(),
    ];
    for config in configurations() {
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let mut machine = Machine::new(&store, term, config);
            assert_eq!(machine.snapshot(&mut store), term, "{source} under {config:?}");
        }
    }
}

#[test]
fn after_the_last_step_the_snapshot_is_the_normal_form() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{} {}", church(3), church(2)));
    let mut machine = Machine::new(&store, term, MachineConfig::default());
    assert_eq!(machine.run(&mut store, Fuel::UNLIMITED), Outcome::Finished);
    let result = machine.result().unwrap();
    assert_eq!(machine.snapshot(&mut store), result);
}

#[test]
fn every_intermediate_snapshot_is_a_term_with_the_same_normal_form() {
    let add = "(λm n f x. m f (n f x))";
    let multiply = "(λm n f. m (n f))";
    let source = format!("λz. {add} ({multiply} {} {}) {} z", church(3), church(2), church(1));
    for config in configurations() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let expected = normalize(&mut store, term, Fuel::UNLIMITED).term;

        let mut machine = Machine::new(&store, term, config);
        let mut snapshots = 0;
        loop {
            let snapshot = machine.snapshot(&mut store);
            let from_snapshot = normalize(&mut store, snapshot, Fuel::UNLIMITED);
            assert_eq!(from_snapshot.term, expected, "snapshot {snapshots} under {config:?}");
            snapshots += 1;
            if machine.run(&mut store, Fuel::steps(1)) == Outcome::Finished {
                break;
            }
        }
        assert!(snapshots > 10);
        assert_eq!(machine.result(), Some(expected));
    }
}

#[test]
fn taking_a_snapshot_does_not_disturb_the_run() {
    let source = format!("{} {}", church(5), church(2));
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let undisturbed = normalize(&mut store, term, Fuel::UNLIMITED);

    let mut machine = Machine::new(&store, term, MachineConfig::default());
    while machine.run(&mut store, Fuel::steps(3)) == Outcome::OutOfFuel {
        machine.snapshot(&mut store);
        machine.snapshot(&mut store);
    }
    assert_eq!(machine.result(), Some(undisturbed.term));
    assert_eq!(machine.metrics().beta_steps, undisturbed.metrics.beta_steps);
    assert_eq!(machine.metrics().thunks_created, undisturbed.metrics.thunks_created);
}

/// A term that binds `x` to a closure and stops, after two steps, in
/// front of `uses` nested abstractions that each mention `x` once:
///
/// ```text
/// (λc. (λx. (λy. λa. a x (λa. a x (… y))) c) (λz. z c c … c)) I
/// ```
///
/// The closure's code is open, because it mentions `c`, but the term it
/// stands for is closed, because `c` is the identity: it is the same
/// term at every depth it is used at.
fn closure_used_at_many_depths(uses: usize, closure_size: usize) -> String {
    let nest = format!("{}y{}", "(λa. a x ".repeat(uses), ")".repeat(uses));
    let closure = format!("(λz. z{})", " c".repeat(closure_size));
    format!("(λc. (λx. (λy. {nest}) c) {closure}) {IDENTITY}")
}

#[test]
fn a_closure_used_at_many_depths_is_decoded_once() {
    use crate::stepper::{Stepper, Strategy};

    let source = closure_used_at_many_depths(100, 400);
    for config in configurations() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let size = lambda_term::analysis::measure(&store, term).distinct_nodes as u64;
        // The machine's first two steps are normal order's first two.
        let expected =
            Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::steps(2)).term;

        let mut machine = Machine::new(&store, term, config);
        assert_eq!(machine.run(&mut store, Fuel::steps(2)), Outcome::OutOfFuel);
        let Snapshot { term: snapshot, effort } = machine.take_snapshot(&mut store).unwrap();
        assert_eq!(snapshot, expected, "{config:?}");
        // Decoding the closure anew for each of its hundred uses would
        // cost a hundred times the size of the term.
        assert!(
            effort <= 8 * size,
            "decoding a state of a term of {size} nodes took {effort} tasks under {config:?}"
        );
    }
}

#[test]
fn the_cost_of_a_snapshot_does_not_grow_with_the_depth_of_the_uses() {
    let effort = |uses: usize| {
        let mut store = TermStore::new();
        let term = parse(&mut store, &closure_used_at_many_depths(uses, 300));
        let mut machine = Machine::new(&store, term, MachineConfig::default());
        assert_eq!(machine.run(&mut store, Fuel::steps(2)), Outcome::OutOfFuel);
        machine.take_snapshot(&mut store).unwrap().effort
    };
    let (few, many) = (effort(10), effort(110));
    // A hundred more uses are a hundred more small pieces of term to
    // decode, not a hundred more copies of the closure.
    assert!(many - few <= 100 * 30, "{few} tasks for 10 uses, {many} for 110");
}

#[test]
fn a_snapshot_of_a_diverging_term_is_still_a_term() {
    let mut store = TermStore::new();
    // Grows forever: (λx. x x p) (λx. x x p).
    let term = parse(&mut store, "(λx. x x p) (λx. x x p)");
    let mut machine = Machine::new(&store, term, MachineConfig::default());
    assert_eq!(machine.run(&mut store, Fuel::steps(3)), Outcome::OutOfFuel);
    let snapshot = machine.snapshot(&mut store);
    let expected = parse(&mut store, "(λx. x x p) (λx. x x p) p p p");
    assert_eq!(snapshot, expected);
}

#[test]
fn a_machine_keeps_its_decoding_tables_and_every_snapshot_starts_from_empty_ones() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &closure_used_at_many_depths(50, 50));
    for config in configurations() {
        let mut machine = Machine::new(&store, term, config);
        assert_eq!(machine.run(&mut store, Fuel::steps(1)), Outcome::OutOfFuel);
        let first = machine.take_snapshot(&mut store).unwrap();
        assert!(first.effort > 100, "{first:?}");
        // The same state gives the same term for the same work: nothing
        // is left over from the pass before, and nothing is counted twice.
        for _ in 0..3 {
            assert_eq!(machine.take_snapshot(&mut store), Ok(first), "{config:?}");
        }
        // Another state is decoded from scratch too.
        assert_eq!(machine.run(&mut store, Fuel::steps(1)), Outcome::OutOfFuel);
        let later = machine.take_snapshot(&mut store).unwrap();
        assert_ne!(later.term, first.term);
        assert_eq!(machine.take_snapshot(&mut store), Ok(later), "{config:?}");
        assert_eq!(machine.run(&mut store, Fuel::UNLIMITED), Outcome::Finished);
        let last = machine.take_snapshot(&mut store).unwrap();
        assert_eq!(Some(last.term), machine.result());
        assert_eq!(last.effort, 0, "a finished machine holds its term already");
    }
}
