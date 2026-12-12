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
    for options in machine_options() {
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let mut machine = Machine::new(&store, term, options).unwrap();
            assert_eq!(
                machine.snapshot(&mut store).unwrap().term,
                term,
                "{source} under {options:?}"
            );
        }
    }
}

#[test]
fn after_the_last_step_the_snapshot_is_the_normal_form() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{} {}", church(3), church(2)));
    let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    assert!(
        machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
    let result = machine.result().unwrap();
    assert_eq!(machine.snapshot(&mut store).unwrap().term, result);
}

#[test]
fn every_intermediate_snapshot_is_a_term_with_the_same_normal_form() {
    let add = "(λm n f x. m f (n f x))";
    let multiply = "(λm n f. m (n f))";
    let source = format!("λz. {add} ({multiply} {} {}) {} z", church(3), church(2), church(1));
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let expected = normalized(&mut store, term, Fuel::UNLIMITED).term();

        let mut machine = Machine::new(&store, term, options).unwrap();
        let mut snapshots = 0;
        loop {
            let snapshot = machine.snapshot(&mut store).unwrap().term;
            let from_snapshot = normalized(&mut store, snapshot, Fuel::UNLIMITED);
            assert_eq!(from_snapshot.term(), expected, "snapshot {snapshots} under {options:?}");
            snapshots += 1;
            if machine
                .run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT)
                .unwrap()
                .is_finished()
            {
                break;
            }
        }
        assert!(snapshots > 10);
        assert_eq!(machine.result(), Some(expected));
    }
}

#[test]
fn a_thunk_being_evaluated_is_shown_as_its_work_in_progress_wherever_it_is_used() {
    // The argument is used twice. Its first use evaluates it while the
    // second waits below on the stack: both show how far it has come.
    let source = "(λx. x x) ((λa. a) ((λb. b) (λy. y)))";
    let expected = [
        source,
        "(λa. a) ((λb. b) (λy. y)) ((λa. a) ((λb. b) (λy. y)))",
        "(λb. b) (λy. y) ((λb. b) (λy. y))",
        "(λy. y) (λy. y)",
        "λy. y",
    ];
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let mut machine = Machine::new(&store, term, options).unwrap();
        for (step, &expected) in expected.iter().enumerate() {
            let snapshot = machine.snapshot(&mut store).unwrap().term;
            let expected = parse(&mut store, expected);
            assert_eq!(
                named::print(&store, snapshot),
                named::print(&store, expected),
                "after {step} beta-steps under {options:?}"
            );
            let _ = machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
        }
        assert_eq!(machine.result(), Some(parse(&mut store, "λy. y")));
    }
}

#[test]
fn taking_a_snapshot_does_not_disturb_the_run() {
    let source = format!("{} {}", church(5), church(2));
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let undisturbed = normalized(&mut store, term, Fuel::UNLIMITED);

    let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    while !machine.run(&mut store, Fuel::steps(3), ReadBackLimit::DEFAULT).unwrap().is_finished() {
        let first = machine.snapshot(&mut store).unwrap();
        assert_eq!(machine.snapshot(&mut store), Ok(first), "looking twice changes nothing");
    }
    assert_eq!(machine.result(), Some(undisturbed.term()));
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
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let size = lambda_term::analysis::measure(&store, term).distinct_nodes as u64;
        // The machine's first two steps are normal order's first two.
        let expected = Stepper::new(Strategy::NormalOrder)
            .reduce(&mut store, term, Fuel::steps(2))
            .unwrap()
            .term();

        let mut machine = Machine::new(&store, term, options).unwrap();
        assert!(
            !machine.run(&mut store, Fuel::steps(2), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        let Snapshot { term: snapshot, effort } = machine.snapshot(&mut store).unwrap();
        assert_eq!(snapshot, expected, "{options:?}");
        // Decoding the closure anew for each of its hundred uses would
        // cost a hundred times the size of the term.
        assert!(
            effort <= 8 * size,
            "decoding a state of a term of {size} nodes took {effort} tasks under {options:?}"
        );
    }
}

#[test]
fn the_cost_of_a_snapshot_does_not_grow_with_the_depth_of_the_uses() {
    let effort = |uses: usize| {
        let mut store = TermStore::new();
        let term = parse(&mut store, &closure_used_at_many_depths(uses, 300));
        let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
        assert!(
            !machine.run(&mut store, Fuel::steps(2), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        machine.snapshot(&mut store).unwrap().effort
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
    let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    assert!(
        !machine.run(&mut store, Fuel::steps(3), ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
    let snapshot = machine.snapshot(&mut store).unwrap().term;
    let expected = parse(&mut store, "(λx. x x p) (λx. x x p) p p p");
    assert_eq!(snapshot, expected);
}

#[test]
fn a_machine_keeps_its_decoding_tables_and_every_snapshot_starts_from_empty_ones() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &closure_used_at_many_depths(50, 50));
    for options in machine_options() {
        let mut machine = Machine::new(&store, term, options).unwrap();
        assert!(
            !machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        let first = machine.snapshot(&mut store).unwrap();
        assert!(first.effort > 100, "{first:?}");
        // The same state gives the same term for the same work: nothing
        // is left over from the pass before, and nothing is counted twice.
        for _ in 0..3 {
            assert_eq!(machine.snapshot(&mut store), Ok(first), "{options:?}");
        }
        // Another state is decoded from scratch too.
        assert!(
            !machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        let later = machine.snapshot(&mut store).unwrap();
        assert_ne!(later.term, first.term);
        assert_eq!(machine.snapshot(&mut store), Ok(later), "{options:?}");
        assert!(
            machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        let last = machine.snapshot(&mut store).unwrap();
        assert_eq!(Some(last.term), machine.result());
        assert_eq!(last.effort, 0, "a finished machine holds its term already");
    }
}
