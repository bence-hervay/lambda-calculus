use lambda_term::{Depth, Index};

use super::*;
use crate::machine::capacity::Capacity;
use crate::machine::error::MachineError;

/// A capacity of `levels` binders, with room for any program.
const fn levels(levels: u32) -> Capacity {
    Capacity { levels, instructions: Capacity::REPRESENTABLE.instructions }
}

#[test]
fn a_diverging_term_runs_out_of_fuel_under_every_configuration() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, OMEGA);
        let reduction = reduced(options, &mut store, term, Fuel::steps(10_000));
        assert!(!reduction.is_finished());
        assert_eq!(reduction.metrics.beta_steps, 10_000);
        assert_eq!(reduction.finished(), None);
        assert_eq!(reduction.term(), term, "omega reduces to itself");
    }
}

#[test]
fn fuel_is_counted_exactly() {
    let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    assert!(!normalized(&mut store, term, Fuel::steps(2)).outcome.is_finished());
    assert!(normalized(&mut store, term, Fuel::steps(3)).outcome.is_finished());
}

#[test]
fn zero_fuel_suffices_for_a_normal_form() {
    let mut store = TermStore::new();
    let term = parse(&mut store, "λf x. f (f x)");
    let reduction = normalized(&mut store, term, Fuel::steps(0));
    assert_eq!(reduction.finished(), Some(term));
    assert_eq!(reduction.metrics.beta_steps, 0);
}

#[test]
fn a_paused_machine_resumes_where_it_stopped() {
    let multiply = "(λm n f. m (n f))";
    let source = format!("{multiply} {} {}", church(6), church(7));
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let whole = normalized(&mut store, term, Fuel::UNLIMITED);

    let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    let mut pauses = 0;
    while !machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap().is_finished() {
        assert_eq!(machine.result(), None);
        pauses += 1;
    }
    assert_eq!(machine.result(), Some(whole.term()));
    assert_eq!(machine.metrics().beta_steps, whole.metrics.beta_steps);
    assert_eq!(pauses + 1, whole.metrics.beta_steps, "the last step runs to the end");
    let again = machine.run(&mut store, Fuel::steps(5), ReadBackLimit::DEFAULT).unwrap();
    assert_eq!(again.finished(), Some(whole.term()), "running again is harmless");
}

#[test]
fn a_normal_form_deeper_than_the_machine_numbers_is_an_error_at_the_binder_it_cannot_enter() {
    for options in machine_options() {
        let mut store = TermStore::new();
        // (λx. x) (λa b c d. a): one step, then four binders to read back.
        let term = parse(&mut store, "(λx. x) (λa b c d. a)");
        let expected = parse(&mut store, "λa b c d. a");

        let mut fits = Machine::with_capacity(&store, term, options, levels(4)).unwrap();
        assert!(
            fits.run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert_eq!(fits.result(), Some(expected), "{options:?}");

        let mut machine = Machine::with_capacity(&store, term, options, levels(3)).unwrap();
        let error = MachineError::TooManyBinders {
            free: Depth::ZERO,
            entered: Depth::new(3),
            limit: Depth::new(3),
        };
        assert_eq!(
            machine.run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT),
            Err(error),
            "{options:?}"
        );
        // The machine stopped before the transition it could not make:
        // what it counted is what it did, it has no result, and asking
        // again gives the same answer without doing anything more.
        let metrics = *machine.metrics();
        assert_eq!(metrics.beta_steps, 1);
        assert_eq!(machine.result(), None);
        let nodes = store.len();
        for _ in 0..3 {
            assert_eq!(
                machine.run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT),
                Err(error),
                "{options:?}"
            );
            assert_eq!(*machine.metrics(), metrics, "{options:?}");
            assert_eq!(store.len(), nodes, "{options:?}");
        }
        // The term it stands for needs the fourth binder as well.
        assert_eq!(
            machine.snapshot(&mut store).map(|snapshot| snapshot.term),
            Err(error),
            "{options:?}"
        );
        assert_eq!(*machine.metrics(), metrics, "{options:?}");
    }
}

#[test]
fn the_binders_outside_the_term_count_towards_the_capacity() {
    let mut store = TermStore::new();
    // λ. 3: under one binder the variable is the third outside the term.
    let variable = store.var(Index::new(3));
    let term = store.abs(variable);
    assert_eq!(store.free_depth(term), Depth::new(3));
    for options in machine_options() {
        let mut fits = Machine::with_capacity(&store, term, options, levels(4)).unwrap();
        assert!(
            fits.run(&mut store, Fuel::steps(0), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert_eq!(fits.result(), Some(term));

        // Three levels are all taken by the binders outside.
        let mut machine = Machine::with_capacity(&store, term, options, levels(3)).unwrap();
        let error = MachineError::TooManyBinders {
            free: Depth::new(3),
            entered: Depth::ZERO,
            limit: Depth::new(3),
        };
        assert_eq!(machine.run(&mut store, Fuel::steps(0), ReadBackLimit::DEFAULT), Err(error));
        // And two do not hold the term at all.
        let refused = Machine::with_capacity(&store, term, options, levels(2));
        assert_eq!(
            refused.err(),
            Some(MachineError::TooManyBinders {
                free: Depth::new(3),
                entered: Depth::ZERO,
                limit: Depth::new(2),
            })
        );
    }
}

#[test]
fn a_snapshot_that_does_not_fit_leaves_the_run_as_it_was() {
    for options in machine_options() {
        let mut store = TermStore::new();
        // The second argument is never used, so the run never reads it
        // back, but the term the machine stands for contains it until the
        // last step: five binders deep.
        let term = parse(&mut store, "(λx. λf. x) p (λa b c d e. a)");
        let expected = parse(&mut store, "p");
        let whole = reduced(options, &mut store, term, Fuel::steps(10));
        assert_eq!(whole.finished(), Some(expected));

        let free = store.free_depth(term);
        let capacity = levels(free.get() + 2);
        let mut machine = Machine::with_capacity(&store, term, options, capacity).unwrap();
        let error = MachineError::TooManyBinders {
            free,
            entered: Depth::new(2),
            limit: Depth::new(free.get() + 2),
        };
        let objects = machine.heap.objects();
        assert_eq!(
            machine.snapshot(&mut store).map(|snapshot| snapshot.term),
            Err(error),
            "{options:?}"
        );
        assert_eq!(machine.heap.objects(), objects, "what decoding allocated is released");
        assert!(
            !machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert_eq!(
            machine.snapshot(&mut store).map(|snapshot| snapshot.term),
            Err(error),
            "{options:?}"
        );
        assert!(
            machine.run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert_eq!(machine.result(), Some(expected), "{options:?}");
        assert_eq!(machine.metrics().beta_steps, whole.metrics.beta_steps, "{options:?}");
        // With the argument gone the state fits, and so does its snapshot.
        assert_eq!(machine.snapshot(&mut store).map(|snapshot| snapshot.term), Ok(expected));
    }
}

#[test]
fn a_program_with_more_instructions_than_the_capacity_is_refused() {
    let mut store = TermStore::new();
    // λ. 0 ((λ. 0) (λ. 0)): five distinct subterms, and a sixth instruction
    // for the closed application when it is shared.
    let term = parse(&mut store, "λa. a ((λx. x) (λx. x))");
    for (share_closed_subterms, instructions) in [(false, 5), (true, 6)] {
        let options = MachineOptions { share_closed_subterms, ..MachineOptions::DEFAULT };
        let capacity = |instructions| Capacity { instructions, ..Capacity::REPRESENTABLE };
        let fits = Machine::with_capacity(&store, term, options, capacity(instructions));
        assert_eq!(fits.map(|machine| machine.code.len()), Ok(instructions as usize));
        let refused = Machine::with_capacity(&store, term, options, capacity(instructions - 1));
        assert_eq!(
            refused.err(),
            Some(MachineError::ProgramTooLarge {
                instructions: u64::from(instructions),
                limit: instructions - 1
            })
        );
    }
}

#[test]
#[should_panic(expected = "a machine works in the store that its term came from")]
fn running_in_another_store_is_a_mistake_of_the_caller() {
    let mut store = TermStore::new();
    let term = parse(&mut store, "(λx. x) p");
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    // A clone agrees with the original only on the terms made so far.
    let mut other = store.clone();
    let _ = machine.run(&mut other, Fuel::steps(1), ReadBackLimit::DEFAULT);
}

#[test]
#[should_panic(expected = "a machine works in the store that its term came from")]
fn a_snapshot_in_another_store_is_a_mistake_of_the_caller() {
    let mut store = TermStore::new();
    let term = parse(&mut store, "(λx. x) p");
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    let _ = machine.snapshot(&mut TermStore::new()).unwrap().term;
}
