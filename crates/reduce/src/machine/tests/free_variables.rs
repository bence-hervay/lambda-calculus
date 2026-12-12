use lambda_term::{Depth, Index};

use super::*;
use crate::machine::capacity::Capacity;
use crate::machine::error::MachineError;

const REPRESENTABLE: Capacity = Capacity::REPRESENTABLE;

#[test]
fn a_free_depth_beyond_the_numbering_is_refused_before_anything_is_built() {
    // One node, as if under 2^31 - 1 binders.
    let mut store = TermStore::new();
    let term = store.var(Index::MAX);
    let refused = Machine::with_capacity(&store, term, MachineOptions::DEFAULT, REPRESENTABLE);
    assert_eq!(
        refused.err(),
        Some(MachineError::TooManyBinders {
            free: Depth::MAX,
            entered: Depth::ZERO,
            limit: Depth::new(1 << 29),
        })
    );
}

#[test]
fn the_first_free_depth_that_does_not_fit_is_refused() {
    let mut store = TermStore::new();
    // As many binders as there are numbers: the term fits, and since no
    // abstraction has to be entered to read it back, it is normalised too.
    let last = store.var(Index::new((1 << 29) - 1));
    assert_eq!(store.free_depth(last), Depth::new(1 << 29));
    let mut machine =
        Machine::with_capacity(&store, last, MachineOptions::DEFAULT, REPRESENTABLE).unwrap();
    assert!(machine.run(&mut store, Fuel::steps(0), ReadBackLimit::DEFAULT).unwrap().is_finished());
    assert_eq!(machine.result(), Some(last));

    let beyond = store.var(Index::new(1 << 29));
    let refused = Machine::with_capacity(&store, beyond, MachineOptions::DEFAULT, REPRESENTABLE);
    assert_eq!(
        refused.err(),
        Some(MachineError::TooManyBinders {
            free: Depth::new((1 << 29) + 1),
            entered: Depth::ZERO,
            limit: Depth::new(1 << 29),
        })
    );
}

#[test]
fn the_constructor_returns_the_error_and_its_message_says_what_was_asked_for() {
    let mut store = TermStore::new();
    let term = store.var(Index::MAX);
    let error = Machine::new(&store, term, MachineOptions::default()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("refer to 2147483647 binders, more than the 536870912 the machine numbers"),
        "{error}"
    );
}

#[test]
fn the_binders_outside_a_term_cost_nothing_until_they_are_referred_to() {
    // (λx. λy. x) v, for a v ten million binders out and for one next door.
    let objects = |index: u32, options: MachineOptions| {
        let mut store = TermStore::new();
        let free = store.var(Index::new(index));
        let outer = store.var(Index::new(1));
        let constant = store.abs_many(2, outer);
        let term = store.app(constant, free);
        let free_under_binder = store.var(Index::new(index + 1));
        let expected = store.abs(free_under_binder);

        let mut machine = Machine::new(&store, term, options).unwrap();
        assert_eq!(machine.heap.objects(), 0, "nothing stands for the binders outside");
        assert!(
            machine.run(&mut store, Fuel::steps(5), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert_eq!(machine.result(), Some(expected), "{options:?}");
        machine.metrics().peak_heap_objects
    };
    for options in machine_options() {
        let near = objects(0, options);
        let far = objects(9_999_999, options);
        assert_eq!(near, far, "{options:?}");
        assert!(far <= 8, "{far} objects for a term of six nodes under {options:?}");
    }
}

#[test]
fn a_free_variable_is_found_wherever_the_environment_ends() {
    // The same variable node, `2`, is bound in one place and free in two
    // others, at different depths: under two binders it is the first
    // binder outside the term, under none it is the third.
    //
    //   (λ. λ. 2 0) (λ. λ. λ. 2) 2
    let mut store = TermStore::new();
    let two = store.var(Index::new(2));
    let zero = store.var(Index::ZERO);
    let applied = store.app(two, zero);
    let open = store.abs_many(2, applied);
    let closed = store.abs_many(3, two);
    let function = store.app(open, closed);
    let term = store.app(function, two);
    assert_eq!(store.free_depth(term), Depth::new(3));
    // (λ. λ. 2 0) K3 2 → (λ. 1 0) 2 → 0 2, with the first binder outside
    // the term as the head: it was `2` under two binders and is `0` under
    // none.
    let expected = store.app(zero, two);
    for options in machine_options() {
        let reduction = reduced(options, &mut store, term, Fuel::steps(10));
        assert_eq!(reduction.finished(), Some(expected), "{options:?}");
        assert_eq!(reduction.metrics.beta_steps, 2, "{options:?}");
    }
}

#[test]
fn free_variables_are_read_back_under_the_binders_of_the_normal_form() {
    use crate::stepper::{Stepper, Strategy};

    let mut store = TermStore::new();
    for source in [
        "λa. p a (λb. q b a p)",
        "(λx. λa. x a x) (p q)",
        "(λx. x x) (λa. a p) q",
        "p (λa. (λx. x) q a) ((λx. x) p)",
        "(λf. f (f p)) (λx. λa. x q a)",
    ] {
        let term = parse(&mut store, source);
        let expected = Stepper::new(Strategy::NormalOrder)
            .reduce(&mut store, term, Fuel::steps(100))
            .unwrap()
            .finished()
            .expect("the stepper finishes");
        for options in machine_options() {
            // Paused after every step, with a snapshot each time: decoding
            // meets the free variables in every kind of state.
            let mut machine = Machine::new(&store, term, options).unwrap();
            while !machine
                .run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT)
                .unwrap()
                .is_finished()
            {
                let snapshot = machine.snapshot(&mut store).unwrap().term;
                let resumed = Stepper::new(Strategy::NormalOrder)
                    .reduce(&mut store, snapshot, Fuel::steps(100))
                    .unwrap()
                    .finished();
                assert_eq!(resumed, Some(expected), "{source} under {options:?}");
            }
            assert_eq!(machine.result(), Some(expected), "{source} under {options:?}");
        }
    }
}

#[test]
fn free_variables_far_apart_keep_their_indices() {
    let mut store = TermStore::new();
    let near = store.var(Index::new(3));
    let far = store.var(Index::new(70_000));
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    // (λx. x) far near → far near
    let applied = store.app(identity, far);
    let term = store.app(applied, near);
    let expected = store.app(far, near);
    for options in machine_options() {
        let reduction = reduced(options, &mut store, term, Fuel::steps(5));
        assert_eq!(reduction.finished(), Some(expected), "{options:?}");
    }
}
