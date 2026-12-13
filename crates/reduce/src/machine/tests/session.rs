//! A session's roots: entered, applied, normalised, paused, released, and
//! what a session refuses.

use super::*;
use crate::machine::MachineError;
use crate::machine::capacity::Capacity;
use crate::machine::session::{RootId, Session, SessionError};

/// Normalises `root` to the end, and returns its normal form and the
/// call's metrics.
fn finish(session: &mut Session, root: RootId) -> (TermId, MachineMetrics) {
    let reduction = session.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    (reduction.finished().expect("a run with no limit finishes"), reduction.metrics)
}

/// The normal form and metrics of `term` normalised by a machine of its own.
fn alone(store: &mut TermStore, term: TermId, options: MachineOptions) -> (TermId, MachineMetrics) {
    let mut machine = Machine::new(store, term, options).unwrap();
    machine.run(store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    (machine.result().unwrap(), *machine.metrics())
}

#[test]
fn a_root_entered_runs_as_a_machine_of_its_own_does() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("{} {} (λy. y)", church(4), church(3)));
        let (normal_form, metrics) = alone(&mut store, term, options);
        let mut session = Session::new(options);
        let root = session.enter(&store, term).unwrap();
        let (found, call) = finish(&mut session, root);
        assert_eq!(session.read(root, &mut store).unwrap(), Some(normal_form));
        assert_eq!(session.normal_form(root).unwrap(), Some(found));
        assert_eq!(call.beta_steps, metrics.beta_steps, "{options:?}");
        assert_eq!(session.metrics(), &call);
        // Normalised again, it is finished at once.
        let (again, call) = finish(&mut session, root);
        assert_eq!((again, call.beta_steps, call.instructions), (found, 0, 0));
    }
}

#[test]
fn an_application_of_roots_is_the_application_of_their_terms() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let function = parse(&mut store, "(λm n f x. m (n f) x)");
        let (three, four) = (parse(&mut store, &church(3)), parse(&mut store, &church(4)));
        let product =
            parse(&mut store, &format!("(λm n f x. m (n f) x) {} {}", church(3), church(4)));
        let (normal_form, metrics) = alone(&mut store, product, options);
        let mut session = Session::new(options);
        let [function, three, four] =
            [function, three, four].map(|term| session.enter(&store, term).unwrap());
        let applied = session.apply(function, &[three, four]).unwrap();
        let (_, call) = finish(&mut session, applied);
        assert_eq!(session.read(applied, &mut store).unwrap(), Some(normal_form));
        assert_eq!(call.beta_steps, metrics.beta_steps, "{options:?}");
        // Applied to nothing, a root is itself.
        let same = session.apply(three, &[]).unwrap();
        finish(&mut session, same);
        assert_eq!(session.read(same, &mut store).unwrap(), Some(parse(&mut store, &church(3))));
    }
}

#[test]
fn a_paused_run_is_resumed_and_ends_as_one_that_was_not_paused() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("{} {} (λy. y)", church(5), church(3)));
        let (normal_form, metrics) = alone(&mut store, term, options);
        let mut session = Session::new(options);
        let root = session.enter(&store, term).unwrap();
        let other = session.enter(&store, term).unwrap();
        let mut beta_steps = 0;
        let mut reduction =
            session.normalize(root, Fuel::steps(7), ReadBackLimit::DEFAULT).unwrap();
        assert!(!reduction.is_finished());
        // While it is paused, nothing else is normalised, but roots are
        // still made and released.
        assert_eq!(
            session.normalize(other, Fuel::UNLIMITED, ReadBackLimit::DEFAULT),
            Err(SessionError::Busy { running: root })
        );
        let identity = parse(&mut store, "(λz. z)");
        let identity = session.enter(&store, identity).unwrap();
        let applied = session.apply(identity, &[other]).unwrap();
        session.release(other).unwrap();
        while !reduction.is_finished() {
            beta_steps += reduction.metrics.beta_steps;
            reduction = session.resume(Fuel::steps(7), ReadBackLimit::steps(5)).unwrap();
        }
        beta_steps += reduction.metrics.beta_steps;
        assert_eq!(beta_steps, metrics.beta_steps, "{options:?}");
        assert_eq!(session.metrics().beta_steps, metrics.beta_steps);
        assert_eq!(session.read(root, &mut store).unwrap(), Some(normal_form));
        assert_eq!(
            session.resume(Fuel::UNLIMITED, ReadBackLimit::DEFAULT),
            Err(SessionError::Idle)
        );
        // The released root lives on in the application of it.
        finish(&mut session, applied);
        assert_eq!(session.read(applied, &mut store).unwrap(), Some(normal_form));
    }
}

#[test]
fn a_released_root_is_refused() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &church(2));
    let mut session = Session::default();
    let root = session.enter(&store, term).unwrap();
    let other = session.enter(&store, term).unwrap();
    session.release(root).unwrap();
    let released = Err(SessionError::Released { root });
    assert_eq!(session.release(root), released.map(|_: RootId| ()));
    assert_eq!(session.apply(other, &[root]), released);
    assert_eq!(session.apply(root, &[other]), released);
    assert_eq!(
        session.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).map(|_| ()),
        released.map(|_: RootId| ())
    );
    assert_eq!(session.normal_form(root), released.map(|_: RootId| None));
    finish(&mut session, other);
}

#[test]
#[should_panic(expected = "root 0 is of another session")]
fn a_root_of_another_session_panics() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &church(2));
    let mut first = Session::default();
    let mut second = Session::default();
    let root = first.enter(&store, term).unwrap();
    second.enter(&store, term).unwrap();
    let _ = second.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT);
}

#[test]
fn a_term_with_free_variables_is_refused() {
    let mut store = TermStore::new();
    let term = parse(&mut store, "(λx. p x)");
    let mut session = Session::default();
    assert_eq!(
        session.enter(&store, term),
        Err(SessionError::Open { free: lambda_term::Depth::new(2) })
    );
}

#[test]
fn a_term_too_large_for_the_program_changes_nothing() {
    let mut store = TermStore::new();
    let small = parse(&mut store, "(λx. x) (λy. y)");
    let large = parse(&mut store, &church(30));
    let capacity = Capacity { levels: Capacity::REPRESENTABLE.levels, instructions: 12 };
    let options = MachineOptions::DEFAULT;
    let mut session = Session::with_capacity(options, capacity);
    let root = session.enter(&store, small).unwrap();
    let length = session.machine.code.len();
    assert!(matches!(
        session.enter(&store, large),
        Err(SessionError::Machine(MachineError::ProgramTooLarge { limit: 12, .. }))
    ));
    assert_eq!(session.machine.code.len(), length);
    // An application needs code of its own, which does not fit either
    // once the program is full.
    let mut filler = String::from("(λx. x)");
    loop {
        let term = parse(&mut store, &filler);
        if session.enter(&store, term).is_err() {
            break;
        }
        filler = format!("(λw. {filler})");
    }
    assert!(matches!(
        session.apply(root, &[root, root, root, root, root, root, root, root]),
        Err(SessionError::Machine(MachineError::ProgramTooLarge { limit: 12, .. }))
    ));
    // What is there still runs.
    finish(&mut session, root);
    assert_eq!(session.read(root, &mut store).unwrap(), Some(parse(&mut store, "(λy. y)")));
}

#[test]
fn a_released_root_holds_nothing_at_the_next_collection() {
    let options =
        MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
    let mut store = TermStore::new();
    // A list of 200 numerals, read back whole, and two loops that allocate
    // more than it holds and keep little.
    let list =
        parse(&mut store, &format!("{} (λl c n. c (λf x. f x) (l c n)) (λc n. n)", church(200)));
    let small = parse(&mut store, &format!("{} (λx. (λy. y) x) (λz. z)", church(3000)));
    let mut session = Session::new(options);
    let list = session.enter(&store, list).unwrap();
    let small = session.enter(&store, small).unwrap();
    let again = parse(&mut store, &format!("{} (λx. (λy. y) x) (λz. z)", church(2999)));
    let again = session.enter(&store, again).unwrap();
    finish(&mut session, list);
    let (_, held) = finish(&mut session, small);
    session.release(list).unwrap();
    let (_, freed) = finish(&mut session, again);
    assert!(held.peak_survivors > 400, "{} survivors beside the list", held.peak_survivors);
    assert!(freed.peak_survivors < 100, "{} survivors once it is released", freed.peak_survivors);
}

#[test]
fn a_root_read_back_as_an_argument_inside_another_has_its_normal_form_found() {
    let mut store = TermStore::new();
    let sum = parse(&mut store, &format!("(λm n f x. m f (n f x)) {} {}", church(3), church(4)));
    let seven = parse(&mut store, &church(7));
    // A variable applied to the sum, and the sum alone under a binder.
    for (holder, recorded) in [("(λx y. y x)", true), ("(λx y. x)", false)] {
        let holder = parse(&mut store, holder);
        let mut session = Session::default();
        let sum = session.enter(&store, sum).unwrap();
        let holder = session.enter(&store, holder).unwrap();
        let held = session.apply(holder, &[sum]).unwrap();
        assert_eq!(session.normal_form(sum).unwrap(), None);
        finish(&mut session, held);
        // Read back as an argument, the sum keeps its normal form, which is
        // closed and so the same under the binder it was read back under.
        // Read back where the body of an abstraction starts, it keeps only
        // its weak head normal form, and is read back again.
        let found = session.read(sum, &mut store).unwrap();
        assert_eq!(found, recorded.then_some(seven));
        let (_, call) = finish(&mut session, sum);
        assert_eq!(call.beta_steps == 0, recorded);
        assert_eq!(session.read(sum, &mut store).unwrap(), Some(seven));
    }
}

#[test]
fn a_run_past_the_binders_the_machine_numbers_fails_every_run_after_it() {
    let mut store = TermStore::new();
    let shallow = parse(&mut store, &format!("{} {}", church(2), church(2)));
    let deep = parse(&mut store, "(λa. a) (λa b c d e. a)");
    let capacity = Capacity { levels: 3, instructions: Capacity::REPRESENTABLE.instructions };
    let mut session = Session::with_capacity(MachineOptions::DEFAULT, capacity);
    let shallow = session.enter(&store, shallow).unwrap();
    let deep = session.enter(&store, deep).unwrap();
    finish(&mut session, shallow);
    let failed = session.normalize(deep, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).map(|_| ());
    let Err(SessionError::Machine(error @ MachineError::TooManyBinders { entered, limit, .. })) =
        failed
    else {
        panic!("reading back five binders past a limit of three fails, not {failed:?}");
    };
    assert_eq!((entered.get(), limit.get()), (3, 3));
    let again = Err(SessionError::Machine(error));
    assert_eq!(
        session.normalize(shallow, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).map(|_| ()),
        again
    );
    assert_eq!(session.resume(Fuel::UNLIMITED, ReadBackLimit::DEFAULT).map(|_| ()), again);
    // What was found before is still there.
    let four = parse(&mut store, &church(4));
    assert_eq!(session.read(shallow, &mut store).unwrap(), Some(four));
    // Abandoned, the failed run lets the session run again.
    assert_eq!(session.abandon(), Ok(deep));
    let again = parse(&mut store, &format!("{} {}", church(2), church(3)));
    let again = session.enter(&store, again).unwrap();
    finish(&mut session, again);
    assert_eq!(session.read(again, &mut store).unwrap(), Some(parse(&mut store, &church(9))));
    session.release(deep).unwrap();
}

#[test]
fn every_session_error_says_what_was_refused() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &church(1));
    let mut session = Session::default();
    let root = session.enter(&store, term).unwrap();
    let messages = [
        SessionError::Open { free: lambda_term::Depth::new(2) }.to_string(),
        SessionError::Busy { running: root }.to_string(),
        SessionError::Idle.to_string(),
        SessionError::Released { root }.to_string(),
        SessionError::from(MachineError::ProgramTooLarge { instructions: 13, limit: 12 })
            .to_string(),
    ];
    assert!(messages[0].contains("free variables, 2 binders' worth"), "{}", messages[0]);
    assert!(messages[1].starts_with("root 0 is being normalised"), "{}", messages[1]);
    assert!(messages[2].contains("nothing is being normalised"), "{}", messages[2]);
    assert_eq!(messages[3], "root 0 was released");
    assert_eq!(
        messages[4],
        MachineError::ProgramTooLarge { instructions: 13, limit: 12 }.to_string()
    );
}

#[test]
fn a_session_says_which_roots_are_its_own_without_panicking() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &church(2));
    let mut first = Session::default();
    let mut second = Session::default();
    let mine = first.enter(&store, term).unwrap();
    let theirs = second.enter(&store, term).unwrap();
    assert!(first.owns(mine) && !first.owns(theirs));
    assert!(second.owns(theirs) && !second.owns(mine));
    first.release(mine).unwrap();
    assert!(first.owns(mine), "a root released is still of its session");
}

#[test]
fn nothing_to_abandon_is_refused() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &church(2));
    let mut session = Session::default();
    assert_eq!(session.abandon(), Err(SessionError::Idle));
    let root = session.enter(&store, term).unwrap();
    finish(&mut session, root);
    assert_eq!(session.abandon(), Err(SessionError::Idle));
}

#[test]
fn a_run_abandoned_anywhere_leaves_its_root_to_be_normalised_again() {
    for options in machine_options() {
        let mut store = TermStore::new();
        // Evaluation shares a thunk between the two uses of `n`, and
        // reading back takes beta-steps under binders.
        let term = format!("(λn f x. n f (n f x)) ({} {})", church(2), church(2));
        let term = parse(&mut store, &term);
        let (normal_form, by_itself) = alone(&mut store, term, options);
        let mut steps = 0;
        loop {
            steps += 1;
            let mut session = Session::new(options);
            let root = session.enter(&store, term).unwrap();
            let first =
                session.normalize(root, Fuel::steps(steps), ReadBackLimit::DEFAULT).unwrap();
            if first.is_finished() {
                break;
            }
            assert_eq!(session.abandon(), Ok(root));
            let (found, second) = finish(&mut session, root);
            assert_eq!(session.read(root, &mut store).unwrap(), Some(normal_form), "{options:?}");
            assert_eq!(session.normal_form(root).unwrap(), Some(found));
            // Nothing evaluation did is done twice; reading back starts
            // again.
            let total = first.metrics.beta_steps + second.beta_steps;
            assert!(total >= by_itself.beta_steps, "{options:?} at {steps}: {total}");
        }
        assert!(steps > 3, "{options:?}: {steps}");
    }
}
