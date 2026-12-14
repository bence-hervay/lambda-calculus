//! A session's roots: entered, applied, normalised, paused, released, and
//! what a session refuses.

use super::*;
use crate::machine::MachineError;
use crate::machine::capacity::Capacity;
use crate::machine::session::{CompactionPolicy, RootId, Session, SessionError, SessionOptions};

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
    let mut session = Session::with_capacity(options.into(), capacity);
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
    // A redex under its binders keeps the root from being a constant, which
    // a form writes as it is, without numbering its binders.
    let deep = parse(&mut store, "(λa. a) (λa b c d e. (λx. x) a)");
    let capacity = Capacity { levels: 3, instructions: Capacity::REPRESENTABLE.instructions };
    let mut session = Session::with_capacity(MachineOptions::DEFAULT.into(), capacity);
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
    let limit = lambda_term::NodeLimit::UNLIMITED;
    assert_eq!(session.shared_form(&mut store, limit).map(|_| ()), again);
    assert_eq!(session.shared_form_nodes().map(|_| ()), again);
    // What was found before is still there.
    let four = parse(&mut store, &church(4));
    assert_eq!(session.read(shallow, &mut store).unwrap(), Some(four));
    // Abandoned, the failed run lets the session run again. Its root is
    // still too deep for a form.
    assert_eq!(session.abandon(), Ok(deep));
    assert!(matches!(
        session.shared_form(&mut store, limit),
        Err(SessionError::Machine(MachineError::TooManyBinders { .. }))
    ));
    let again = parse(&mut store, &format!("{} {}", church(2), church(3)));
    let again = session.enter(&store, again).unwrap();
    finish(&mut session, again);
    assert_eq!(session.read(again, &mut store).unwrap(), Some(parse(&mut store, &church(9))));
    session.release(deep).unwrap();
    assert_eq!(session.shared_form(&mut store, limit).unwrap().roots, [shallow, again]);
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

/// A session that compacts at every run, or never.
fn compacting(compaction: CompactionPolicy) -> Session {
    let machine =
        MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
    Session::new(SessionOptions { machine, compaction })
}

#[test]
fn a_compaction_gives_back_what_no_root_reaches() {
    let mut store = TermStore::new();
    let large = parse(&mut store, &format!("{} (λx. x)", church(300)));
    let small = parse(&mut store, &format!("{} {}", church(2), church(2)));
    for (policy, given_back) in [(CompactionPolicy::NEVER, false), (CompactionPolicy::STRESS, true)]
    {
        let mut session = compacting(policy);
        let large = session.enter(&store, large).unwrap();
        finish(&mut session, large);
        let held = session.size();
        assert!(held.nodes > 300 && held.instructions > 300, "{held:?}");
        session.release(large).unwrap();
        let small = session.enter(&store, small).unwrap();
        finish(&mut session, small);
        let size = session.size();
        assert_eq!(size.nodes < 30 && size.instructions < 30, given_back, "{policy:?}: {size:?}");
        assert_eq!(session.read(small, &mut store).unwrap(), Some(parse(&mut store, &church(4))));
        let metrics = session.compaction_metrics();
        assert_eq!(metrics.compactions, if given_back { 2 } else { 0 });
        if given_back {
            assert!(
                metrics.nodes_dropped > 300 && metrics.instructions_dropped > 300,
                "{metrics:?}"
            );
        }
    }
}

#[test]
fn a_root_made_before_a_compaction_means_the_same_after_it() {
    let mut store = TermStore::new();
    let sum = parse(&mut store, "(λm n f x. m f (n f x))");
    let [three, four] = [3, 4].map(|number| parse(&mut store, &church(number)));
    let mut results = Vec::new();
    for policy in [CompactionPolicy::NEVER, CompactionPolicy::STRESS] {
        let mut session = compacting(policy);
        let [sum, three, four] =
            [sum, three, four].map(|term| session.enter(&store, term).unwrap());
        let seven = session.apply(sum, &[three, four]).unwrap();
        let fourteen = session.apply(sum, &[seven, seven]).unwrap();
        let (_, first) = finish(&mut session, seven);
        // Applied after the compaction that the run of `seven` started
        // with, and normalised after another.
        let eleven = session.apply(sum, &[seven, four]).unwrap();
        let (_, second) = finish(&mut session, fourteen);
        let (_, third) = finish(&mut session, eleven);
        let read = [seven, fourteen, eleven].map(|root| session.read(root, &mut store).unwrap());
        assert_eq!(read, [7, 14, 11].map(|number| Some(parse(&mut store, &church(number)))));
        results.push([first.beta_steps, second.beta_steps, third.beta_steps]);
    }
    assert_eq!(results[0], results[1]);
}

#[test]
fn a_released_entry_is_taken_by_the_next_root_and_the_old_handle_stays_released() {
    let mut store = TermStore::new();
    let [two, three] = [2, 3].map(|number| parse(&mut store, &church(number)));
    let mut session = compacting(CompactionPolicy::STRESS);
    let first = session.enter(&store, two).unwrap();
    session.release(first).unwrap();
    let second = session.enter(&store, three).unwrap();
    assert_eq!(session.size().root_entries, 1);
    assert_eq!((first.number(), second.number()), (0, 1));
    assert_eq!(
        session.normalize(first, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).map(|_| ()),
        Err(SessionError::Released { root: first })
    );
    assert_eq!(session.release(first), Err(SessionError::Released { root: first }));
    finish(&mut session, second);
    assert_eq!(session.read(second, &mut store).unwrap(), Some(three));
}

#[test]
fn a_term_entered_after_a_compaction_takes_the_code_live_roots_have() {
    let mut store = TermStore::new();
    let large = parse(&mut store, &format!("(λy. y) {}", church(200)));
    let around = parse(&mut store, &format!("(λz. z) ((λy. y) {})", church(200)));
    let mut session = compacting(CompactionPolicy::STRESS);
    let large = session.enter(&store, large).unwrap();
    let one = parse(&mut store, &church(1));
    let other = session.enter(&store, one).unwrap();
    finish(&mut session, other);
    assert_eq!(session.compaction_metrics().compactions, 1);
    let before = session.size().instructions;
    let around = session.enter(&store, around).unwrap();
    // The code of `large`, which a root still holds, is not compiled again.
    assert!(session.size().instructions <= before + 4, "{before} then {:?}", session.size());
    finish(&mut session, around);
    finish(&mut session, large);
    let numeral = parse(&mut store, &church(200));
    assert_eq!(session.read(around, &mut store).unwrap(), Some(numeral));
    assert_eq!(session.read(large, &mut store).unwrap(), Some(numeral));
}

#[test]
fn a_constant_keeps_its_normal_form_through_a_compaction_while_a_root_reaches_it() {
    let mut store = TermStore::new();
    // A constant whose normal form takes a beta-step to find, held by the
    // first root and read back again by the second.
    let constant = "(λx. (λy. y) x)";
    let holder = parse(&mut store, &format!("(λk z. z k) {constant}"));
    let reader = parse(&mut store, &format!("(λw. w {constant})"));
    let between = parse(&mut store, &church(1));
    let mut steps = Vec::new();
    for release in [false, true] {
        for policy in [CompactionPolicy::NEVER, CompactionPolicy::STRESS] {
            let mut session = compacting(policy);
            let holder = session.enter(&store, holder).unwrap();
            finish(&mut session, holder);
            if release {
                session.release(holder).unwrap();
            }
            // A run between, which starts with a compaction under the
            // second policy.
            let between = session.enter(&store, between).unwrap();
            finish(&mut session, between);
            let reader = session.enter(&store, reader).unwrap();
            let (_, call) = finish(&mut session, reader);
            steps.push(call.beta_steps);
        }
    }
    // Held, the constant keeps the normal form found for it, compacted or
    // not; released, a compaction before anything live mentions it again
    // gives it up with the root that held it, and reading it back takes
    // its beta-step again. Without compaction, a constant keeps its normal
    // form for as long as the session lives.
    assert_eq!(steps, [0, 0, 0, 1]);
}

#[test]
fn a_session_collects_before_a_run_that_would_fill_the_heap_where_only_its_roots_are_live() {
    let mut store = TermStore::new();
    let product = parse(&mut store, "(λm n f x. m (n f) x)");
    let (twelve, eleven) = (parse(&mut store, &church(12)), parse(&mut store, &church(11)));
    let term = store.app_many(product, [twelve, eleven]);
    for share_closed_subterms in [true, false] {
        let options = |collection| MachineOptions { share_closed_subterms, collection };
        // What one run allocates, in a session that never collects.
        let never = CollectionPolicy {
            minimum_objects: usize::MAX,
            growth_factor: 2,
            young_objects: usize::MAX,
        };
        let mut session = Session::new(options(never));
        let roots = [product, twelve, eleven].map(|term| session.enter(&store, term).unwrap());
        let applied = session.apply(roots[0], &roots[1..]).unwrap();
        let before = session.size().heap_objects;
        let (_, quiet) = finish(&mut session, applied);
        let allocated = session.size().heap_objects - before;
        // A collection in the middle of the run copies the run's work.
        let early = CollectionPolicy {
            minimum_objects: allocated / 2,
            growth_factor: 2,
            young_objects: usize::MAX,
        };
        let (normal_form, alone) = alone(&mut store, term, options(early));
        assert!(alone.collections > 0);
        // Collected when one run more would fill the heap, the session
        // collects before each run from the second on, never in one, and
        // keeps only what its roots hold.
        let policy = CollectionPolicy {
            minimum_objects: allocated * 3 / 2,
            growth_factor: 2,
            young_objects: usize::MAX,
        };
        let mut session = Session::new(options(policy));
        let roots = [product, twelve, eleven].map(|term| session.enter(&store, term).unwrap());
        for run in 0..6 {
            let applied = session.apply(roots[0], &roots[1..]).unwrap();
            let (found, call) = finish(&mut session, applied);
            assert_eq!(found, session.normal_form(applied).unwrap().unwrap());
            assert_eq!(session.read(applied, &mut store).unwrap(), Some(normal_form));
            assert_eq!(call.beta_steps, quiet.beta_steps);
            assert_eq!(call.collections, u64::from(run > 0), "run {run}");
            assert!(
                call.peak_survivors < alone.peak_survivors,
                "{} kept before run {run}, {} in the middle of one",
                call.peak_survivors,
                alone.peak_survivors
            );
            session.release(applied).unwrap();
        }
    }
}

/// Terms that each start the computation `(λx. x) (λg. g I)`, shared by
/// every term of the program, and then compute a product of twelve and
/// another numeral that does not mention it again: those of the runs of
/// [`a_computation_the_next_root_starts_survives_a_collection_before_its_run`].
fn starting_a_shared_computation(store: &mut TermStore) -> Vec<TermId> {
    (0..5)
        .map(|run| {
            let product = format!("(λm n f x. m (n f) x) {} {}", church(12), church(10 + run));
            parse(store, &format!("(λx. x) (λg. g (λy. y)) (λv. {product})"))
        })
        .collect()
}

/// The beta-steps of normalising each of `terms`, entered one after the
/// other and released once normalised, in a session with `options`.
fn beta_steps_of_each(store: &TermStore, terms: &[TermId], options: MachineOptions) -> Vec<u64> {
    let mut session = Session::new(options);
    let mut steps = Vec::new();
    for &term in terms {
        let root = session.enter(store, term).unwrap();
        steps.push(finish(&mut session, root).1.beta_steps);
        session.release(root).unwrap();
    }
    steps
}

#[test]
fn a_computation_the_next_root_starts_survives_a_collection_before_its_run() {
    let mut store = TermStore::new();
    let terms = starting_a_shared_computation(&mut store);
    let options = |collection| MachineOptions { share_closed_subterms: true, collection };
    let never = CollectionPolicy {
        minimum_objects: usize::MAX,
        growth_factor: 2,
        young_objects: usize::MAX,
    };
    let uncollected = beta_steps_of_each(&store, &terms, options(never));
    // What a run allocates, about the same for every product.
    let mut session = Session::new(options(never));
    let root = session.enter(&store, terms[0]).unwrap();
    let before = session.size().heap_objects;
    finish(&mut session, root);
    let allocated = session.size().heap_objects - before;
    // Collected before every run but the first, never in one (the products
    // grow, each by less than a half): the computation the run starts
    // first survives, as with no collection.
    let policy = CollectionPolicy {
        minimum_objects: allocated * 2,
        growth_factor: 2,
        young_objects: usize::MAX,
    };
    let mut session = Session::new(options(policy));
    for (run, &term) in terms.iter().enumerate() {
        let root = session.enter(&store, term).unwrap();
        let call = finish(&mut session, root).1;
        assert_eq!(call.collections, u64::from(run > 0), "run {run}");
        assert_eq!(call.beta_steps, uncollected[run], "run {run}");
        session.release(root).unwrap();
    }
    // Collected in the middle of every run, once the product has begun,
    // where nothing that can still run starts the computation, nor the
    // product applied to its first numeral, closed too: each run after the
    // first computes both again, a beta-step each.
    let stressed = beta_steps_of_each(&store, &terms, options(CollectionPolicy::STRESS));
    assert_eq!(stressed[0], uncollected[0]);
    for run in 1..terms.len() {
        assert_eq!(stressed[run], uncollected[run] + 2, "run {run}");
    }
}
