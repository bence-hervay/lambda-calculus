//! A session's state written as one term: the chain of its roots, at the
//! start, in the middle of a run, after releases, its cost and its limit.

use lambda_term::{Node, NodeLimit};

use super::*;
use crate::machine::session::{RootId, Session, SessionError, SessionForm};
use crate::machine::{BindingKind, MachineError, TooManyNodes};

const ADDITION: &str = "(λm n f x. m f (n f x))";
const PRODUCT: &str = "(λm n f. m (n f))";

/// A definition that prepares its first argument before it takes the
/// second: it finds whether `m m` is even, which takes beta-steps in
/// proportion to it, and then selects its second argument or the identity.
const PREPARING: &str =
    "(λm. (λp. λv. p v (λx. x)) ((λa b f. a (b f)) m m (λb. b (λx y. y) (λx y. x)) (λx y. x)))";

/// Normalises `root` to the end, and returns the beta-steps it took.
fn finish(session: &mut Session, root: RootId) -> u64 {
    let reduction = session.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    assert!(reduction.is_finished());
    reduction.metrics.beta_steps
}

/// The session's form, with no limit.
fn form_of(session: &mut Session, store: &mut TermStore) -> SessionForm {
    session.shared_form(store, NodeLimit::UNLIMITED).unwrap()
}

/// The normal forms in the tuple that `form` reduces to.
fn reduced(store: &mut TermStore, form: &SessionForm) -> Vec<TermId> {
    let mut machine = Machine::new(store, form.form.term(), MachineOptions::DEFAULT).unwrap();
    machine.run(store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    let Node::Abs(mut tuple) = store.node(machine.result().unwrap()) else {
        panic!("a tuple is an abstraction")
    };
    let mut elements = Vec::new();
    while let Node::App(function, argument) = store.node(tuple) {
        elements.push(argument);
        tuple = function;
    }
    elements.reverse();
    elements
}

/// The roots of a definition prepared with a constant and applied to a
/// vector: the matrix, the definition, the definition prepared, the vector
/// and the application; with `passed_on`, also a root that passes the
/// application on, `(λx y. x) a`.
fn prepared(session: &mut Session, store: &mut TermStore, passed_on: bool) -> Vec<RootId> {
    let mut enter = |source: &str| {
        let term = parse(store, source);
        session.enter(store, term).unwrap()
    };
    let (matrix, definition) = (enter(&church(6)), enter(PREPARING));
    let vector = enter(&church(1));
    let constant = enter("(λx y. x)");
    let prepared = session.apply(definition, &[matrix]).unwrap();
    let applied = session.apply(prepared, &[vector]).unwrap();
    let mut roots = vec![matrix, definition, vector, constant, prepared, applied];
    if passed_on {
        roots.push(session.apply(constant, &[applied]).unwrap());
    }
    roots
}

/// The normal forms of `roots`, each normalised to the end in turn.
fn normal_forms(session: &mut Session, store: &mut TermStore, roots: &[RootId]) -> Vec<TermId> {
    roots
        .iter()
        .map(|&root| {
            finish(session, root);
            session.read(root, store).unwrap().expect("normalised")
        })
        .collect()
}

#[test]
fn before_any_run_a_session_is_the_chain_it_was_built_from() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let mut session = Session::new(options);
        let mut entered = Vec::new();
        for source in [church(3), church(4), ADDITION.to_owned(), PRODUCT.to_owned()] {
            let term = parse(&mut store, &source);
            entered.push(session.enter(&store, term).unwrap());
        }
        let sum = session.apply(entered[2], &[entered[0], entered[1]]).unwrap();
        let square = session.apply(entered[3], &[sum, sum]).unwrap();
        let form = form_of(&mut session, &mut store);
        let chain = format!(
            "(λa. (λb. (λc. (λd. (λe. (λg. λf. f a b c d e g) (d e e)) (c a b)) {PRODUCT}) \
             {ADDITION}) {}) {}",
            church(4),
            church(3)
        );
        assert_eq!(form.form.term(), parse(&mut store, &chain), "{options:?}");
        assert_eq!(form.roots, [entered[0], entered[1], entered[2], entered[3], sum, square]);
        // The terms entered are abstractions, values from the start.
        let kinds = [[BindingKind::Value; 4].as_slice(), &[BindingKind::Computation; 2]].concat();
        assert_eq!(form.form.bindings().kinds(), kinds);
        assert_eq!(form.form.abstractions_read_back(), 0);
    }
}

#[test]
fn a_paused_run_is_bound_as_its_work_and_a_finished_root_as_its_normal_form() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let mut session = Session::new(options);
        let roots = prepared(&mut session, &mut store, false);
        let applied = roots[5];
        let mut reduction =
            session.normalize(applied, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
        let mut in_progress = 0;
        while !reduction.is_finished() {
            let form = form_of(&mut session, &mut store);
            in_progress += usize::from(form.form.bindings().count(BindingKind::InProgress) > 0);
            reduction = session.resume(Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
        }
        assert!(in_progress > 10, "{options:?}: {in_progress}");
        let form = form_of(&mut session, &mut store);
        let bindings = form.form.bindings();
        assert_eq!(bindings.count(BindingKind::InProgress), 0);
        // The application is the last root, and its binding the last at the
        // root: its normal form, which only the tuple uses.
        assert_eq!(bindings.kinds().last(), Some(&BindingKind::NormalForm));
        assert_eq!(form.form.abstractions_read_back(), 0);
        let one = parse(&mut store, &church(1));
        assert_eq!(reduced(&mut store, &form)[5], one);
    }
}

#[test]
fn a_released_root_leaves_the_tuple_and_the_chain_once_nothing_held_reaches_it() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let mut session = Session::new(options);
        let mut entered = Vec::new();
        for source in [church(3), church(4), ADDITION.to_owned()] {
            let term = parse(&mut store, &source);
            entered.push(session.enter(&store, term).unwrap());
        }
        let [three, four, addition] = [entered[0], entered[1], entered[2]];
        let sum = session.apply(addition, &[three, four]).unwrap();
        // Released, four is still what the sum adds, written in its place.
        session.release(four).unwrap();
        let form = form_of(&mut session, &mut store);
        let chain =
            format!("(λa. (λc. (λe. λf. f a c e) (c a {})) {ADDITION}) {}", church(4), church(3));
        assert_eq!(form.form.term(), parse(&mut store, &chain), "{options:?}");
        assert_eq!(form.roots, [three, addition, sum]);
        // Once the sum goes, nothing holds four.
        session.release(sum).unwrap();
        let form = form_of(&mut session, &mut store);
        let chain = format!("(λa. (λc. λf. f a c) {ADDITION}) {}", church(3));
        assert_eq!(form.form.term(), parse(&mut store, &chain));
        assert_eq!(form.roots, [three, addition]);
    }
}

#[test]
fn the_run_of_a_released_root_is_kept_where_held_roots_reach_it() {
    for options in machine_options() {
        for passed_on in [false, true] {
            let mut store = TermStore::new();
            let mut reference = Session::new(options);
            let roots = prepared(&mut reference, &mut store, passed_on);
            let expected = normal_forms(&mut reference, &mut store, &roots);
            let mut session = Session::new(options);
            let roots = prepared(&mut session, &mut store, passed_on);
            let applied = roots[5];
            let mut reduction =
                session.normalize(applied, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            session.release(applied).unwrap();
            let held: Vec<RootId> = roots.iter().copied().filter(|&root| root != applied).collect();
            let wanted: Vec<TermId> = (expected.iter().enumerate())
                .filter(|&(position, _)| position != 5)
                .map(|(_, &normal_form)| normal_form)
                .collect();
            let mut in_progress = 0;
            while !reduction.is_finished() {
                let form = form_of(&mut session, &mut store);
                assert_eq!(form.roots, held);
                assert_eq!(reduced(&mut store, &form), wanted, "{options:?} {passed_on}");
                in_progress += usize::from(form.form.bindings().count(BindingKind::InProgress) > 0);
                reduction = session.resume(Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            }
            // The preparation the run started is a held root's work; the
            // application passed on is reached only through the root that
            // passes it on.
            assert!(in_progress > 10, "{options:?} {passed_on}: {in_progress}");
            assert_eq!(normal_forms(&mut session, &mut store, &held), wanted);
        }
    }
}

#[test]
fn a_session_resumed_from_its_form_takes_the_steps_left_and_one_a_binding() {
    // Two applications of a definition prepared once, the only roots held:
    // the first is released once normalised.
    let build = |session: &mut Session, store: &mut TermStore| {
        let roots = prepared(session, store, false);
        let vector = parse(store, &church(2));
        let vector = session.enter(store, vector).unwrap();
        let second = session.apply(roots[4], &[vector]).unwrap();
        for root in roots[..5].iter().copied().chain([vector]) {
            session.release(root).unwrap();
        }
        (roots[5], second)
    };
    for options in machine_options() {
        let mut store = TermStore::new();
        let mut reference = Session::new(options);
        let (first, second) = build(&mut reference, &mut store);
        let totals = [finish(&mut reference, first), finish(&mut reference, second)];
        let mut session = Session::new(options);
        let (first, second) = build(&mut session, &mut store);
        let (mut lawful, mut read_back) = (0, 0);
        for (root, total, after) in [(first, totals[0], totals[1]), (second, totals[1], 0)] {
            let mut done = 0;
            let mut reduction =
                session.normalize(root, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            loop {
                done += reduction.metrics.beta_steps;
                if reduction.is_finished() {
                    break;
                }
                let form = form_of(&mut session, &mut store).form;
                let law = total - done + after + form.bindings().len() as u64;
                let mut resumed = Machine::new(&store, form.term(), options).unwrap();
                resumed.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
                let took = resumed.metrics().beta_steps;
                if form.abstractions_read_back() > 0 {
                    read_back += 1;
                } else {
                    lawful += 1;
                    assert!(
                        took == law || (took < law && options.share_closed_subterms),
                        "after {done} steps of {root} under {options:?}, the law allows {law} \
                         and the form takes {took}"
                    );
                }
                reduction = session.resume(Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            }
            assert_eq!(done, total);
            if root == first {
                session.release(first).unwrap();
            }
        }
        assert!(lawful > 10 * read_back.max(1), "{options:?}: {lawful} and {read_back}");
    }
}

#[test]
fn a_session_form_adds_at_most_the_nodes_it_counts_and_changes_nothing_after() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let mut into = TermStore::new();
        let mut session = Session::new(options);
        let mut twin = Session::new(options);
        let roots = prepared(&mut session, &mut store, true);
        let twins = prepared(&mut twin, &mut store, true);
        let mut reductions = [(&mut session, roots[6]), (&mut twin, twins[6])]
            .map(|(session, root)| session.normalize(root, Fuel::steps(3), ReadBackLimit::DEFAULT));
        let mut pauses = 0;
        while !reductions[0].as_ref().unwrap().is_finished() {
            pauses += 1;
            let nodes = session.shared_form_nodes().unwrap();
            let before = into.len();
            let limit = NodeLimit::nodes(nodes - 1);
            assert_eq!(
                session.shared_form(&mut into, limit),
                Err(SessionError::Machine(MachineError::TooManyNodes(TooManyNodes {
                    nodes,
                    limit
                })))
            );
            assert_eq!(into.len(), before, "a refused form builds nothing");
            let form = session.shared_form(&mut into, NodeLimit::nodes(nodes)).unwrap();
            assert_eq!(form.form.nodes(), nodes);
            assert!((into.len() - before) as u64 <= nodes);
            reductions = [&mut session, &mut twin]
                .map(|session| session.resume(Fuel::steps(3), ReadBackLimit::DEFAULT));
            assert_eq!(reductions[0], reductions[1]);
        }
        assert!(pauses > 10, "{pauses}");
        assert_eq!(session.metrics(), twin.metrics());
        assert_eq!(
            normal_forms(&mut session, &mut store, &roots),
            normal_forms(&mut twin, &mut store, &twins)
        );
    }
}

/// The size of a session's state: its heap, its stack and its program.
fn state(session: &Session) -> u64 {
    let machine = &session.machine;
    (machine.heap.objects() + machine.stack.len() + machine.code.len()) as u64
}

/// What a session's form builds, and the work it takes, are in proportion
/// to the state it decodes, its heap, stack and program, at every pause of
/// runs that prepare a definition and apply it, with a growing number of
/// roots held. The constants are those of these programs: the largest
/// seen are about three nodes and seventeen tasks an object.
#[test]
fn a_session_form_is_in_proportion_to_what_the_session_holds() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let mut session = Session::new(options);
        let roots = prepared(&mut session, &mut store, true);
        let mut applications = vec![roots[5], roots[6]];
        for vector in 2..=6 {
            let term = parse(&mut store, &church(vector));
            let vector = session.enter(&store, term).unwrap();
            applications.push(session.apply(roots[4], &[vector]).unwrap());
        }
        let mut pauses = 0;
        for root in applications {
            let mut reduction =
                session.normalize(root, Fuel::steps(2), ReadBackLimit::DEFAULT).unwrap();
            while !reduction.is_finished() {
                pauses += 1;
                let form = form_of(&mut session, &mut store).form;
                let state = state(&session);
                assert!(
                    form.nodes() <= 4 * state && form.effort() <= 24 * state,
                    "a state of {state} objects decodes to {} nodes with an effort of {} under \
                     {options:?}",
                    form.nodes(),
                    form.effort()
                );
                reduction = session.resume(Fuel::steps(2), ReadBackLimit::DEFAULT).unwrap();
            }
        }
        assert!(pauses > 50, "{pauses}");
    }
}
