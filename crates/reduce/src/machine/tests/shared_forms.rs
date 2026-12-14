use lambda_term::{Index, Node, NodeLimit, TermSet};

use super::*;
use crate::machine::capacity::Capacity;
use crate::machine::error::MachineError;
use crate::machine::{BindingKind, Contractor, CopiedValues, SharedFormOptions, TooManyNodes};

/// A capacity of `levels` binders, with room for any program.
const fn levels(levels: u32) -> Capacity {
    Capacity { levels, instructions: Capacity::REPRESENTABLE.instructions }
}

/// The shared form of the machine's state, printed, with the kinds of its
/// bindings.
fn shown(machine: &mut Machine, store: &mut TermStore) -> (String, Vec<BindingKind>) {
    let form = machine.shared_form(store, NodeLimit::UNLIMITED).unwrap();
    (named::print(store, form.term()), form.bindings().kinds().to_vec())
}

/// Before the first step the shared form is the term itself, but for the
/// closed subterms it uses more than once, which the machine keeps once
/// and the form binds: abstractions always, and applications if the
/// machine shares them. At the end it is the normal form.
#[test]
fn before_the_first_step_the_shared_form_is_the_term_itself_and_at_the_end_the_normal_form() {
    let sources = [
        "λx. x".to_owned(),
        format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
        format!("λz. z ({IDENTITY} z) (λw. {IDENTITY} {IDENTITY} w)"),
        "p (λx. q x) ((λy. y) q)".to_owned(),
        format!("{} {}", church(3), church(2)),
    ];
    for options in machine_options() {
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let mut machine = Machine::new(&store, term, options).unwrap();
            let start = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
            let bindings = start.bindings();
            let applications = bindings.count(BindingKind::Computation);
            let abstractions = bindings.count(BindingKind::Value);
            assert_eq!(bindings.len(), applications + abstractions, "{source}");
            if !options.share_closed_subterms {
                assert_eq!(applications, 0, "{source}");
            }
            if !source.contains("(λx. x)") {
                assert_eq!((start.term(), bindings.len()), (term, 0), "{source}");
            }
            assert_eq!(start.contract(&mut store, NodeLimit::UNLIMITED), Ok(term), "{source}");
            let ran = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
            let end = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
            assert_eq!((Some(end.term()), end.bindings().len()), (ran.finished(), 0), "{source}");
        }
    }
}

#[test]
fn a_thunk_used_twice_is_bound_once_and_its_work_in_progress_is_its_definition() {
    // The argument is used twice. Its first use evaluates it while the
    // second waits below on the stack: one binding stands for both, and is
    // the work done so far.
    let source = "(λx. x x) ((λa. a) ((λb. b) (λy. y)))";
    let expected = [
        ("(λa. a a) ((λa. a) ((λa. a) (λa. a)))", vec![]),
        ("(λa. a a) ((λa. a) ((λa. a) (λa. a)))", vec![BindingKind::InProgress]),
        ("(λa. a a) ((λa. a) (λa. a))", vec![BindingKind::InProgress]),
        ("(λa. a) (λa. a)", vec![]),
        ("λa. a", vec![]),
    ];
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let mut machine = Machine::new(&store, term, options).unwrap();
        let mut shown_forms = vec![shown(&mut machine, &mut store)];
        while !machine
            .run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT)
            .unwrap()
            .is_finished()
        {
            shown_forms.push(shown(&mut machine, &mut store));
        }
        shown_forms.push(shown(&mut machine, &mut store));
        let expected: Vec<_> =
            expected.iter().map(|(term, kinds)| ((*term).to_owned(), kinds.clone())).collect();
        assert_eq!(shown_forms, expected, "{options:?}");
    }
}

#[test]
fn a_binding_between_binders_can_take_the_form_past_the_binders_the_machine_numbers() {
    // Under the binders of `a` and `b`, the argument `a b` is used twice
    // inside the binder of `c`: its binding goes between `b` and `c`, one
    // binder deeper than the machine ever is.
    let source = "λa b. (λx. λc. x (x c)) (a b)";
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let mut roomy = Machine::with_capacity(&store, term, options, levels(4)).unwrap();
        let mut tight = Machine::with_capacity(&store, term, options, levels(3)).unwrap();
        let mut refused = 0;
        loop {
            let read_back = ReadBackLimit::steps(roomy.metrics().read_back_steps + 2);
            let fits = roomy.run(&mut store, Fuel::steps(1), read_back).unwrap();
            let read_back = ReadBackLimit::steps(tight.metrics().read_back_steps + 2);
            assert_eq!(tight.run(&mut store, Fuel::steps(1), read_back).unwrap(), fits);
            if fits.is_finished() {
                break;
            }
            let form = roomy.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
            let nodes = store.len();
            match tight.shared_form(&mut store, NodeLimit::UNLIMITED) {
                Ok(other) => assert_eq!(other, form, "{options:?}"),
                Err(error) => {
                    assert!(
                        matches!(error, MachineError::TooManyBinders { limit, .. } if limit.get() == 3),
                        "{error:?}"
                    );
                    assert_eq!(store.len(), nodes, "nothing is built");
                    assert!(!form.bindings().is_empty());
                    refused += 1;
                }
            }
        }
        assert!(refused > 0, "{options:?}");
        assert_eq!(roomy.result(), tight.result());
    }
}

/// A program of the campaign's library family that never ends, and whose
/// state grows with every loop it makes.
const LOOP: &str = "(λa b c. (λd e. (λf. f f) (λf g h. d h (g h (λi j. f f j (e i h))))) a c b) \
                    ((λa b c. b c (λd. a d c)) (λa. a)) (λa. a) (λa. a) (λa. a)";

#[test]
fn a_shared_form_takes_exactly_the_nodes_it_counts_and_refuses_one_fewer() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, LOOP);
        let mut machine = Machine::new(&store, term, options).unwrap();
        for _ in 0..40 {
            let ran = machine.run(&mut store, Fuel::steps(3), ReadBackLimit::DEFAULT).unwrap();
            assert!(!ran.is_finished());
            let metrics = *machine.metrics();
            let nodes = machine.shared_form_nodes(&store).unwrap();
            let before = store.len();
            let limit = NodeLimit::nodes(nodes - 1);
            assert_eq!(
                machine.shared_form(&mut store, limit),
                Err(MachineError::TooManyNodes(TooManyNodes { nodes, limit })),
                "{options:?}"
            );
            assert_eq!(store.len(), before, "a refused form builds nothing");
            let form = machine.shared_form(&mut store, NodeLimit::nodes(nodes)).unwrap();
            assert_eq!(form.nodes(), nodes);
            assert!((store.len() - before) as u64 <= nodes);
            // Taking it again builds nothing, and the machine is as it was.
            let again = store.len();
            assert_eq!(machine.shared_form(&mut store, NodeLimit::nodes(nodes)).unwrap(), form);
            assert_eq!(store.len(), again);
            assert_eq!(*machine.metrics(), metrics);
        }
    }
}

/// The count of a contraction stops one node past its limit, since the
/// reduct it counts can be far larger than the form, and a contraction
/// refused builds nothing.
#[test]
fn a_contraction_counts_up_to_one_past_its_limit_and_refuses_beyond_it() {
    let mut store = TermStore::new();
    let term = parse(&mut store, LOOP);
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    let mut contractor = Contractor::new();
    let mut counted = 0;
    for _ in 0..20 {
        machine.run(&mut store, Fuel::steps(3), ReadBackLimit::DEFAULT).unwrap();
        let form = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
        let nodes = contractor.nodes(&store, &form, NodeLimit::UNLIMITED).unwrap();
        if nodes == 0 {
            continue;
        }
        counted += 1;
        assert_eq!(contractor.nodes(&store, &form, NodeLimit::nodes(nodes)), Ok(nodes));
        for limit in [nodes - 1, nodes / 2, 0].map(NodeLimit::nodes) {
            let refused = TooManyNodes { nodes: limit.get() + 1, limit };
            assert_eq!(contractor.nodes(&store, &form, limit), Err(refused));
            let before = store.len();
            assert_eq!(contractor.contract(&mut store, &form, limit), Err(refused));
            assert_eq!(store.len(), before);
        }
        let before = store.len();
        contractor.contract(&mut store, &form, NodeLimit::nodes(nodes)).unwrap();
        assert!((store.len() - before) as u64 <= nodes);
    }
    assert!(counted > 15, "{counted}");
}

/// A term of the campaign's deep family: in its normal form, whose tree
/// has some 10¹³ nodes, the machine shares nearly everything.
const DEEP: &str = "(λa. a (a a)) (λa b. (λc. c (c c)) ((λc. (λd. d (d a)) ((λd. d (d b)) a)) \
                    (λc. (λd. d (d a)) ((λd. d (d c)) a ((λd e f g h i j k l m n o p q r s t u v \
                    w x y z a1 b1 c1 d1 e1 f1 g1 h1 i1 j1 k1 l1 m1 n1 o1 p1 q1 r1 s1 t1 u1 v1 w1 \
                    x1 y1 z1 a2 b2 c2 d2 e2 f2 g2 h2 i2 j2 k2 l2 m2. h1) c b c b a b a c a a a b b \
                    a b a a b b b a a a b a a a a b a a a a b c a c a c c a a a b a a b c c c c c c \
                    c c c c c c c c c)) c)))";

/// The size of the machine's state: its heap, its stack and its program.
fn state(machine: &Machine) -> u64 {
    (machine.heap.objects() + machine.stack.len() + machine.code.len()) as u64
}

/// What a shared form builds, and the work it takes, are in proportion to
/// the state it decodes, its heap, stack and program, at every pause of a
/// run whose state grows with every loop and of one whose normal form is a
/// tree of some 10¹³ nodes. The constants are those of these programs:
/// the program counts once, but an abstraction is written once for every
/// closure of it the state holds, at the size of its code.
#[test]
fn a_shared_form_is_in_proportion_to_the_state_it_decodes() {
    for (source, nodes_per_object, effort_per_object) in [(LOOP, 2, 16), (DEEP, 8, 64)] {
        for options in machine_options() {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let mut machine = Machine::new(&store, term, options).unwrap();
            let mut pauses = 0;
            while pauses < 200
                && !machine
                    .run(&mut store, Fuel::steps(2), ReadBackLimit::DEFAULT)
                    .unwrap()
                    .is_finished()
            {
                pauses += 1;
                let form = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
                let state = state(&machine);
                assert!(
                    form.nodes() <= nodes_per_object * state
                        && form.effort() <= effort_per_object * state,
                    "after {} steps under {options:?}, a state of {state} objects decodes to \
                     {} nodes with an effort of {}",
                    machine.metrics().beta_steps,
                    form.nodes(),
                    form.effort()
                );
            }
            assert!(pauses > 50, "{pauses}");
        }
    }
}

/// A constant, a closed term in normal form, is written as the term it was
/// compiled from, wherever the state holds it: as code yet to run, as a
/// thunk's value, or as the body of an abstraction applied. However large
/// it is, a form costs the same work, the same nodes and the same memory,
/// and holds the constant itself; a model's weights are such constants.
#[test]
fn a_constant_costs_a_shared_form_the_same_whatever_its_size() {
    // Whether its value is bound or written where it is used.
    let copies = [CopiedValues::NONE, CopiedValues::ALL];
    for (options, copied_values) in machine_options()
        .into_iter()
        .flat_map(|options| copies.map(|copied_values| (options, copied_values)))
    {
        let written = SharedFormOptions { copied_values };
        let mut costs = Vec::new();
        for size in [10, 1_000] {
            let mut store = TermStore::new();
            let large = parse(&mut store, &church(size));
            let source = format!("(λc. p (c q) c c) (λg. {})", church(size));
            let term = parse(&mut store, &source);
            let mut machine = Machine::new(&store, term, options).unwrap();
            let mut forms = Vec::new();
            // Before the first step, and after the binding of the constant,
            // paused at its application with its thunk evaluated.
            for _ in 0..2 {
                let form =
                    machine.shared_form_with(&mut store, NodeLimit::UNLIMITED, written).unwrap();
                let reduct = machine.reduct(&mut store).unwrap().term;
                assert_eq!(form.contract(&mut store, NodeLimit::UNLIMITED), Ok(reduct));
                assert!(
                    occurs(&store, form.term(), large),
                    "{}",
                    named::print(&store, form.term())
                );
                forms.push((form.nodes(), form.effort(), machine.decoding_memory()));
                machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            }
            assert_eq!(machine.metrics().beta_steps, 2);
            costs.push(forms);
        }
        assert_eq!(costs[0], costs[1], "{options:?}, {copied_values:?}");
    }
}

/// A chain of `length` bindings, the first the identity and each other
/// the first applied to the one before, under which a tuple holds all of
/// them: the first is used from under every binding, and all of them from
/// under the last.
fn chain(store: &mut TermStore, length: u32) -> TermId {
    let tuple = (0..length).fold(store.var(Index::ZERO), |tuple, place| {
        let bound = store.var(Index::new(length - place));
        store.app(tuple, bound)
    });
    let mut term = store.abs(tuple);
    for place in (0..length).rev() {
        let definition = if place == 0 {
            let variable = store.var(Index::ZERO);
            store.abs(variable)
        } else {
            let first = store.var(Index::new(place - 1));
            let before = store.var(Index::ZERO);
            store.app(first, before)
        };
        let body = store.abs(term);
        term = store.app(body, definition);
    }
    term
}

#[test]
fn a_variable_bound_far_out_is_written_as_the_reduct_has_it() {
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = chain(&mut store, 200);
        let mut machine = Machine::new(&store, term, options).unwrap();
        let mut taken = 0;
        for steps in [0, 1, 4, 60, 135, 200, 260, 1_000] {
            machine.run(&mut store, Fuel::steps(steps - taken), ReadBackLimit::DEFAULT).unwrap();
            taken = steps;
            let nodes = machine.shared_form_nodes(&store).unwrap();
            let form = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
            assert_eq!(form.nodes(), nodes);
            let reduct = machine.reduct(&mut store).unwrap().term;
            assert_eq!(
                form.contract(&mut store, NodeLimit::UNLIMITED),
                Ok(reduct),
                "{options:?} after {steps} steps"
            );
        }
    }
}

/// A display of two by two pixels, one full and three empty.
const DISPLAY: &str = "λs. s (λa b. a) (λa b. b) (λa b. b) (λa b. b)";

/// The display with its empty pixel computed, by the first step of its
/// thunk, and used in three places; the identity is an argument twice.
const COMPUTED_PIXEL: &str = "(λe. e (λd. d) (λd. d) (λs. s (λa b. a) e e e)) ((λp. p) (λa b. b))";

#[test]
fn a_closed_value_used_in_several_places_is_written_in_each() {
    let source = format!("(λx y. x) ({DISPLAY}) (λz. z)");
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let display = parse(&mut store, DISPLAY);
        let mut machine = Machine::new(&store, term, options).unwrap();
        for steps in 0..3 {
            let form = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
            let shown = named::print(&store, form.term());
            assert!(occurs(&store, form.term(), display), "{options:?}, {steps} steps: {shown}");
            assert_eq!(form.bindings().len(), 0, "{options:?}, {steps} steps: {shown}");
            let reduct = machine.reduct(&mut store).unwrap().term;
            assert_eq!(form.contract(&mut store, NodeLimit::UNLIMITED), Ok(reduct));
            machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
        }
    }
}

#[test]
fn a_closed_value_computed_once_is_bound_until_it_is_computed_and_then_written_in_each_place() {
    // The empty pixel is computed, by the first step of its thunk, and
    // used three times.
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, COMPUTED_PIXEL);
        let display = parse(&mut store, DISPLAY);
        let mut machine = Machine::new(&store, term, options).unwrap();
        let mut steps = 0;
        loop {
            let form = machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
            let shown = named::print(&store, form.term());
            let reduct = machine.reduct(&mut store).unwrap().term;
            assert_eq!(form.contract(&mut store, NodeLimit::UNLIMITED), Ok(reduct), "{shown}");
            // Bound while it is a computation, whose work the binding
            // shares; written in place once it is a value.
            let computed = steps >= 2;
            let expected = usize::from(!computed && steps >= 1);
            assert_eq!(form.bindings().len(), expected, "{options:?}, {steps} steps: {shown}");
            if computed {
                assert!(occurs(&store, form.term(), display), "{options:?}, {steps}: {shown}");
            }
            let ran = machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            if ran.finished().is_some() {
                assert_eq!(ran.finished(), Some(display));
                break;
            }
            steps += 1;
        }
        assert_eq!(steps, 4);
    }
}

#[test]
fn a_closed_value_is_written_in_each_place_up_to_the_nodes_chosen_and_bound_past_them() {
    // After two steps the empty pixel, of three nodes, is computed, and
    // used in three places, and the identity, of two, is an argument twice.
    let cases = [
        (CopiedValues::NONE, 2),
        (CopiedValues::up_to(2), 1),
        (CopiedValues::up_to(3), 0),
        (CopiedValues::DEFAULT, 0),
        (CopiedValues::ALL, 0),
    ];
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, COMPUTED_PIXEL);
        let mut machine = Machine::new(&store, term, options).unwrap();
        machine.run(&mut store, Fuel::steps(2), ReadBackLimit::DEFAULT).unwrap();
        let reduct = machine.reduct(&mut store).unwrap().term;
        for (copied_values, bindings) in cases {
            let written = SharedFormOptions { copied_values };
            let nodes = machine.shared_form_nodes_with(&store, written).unwrap();
            let form = machine.shared_form_with(&mut store, NodeLimit::UNLIMITED, written).unwrap();
            let shown = named::print(&store, form.term());
            assert_eq!(form.nodes(), nodes, "{copied_values:?}");
            assert_eq!(form.bindings().len(), bindings, "{copied_values:?}: {shown}");
            assert_eq!(form.contract(&mut store, NodeLimit::UNLIMITED), Ok(reduct));
        }
    }
}

/// Whether `part` is a subterm of `term`, by the graph.
fn occurs(store: &TermStore, term: TermId, part: TermId) -> bool {
    let mut seen = TermSet::new();
    let mut stack = vec![term];
    while let Some(term) = stack.pop() {
        if term == part {
            return true;
        }
        if seen.insert(term) {
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => stack.push(body),
                Node::App(function, argument) => stack.extend([function, argument]),
            }
        }
    }
    false
}

/// The memory the decoding keeps, in bytes, for every object of the
/// largest state it has decoded: its heap, its stack and its program.
const DECODING_BYTES_PER_OBJECT: u64 = 192;

/// The memory the decoding keeps besides, in bytes: the least room its
/// hash maps keep.
const DECODING_BYTES_FIXED: u64 = 64 * 1024;

/// What decoding shared forms keeps between decodings is in proportion to
/// the largest state it has decoded, at every pause of a run whose state
/// grows with every loop and of one whose normal form is a tree of some
/// 10¹³ nodes.
#[test]
fn the_memory_a_decoding_keeps_is_in_proportion_to_the_largest_state_decoded() {
    for source in [LOOP, DEEP] {
        for options in machine_options() {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let mut machine = Machine::new(&store, term, options).unwrap();
            let mut largest = 0;
            while !machine
                .run(&mut store, Fuel::steps(500), ReadBackLimit::DEFAULT)
                .unwrap()
                .is_finished()
                && machine.metrics().beta_steps < 8_000
            {
                machine.shared_form(&mut store, NodeLimit::UNLIMITED).unwrap();
                largest = largest.max(state(&machine));
                let bytes = machine.decoding_memory().bytes;
                assert!(
                    bytes <= DECODING_BYTES_PER_OBJECT * largest + DECODING_BYTES_FIXED,
                    "{bytes} bytes kept for a largest state of {largest} objects under \
                     {options:?}"
                );
            }
        }
    }
}

/// Written into a store of the caller's, the shared form is the one the
/// machine writes into its own store, and the machine's store is left as
/// it was: a timelapse that looks at every step and drops each look keeps
/// no look in the run's store.
#[test]
fn a_shared_form_written_into_another_store_is_the_same_and_the_machines_store_does_not_grow() {
    let source = format!("{} {}", church(5), church(3));
    for options in machine_options() {
        // Three machines run alike, a beta-step at a time: one written out
        // into its own store at every step, one into other stores, and one
        // never written out.
        let mut own = TermStore::new();
        let term = parse(&mut own, &source);
        let (mut watched, mut bare) = (own.clone(), own.clone());
        let mut reference = Machine::new(&own, term, options).unwrap();
        let mut machine = Machine::new(&watched, term, options).unwrap();
        let mut unwatched = Machine::new(&bare, term, options).unwrap();
        let mut reused = TermStore::new();
        let mut looks = 0;
        loop {
            let step = Fuel::steps(1);
            let ran = reference.run(&mut own, step, ReadBackLimit::DEFAULT).unwrap();
            machine.run(&mut watched, step, ReadBackLimit::DEFAULT).unwrap();
            unwatched.run(&mut bare, step, ReadBackLimit::DEFAULT).unwrap();
            if ran.is_finished() {
                break;
            }
            let expected = reference.shared_form(&mut own, NodeLimit::UNLIMITED).unwrap();
            let before = watched.len();
            let mut look = TermStore::new();
            let nodes = machine.shared_form_into_nodes(&watched).unwrap();
            let form = machine.shared_form_into(&watched, &mut look, NodeLimit::UNLIMITED).unwrap();
            assert_eq!(watched.len(), before);
            assert_eq!(form.nodes(), nodes);
            assert!(look.len() as u64 <= nodes, "{} nodes, {nodes} counted", look.len());
            assert_eq!(own.import(&look, form.term()), expected.term());
            assert_eq!(form.bindings(), expected.bindings());
            let contracted = form.contract(&mut look, NodeLimit::UNLIMITED).unwrap();
            let reduct = expected.contract(&mut own, NodeLimit::UNLIMITED).unwrap();
            assert_eq!(own.import(&look, contracted), reduct);
            // A store reused from look to look is given the same form.
            let again =
                machine.shared_form_into(&watched, &mut reused, NodeLimit::UNLIMITED).unwrap();
            assert_eq!(own.import(&reused, again.term()), expected.term());
            looks += 1;
        }
        assert!(looks > 50, "{looks} looks");
        // The run wrote into its store what it writes unwatched, and nothing
        // of the looks.
        assert_eq!(watched.len(), bare.len(), "{options:?}");
        assert!(own.len() > bare.len());
    }
}

#[test]
fn a_shared_form_too_large_for_another_store_builds_nothing_there() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{} {}", church(3), church(3)));
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    machine.run(&mut store, Fuel::steps(6), ReadBackLimit::DEFAULT).unwrap();
    let nodes = machine.shared_form_into_nodes(&store).unwrap();
    let mut into = TermStore::new();
    let limit = NodeLimit::nodes(nodes - 1);
    assert_eq!(
        machine.shared_form_into(&store, &mut into, limit),
        Err(MachineError::TooManyNodes(TooManyNodes { nodes, limit }))
    );
    assert_eq!(into.len(), 0);
    let form = machine.shared_form_into(&store, &mut into, NodeLimit::nodes(nodes)).unwrap();
    assert_eq!(form.nodes(), nodes);
}
