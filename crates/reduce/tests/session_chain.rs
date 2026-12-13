//! A session against the chain of bindings it stands for, reduced as one
//! term: the same normal forms, and the same beta-steps but the one each
//! binding takes, whatever order the roots are normalised in, and whether
//! the session compacts never or at every run; and the session's state
//! taken as one term at every stop of its runs, which reduces to the
//! normal forms of the roots it holds.

use lambda_reduce::{
    BindingKind, CollectionPolicy, CompactionPolicy, Fuel, MachineMetrics, MachineOptions,
    ReadBackLimit, RootId, Session, SessionError, SessionOptions, normalize_with,
};
use lambda_syntax::named;
use lambda_term::{Index, Node, NodeLimit, TermId, TermStore};

/// A binding of a chain: a closed term entered, or an application of
/// earlier bindings, by their positions.
enum Definition {
    Enter(String),
    Apply(usize, Vec<usize>),
}

fn enter(source: impl Into<String>) -> Definition {
    Definition::Enter(source.into())
}

fn church(number: u32) -> String {
    format!("(λf x. {}x{})", "f (".repeat(number as usize), ")".repeat(number as usize))
}

/// Every combination of sharing, collecting and compacting.
fn every_option() -> Vec<SessionOptions> {
    let mut options = Vec::new();
    for compaction in [CompactionPolicy::NEVER, CompactionPolicy::STRESS] {
        for collection in [CollectionPolicy::DEFAULT, CollectionPolicy::STRESS] {
            for share_closed_subterms in [true, false] {
                let machine = MachineOptions { share_closed_subterms, collection };
                options.push(SessionOptions { machine, compaction });
            }
        }
    }
    options
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    named::parse(source, store).expect("the term parses")
}

/// The chain as one term, `(λr₀. (λr₁. … (λf. f rₒ₁ rₒ₂ …) D₁) D₀`, its
/// tuple holding the roots of `order`.
fn chain_term(store: &mut TermStore, chain: &[Definition], order: &[usize]) -> TermId {
    let count = chain.len();
    let variable = |store: &mut TermStore, index: usize| {
        store.var(Index::new(u32::try_from(index).expect("a small chain")))
    };
    // Under the bindings and the tuple's own binder, root `i` is the
    // variable `count - i`.
    let mut tuple = variable(store, 0);
    for &root in order {
        let argument = variable(store, count - root);
        tuple = store.app(tuple, argument);
    }
    let mut term = store.abs(tuple);
    for (position, definition) in chain.iter().enumerate().rev() {
        // In the definition at `position`, root `i` is the variable
        // `position - 1 - i`.
        let definition = match definition {
            Definition::Enter(source) => parse(store, source),
            Definition::Apply(function, arguments) => {
                let mut applied = variable(store, position - 1 - function);
                for argument in arguments {
                    let argument = variable(store, position - 1 - argument);
                    applied = store.app(applied, argument);
                }
                applied
            }
        };
        let binding = store.abs(term);
        term = store.app(binding, definition);
    }
    term
}

/// A session holding the roots of `chain`, none normalised.
fn build(
    store: &mut TermStore,
    chain: &[Definition],
    options: SessionOptions,
) -> (Session, Vec<RootId>) {
    let mut session = Session::new(options);
    let mut roots: Vec<RootId> = Vec::new();
    for definition in chain {
        let root = match definition {
            Definition::Enter(source) => {
                let term = parse(store, source);
                session.enter(store, term).unwrap()
            }
            Definition::Apply(function, arguments) => {
                let arguments: Vec<RootId> = arguments.iter().map(|&root| roots[root]).collect();
                session.apply(roots[*function], &arguments).unwrap()
            }
        };
        roots.push(root);
    }
    (session, roots)
}

/// The normal forms of the roots of `order`, normalised by a session in
/// that order, the beta-steps each took, and the session's metrics.
fn by_session(
    store: &mut TermStore,
    chain: &[Definition],
    order: &[usize],
    options: SessionOptions,
) -> (Vec<TermId>, Vec<u64>, MachineMetrics) {
    let (mut session, roots) = build(store, chain, options);
    let mut normal_forms = Vec::new();
    let mut beta_steps = Vec::new();
    for &position in order {
        let reduction =
            session.normalize(roots[position], Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        assert!(reduction.is_finished());
        beta_steps.push(reduction.metrics.beta_steps);
        normal_forms.push(session.read(roots[position], store).unwrap().expect("normalised"));
    }
    if options.compaction == CompactionPolicy::STRESS {
        assert_eq!(session.compaction_metrics().compactions, order.len() as u64);
    }
    (normal_forms, beta_steps, *session.metrics())
}

/// The normal forms in the tuple of the chain reduced as one term, and the
/// beta-steps it took.
fn as_one_term(
    store: &mut TermStore,
    chain: &[Definition],
    order: &[usize],
    options: MachineOptions,
) -> (Vec<TermId>, u64) {
    let term = chain_term(store, chain, order);
    let reduction =
        normalize_with(store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT, options).unwrap();
    let normal_form = reduction.finished().expect("the chain is normalised");
    (elements(store, normal_form), reduction.metrics.beta_steps)
}

/// The elements of a tuple `λf. f a b …`, in order.
fn elements(store: &TermStore, tuple: TermId) -> Vec<TermId> {
    let Node::Abs(mut tuple) = store.node(tuple) else { panic!("a tuple is an abstraction") };
    let mut elements = Vec::new();
    while let Node::App(function, argument) = store.node(tuple) {
        elements.push(argument);
        tuple = function;
    }
    assert_eq!(store.node(tuple), Node::Var(Index::ZERO));
    elements.reverse();
    elements
}

/// Checks the session against the chain on `order`, under every option,
/// and returns the beta-steps of each root, under the first.
#[track_caller]
fn check(chain: &[Definition], order: &[usize]) -> Vec<u64> {
    let mut first = None;
    for options in every_option() {
        let mut store = TermStore::new();
        let (normal_forms, beta_steps, metrics) = by_session(&mut store, chain, order, options);
        let (expected, chain_steps) = as_one_term(&mut store, chain, order, options.machine);
        assert_eq!(normal_forms, expected, "{options:?}");
        assert_eq!(metrics.beta_steps, beta_steps.iter().sum::<u64>());
        // The chain takes one beta-step more a binding.
        assert_eq!(metrics.beta_steps + chain.len() as u64, chain_steps, "{options:?} {order:?}");
        first.get_or_insert(beta_steps);
    }
    first.expect("there are options")
}

/// A definition that prepares its first argument before it takes the
/// second: it finds whether `m m` is even, which takes beta-steps in
/// proportion to it, and then selects its second argument or the identity.
const PREPARING: &str =
    "(λm. (λp. λv. p v (λx. x)) ((λa b f. a (b f)) m m (λb. b (λx y. y) (λx y. x)) (λx y. x)))";

const ADDITION: &str = "(λm n f x. m f (n f x))";
const PRODUCT: &str = "(λm n f. m (n f))";

/// A chain, and the roots its tests normalise, in order.
type Case = (Vec<Definition>, Vec<usize>);

/// The matrix, the definition, the definition applied to the matrix as a
/// root of its own, and three vectors each applied to that root.
fn prepared_once() -> Case {
    let mut chain = vec![enter(church(6)), enter(PREPARING), Definition::Apply(1, vec![0])];
    let mut order = Vec::new();
    for vector in 1..=3 {
        chain.push(enter(church(vector)));
        chain.push(Definition::Apply(2, vec![chain.len() - 1]));
        order.push(chain.len() - 1);
    }
    (chain, order)
}

/// The definition applied to the matrix and each vector at once.
fn prepared_every_time() -> Case {
    let mut chain = vec![enter(church(6)), enter(PREPARING)];
    let mut order = Vec::new();
    for vector in 1..=3 {
        chain.push(enter(church(vector)));
        chain.push(Definition::Apply(1, vec![0, chain.len() - 1]));
        order.push(chain.len() - 1);
    }
    (chain, order)
}

/// Sums and products of numerals and of each other.
fn arithmetic() -> Case {
    let chain = vec![
        enter(church(3)),
        enter(church(4)),
        enter(ADDITION),
        enter(PRODUCT),
        Definition::Apply(2, vec![0, 1]),
        Definition::Apply(3, vec![4, 4]),
        Definition::Apply(3, vec![5, 0]),
        Definition::Apply(2, vec![4, 0]),
    ];
    (chain, vec![4, 5, 6, 7])
}

/// A partial application, normalised itself, which reads back its closure,
/// as well as applied.
fn partial_sums() -> Case {
    let chain = vec![
        enter(church(3)),
        enter(ADDITION),
        Definition::Apply(1, vec![0]),
        Definition::Apply(2, vec![0]),
        Definition::Apply(2, vec![3]),
    ];
    (chain, vec![2, 3, 4])
}

/// The preparing definition, prepared, normalised itself, and applied to
/// two vectors.
fn prepared_and_read_back() -> Case {
    let chain = vec![
        enter(church(6)),
        enter(PREPARING),
        Definition::Apply(1, vec![0]),
        enter(church(1)),
        Definition::Apply(2, vec![3]),
        enter(church(2)),
        Definition::Apply(2, vec![5]),
    ];
    (chain, vec![2, 4, 6])
}

/// A sum, passed on as it is, and read back under a binder.
fn passed_on() -> Case {
    let chain = vec![
        enter(church(3)),
        enter(church(4)),
        enter(ADDITION),
        Definition::Apply(2, vec![0, 1]),
        enter("(λx. x)"),
        Definition::Apply(4, vec![3]),
        enter("(λx y. x)"),
        Definition::Apply(6, vec![3]),
    ];
    (chain, vec![3, 5, 7])
}

/// The sum of two numerals, and its square.
fn squared_sum() -> Case {
    let chain = vec![
        enter(church(3)),
        enter(church(4)),
        enter(ADDITION),
        enter(PRODUCT),
        Definition::Apply(2, vec![0, 1]),
        Definition::Apply(3, vec![4, 4]),
    ];
    (chain, vec![4, 5])
}

#[test]
fn a_definition_applied_to_a_constant_once_is_prepared_once_for_every_application() {
    let (chain, order) = prepared_once();
    let shared = check(&chain, &order);
    // The first application prepares; the others only select.
    assert!(shared[0] > 100 + shared[1], "{shared:?}");
    assert_eq!(shared[1], shared[2]);
    // Applying the definition to the matrix and the vector at once
    // prepares again in every application.
    let (chain, order) = prepared_every_time();
    let unshared = check(&chain, &order);
    assert_eq!(unshared, [shared[0], shared[0], shared[0]]);
}

#[test]
fn every_order_of_normalising_takes_the_beta_steps_of_the_chain() {
    for (chain, order) in [arithmetic(), partial_sums(), prepared_and_read_back()] {
        check_every_order(&chain, &order);
    }
}

#[test]
fn a_root_passed_on_as_it_is_costs_less_normalised_before_the_root_it_passes_on() {
    let (chain, normalised) = passed_on();
    // Every order takes the beta-steps of its chain, which depend on the
    // order: normalised first, the root that passes the sum on is the
    // sum's own thunk by then, which keeps the normal form for both;
    // normalised once the sum has been evaluated, it holds the sum's weak
    // head normal form and reads it back again.
    let mut cheaper = Vec::new();
    let mut dearer = Vec::new();
    for order in permutations(&normalised) {
        let total: u64 = check(&chain, &order).iter().sum();
        if order[0] == 5 { &mut cheaper } else { &mut dearer }.push(total);
    }
    assert!(cheaper.windows(2).all(|pair| pair[0] == pair[1]), "{cheaper:?}");
    assert!(dearer.windows(2).all(|pair| pair[0] == pair[1]), "{dearer:?}");
    assert!(cheaper[0] < dearer[0], "{cheaper:?} against {dearer:?}");
}

/// Checks the session against the chain on every order of `normalised`,
/// and that the session takes as many beta-steps on each.
#[track_caller]
fn check_every_order(chain: &[Definition], normalised: &[usize]) {
    let totals: Vec<u64> = permutations(normalised)
        .iter()
        .map(|order| check(chain, order).iter().sum::<u64>())
        .collect();
    assert!(totals.windows(2).all(|pair| pair[0] == pair[1]), "{totals:?}");
}

/// Every order of `items`.
fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut orders = Vec::new();
    for (position, &item) in items.iter().enumerate() {
        let mut rest = items.to_vec();
        rest.remove(position);
        for mut order in permutations(&rest) {
            order.insert(0, item);
            orders.push(order);
        }
    }
    orders
}

#[test]
fn a_list_grown_a_root_at_a_time_keeps_its_older_roots_when_the_newer_are_released() {
    for compaction in [CompactionPolicy::NEVER, CompactionPolicy::STRESS] {
        let machine =
            MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
        grow_and_truncate_a_list(SessionOptions { machine, compaction });
    }
}

fn grow_and_truncate_a_list(options: SessionOptions) {
    let mut store = TermStore::new();
    let mut session = Session::new(options);
    let enter = |session: &mut Session, store: &mut TermStore, source: &str| {
        let term = parse(store, source);
        session.enter(store, term).unwrap()
    };
    let cons = enter(&mut session, &mut store, "(λh t c n. c h (t c n))");
    let nil = enter(&mut session, &mut store, "(λc n. n)");
    // The list newest first, a root a position.
    let mut lists = vec![nil];
    for entry in 1..=4 {
        let entry = enter(&mut session, &mut store, &church(entry));
        let older = *lists.last().expect("the empty list is there");
        lists.push(session.apply(cons, &[entry, older]).unwrap());
    }
    let longest = lists[4];
    session.normalize(longest, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    // A step failed: the two newest entries go.
    session.release(lists[4]).unwrap();
    session.release(lists[3]).unwrap();
    for (position, &list) in lists.iter().enumerate().take(3) {
        let reduction = session.normalize(list, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        let entries: String =
            (1..=position as u32).rev().map(|entry| format!("c {} (", church(entry))).collect();
        let expected = parse(&mut store, &format!("(λc n. {entries}n{})", ")".repeat(position)));
        assert_eq!(session.read(list, &mut store).unwrap(), Some(expected));
        assert!(reduction.is_finished());
    }
    assert_eq!(
        session.normalize(longest, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).map(|_| ()),
        Err(SessionError::Released { root: longest })
    );
}

#[test]
fn a_result_entered_again_stands_for_the_chain_with_its_normal_form_in_its_place() {
    let constants = || vec![enter(church(3)), enter(church(4)), enter(ADDITION), enter(PRODUCT)];
    // The sum applied as the root that produced it, and entered again as
    // the normal form read from it.
    let (applied, _) = squared_sum();
    let mut entered = constants();
    entered.extend([
        Definition::Apply(2, vec![0, 1]),
        enter(church(7)),
        Definition::Apply(3, vec![5, 5]),
    ]);
    let by_root = check(&applied, &[4, 5]);
    let by_term = check(&entered, &[4, 6]);
    for options in every_option() {
        let mut store = TermStore::new();
        let mut session = Session::new(options);
        let mut roots = Vec::new();
        for source in [church(3), church(4), ADDITION.to_owned(), PRODUCT.to_owned()] {
            let term = parse(&mut store, &source);
            roots.push(session.enter(&store, term).unwrap());
        }
        let sum = session.apply(roots[2], &[roots[0], roots[1]]).unwrap();
        let first = session.normalize(sum, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        let seven = session.read(sum, &mut store).unwrap().expect("normalised");
        assert_eq!(seven, parse(&mut store, &church(7)));
        let seven = session.enter(&store, seven).unwrap();
        let square = session.apply(roots[3], &[seven, seven]).unwrap();
        let second = session.normalize(square, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        let steps = [first.metrics.beta_steps, second.metrics.beta_steps];
        if options == every_option()[0] {
            assert_eq!(steps.as_slice(), by_term.as_slice());
        }
        assert_eq!(session.read(square, &mut store).unwrap(), Some(parse(&mut store, &church(49))));
    }
    // Both chains have the same normal forms, but not the same costs: the
    // root shares the sum's weak head normal form, which is applied again
    // at every use, and the normal form entered in its place is a numeral.
    assert_eq!(by_root[0], by_term[0]);
    assert!(by_root[1] > by_term[1], "{by_root:?} against {by_term:?}");
}

#[test]
fn releasing_what_a_step_made_keeps_what_the_constants_prepared() {
    for options in every_option() {
        let mut store = TermStore::new();
        let mut session = Session::new(options);
        let matrix = parse(&mut store, &church(6));
        let definition = parse(&mut store, PREPARING);
        let matrix = session.enter(&store, matrix).unwrap();
        let definition = session.enter(&store, definition).unwrap();
        let prepared = session.apply(definition, &[matrix]).unwrap();
        let mut costs = Vec::new();
        for step in 1..=4 {
            let vector = parse(&mut store, &church(step));
            let vector = session.enter(&store, vector).unwrap();
            let applied = session.apply(prepared, &[vector]).unwrap();
            let reduction =
                session.normalize(applied, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
            assert_eq!(
                session.read(applied, &mut store).unwrap(),
                Some(parse(&mut store, &church(step)))
            );
            costs.push(reduction.metrics);
            // The end of a step: everything but the constants goes.
            session.release(vector).unwrap();
            session.release(applied).unwrap();
        }
        // The preparation is made once and survives the collections
        // between the steps; what each step made does not.
        assert!(costs[0].beta_steps > 100 + costs[1].beta_steps, "{costs:?}");
        assert!(costs[1..].iter().all(|cost| cost.beta_steps == costs[1].beta_steps));
        if options.machine.collection == CollectionPolicy::STRESS {
            assert!(costs.iter().all(|cost| cost.collections > 0));
            assert_eq!(costs[2].peak_survivors, costs[3].peak_survivors, "{options:?} {costs:?}");
        }
    }
}

/// Normalises `root` to the end, and returns the beta-steps it took.
fn finish(session: &mut Session, root: RootId) -> u64 {
    let reduction = session.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    assert!(reduction.is_finished());
    reduction.metrics.beta_steps
}

#[test]
fn a_run_abandoned_in_evaluation_and_taken_up_again_takes_the_beta_steps_of_the_chain() {
    // A definition prepared with a constant and applied to two vectors:
    // every beta-step is evaluation's, since a numeral reads back in none.
    let (chain, _) = prepared_and_read_back();
    let steps = check(&chain, &[4, 6]);
    let total: u64 = steps.iter().sum();
    let expected = expected_normal_forms(&chain);
    for options in every_option() {
        for stop in 1..steps[0] {
            let mut store = TermStore::new();
            let (mut session, roots) = build(&mut store, &chain, options);
            let (first, second) = (roots[4], roots[6]);
            let paused =
                session.normalize(first, Fuel::steps(stop), ReadBackLimit::DEFAULT).unwrap();
            assert!(!paused.is_finished());
            assert_eq!(session.abandon(), Ok(first));
            check_form(&mut session, &mut store, &roots, &expected, false);
            // The other application, after the abandonment, finishes the
            // preparation the first had started; the first is then
            // normalised again from where it was left.
            let taken = paused.metrics.beta_steps
                + finish(&mut session, second)
                + finish(&mut session, first);
            assert_eq!(taken, total, "{options:?}, stopped at {stop}");
            let [one, two] = [1, 2].map(|number| parse(&mut store, &church(number)));
            assert_eq!(session.read(first, &mut store).unwrap(), Some(one));
            assert_eq!(session.read(second, &mut store).unwrap(), Some(two));
        }
    }
}

#[test]
fn a_run_abandoned_in_reading_back_reads_back_again() {
    let chain = vec![
        enter(church(3)),
        enter(church(4)),
        enter(ADDITION),
        Definition::Apply(2, vec![0, 1]),
        Definition::Apply(2, vec![3, 3]),
    ];
    let steps = check(&chain, &[3, 4]);
    let total: u64 = steps.iter().sum();
    let expected = expected_normal_forms(&chain);
    for options in every_option() {
        let mut more = 0;
        for stop in 1..steps[0] {
            let mut store = TermStore::new();
            let (mut session, roots) = build(&mut store, &chain, options);
            let (sum, double) = (roots[3], roots[4]);
            let paused = session.normalize(sum, Fuel::steps(stop), ReadBackLimit::DEFAULT).unwrap();
            assert_eq!(session.abandon(), Ok(sum));
            check_form(&mut session, &mut store, &roots, &expected, false);
            let taken = paused.metrics.beta_steps
                + finish(&mut session, sum)
                + finish(&mut session, double);
            let [seven, fourteen] = [7, 14].map(|number| parse(&mut store, &church(number)));
            assert_eq!(session.read(sum, &mut store).unwrap(), Some(seven));
            assert_eq!(session.read(double, &mut store).unwrap(), Some(fourteen));
            // The sum's beta-steps are taken under the binders of its
            // normal form, on thunks made there: those taken before the
            // run was abandoned are taken again.
            assert!(taken >= total, "{options:?}, stopped at {stop}");
            more = more.max(taken - total);
        }
        assert!(more > 0, "{options:?}");
        // Stopped by its limit on reading back, the same.
        let mut store = TermStore::new();
        let (mut session, roots) = build(&mut store, &chain, options);
        let paused = session.normalize(roots[3], Fuel::UNLIMITED, ReadBackLimit::steps(3)).unwrap();
        assert!(!paused.is_finished());
        assert_eq!(session.abandon(), Ok(roots[3]));
        finish(&mut session, roots[4]);
        finish(&mut session, roots[3]);
        let seven = parse(&mut store, &church(7));
        assert_eq!(session.read(roots[3], &mut store).unwrap(), Some(seven));
    }
}

/// The normal forms of every root of `chain`, from the chain reduced as one
/// term.
fn expected_normal_forms(chain: &[Definition]) -> (TermStore, Vec<TermId>) {
    let mut store = TermStore::new();
    let every: Vec<usize> = (0..chain.len()).collect();
    let (normal_forms, _) = as_one_term(&mut store, chain, &every, MachineOptions::DEFAULT);
    (store, normal_forms)
}

/// Checks the session's state taken as one term: its tuple holds `held`,
/// and it reduces to their normal forms, of `expected` and the store beside
/// them; with `contracted`, its bindings contracted too. Returns what its
/// bindings bind.
#[track_caller]
fn check_form(
    session: &mut Session,
    store: &mut TermStore,
    held: &[RootId],
    expected: &(TermStore, Vec<TermId>),
    contracted: bool,
) -> Vec<BindingKind> {
    let form = session.shared_form(store, NodeLimit::UNLIMITED).unwrap();
    assert_eq!(form.roots, held);
    let (expected_store, expected) = expected;
    let wanted: Vec<TermId> = held
        .iter()
        .map(|root| store.import(expected_store, expected[root.number() as usize]))
        .collect();
    let mut terms = vec![form.form.term()];
    if contracted {
        terms.push(form.form.contract(store, NodeLimit::UNLIMITED).unwrap());
    }
    for term in terms {
        let reduction = normalize_with(
            store,
            term,
            Fuel::UNLIMITED,
            ReadBackLimit::DEFAULT,
            MachineOptions::DEFAULT,
        )
        .unwrap();
        let normal_form = reduction.finished().expect("the form is normalised");
        assert_eq!(elements(store, normal_form), wanted);
    }
    form.form.bindings().kinds().to_vec()
}

/// Takes the session's state as one term at every stop of normalising
/// `order` one beta-step at a time, under every option, and checks that it
/// reduces to the normal forms of the roots it holds; under the first
/// option, its bindings contracted too. With `release`, each root is
/// released once it is normalised.
fn check_forms(chain: &[Definition], order: &[usize], release: bool) {
    let expected = expected_normal_forms(chain);
    for options in every_option() {
        let contracted = options == every_option()[0];
        let mut store = TermStore::new();
        let (mut session, roots) = build(&mut store, chain, options);
        let mut held = roots.clone();
        // Before any run it has a binding for every root, none started.
        let kinds = check_form(&mut session, &mut store, &held, &expected, contracted);
        assert!(kinds.len() >= chain.len());
        assert!(
            !kinds.iter().any(|&kind| {
                kind == BindingKind::InProgress || kind == BindingKind::NormalForm
            })
        );
        let (mut stops, mut in_progress) = (0, 0);
        for &position in order {
            let mut reduction =
                session.normalize(roots[position], Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            loop {
                let kinds = check_form(&mut session, &mut store, &held, &expected, contracted);
                stops += 1;
                in_progress += usize::from(kinds.contains(&BindingKind::InProgress));
                if reduction.is_finished() {
                    break;
                }
                reduction = session.resume(Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap();
            }
            if release {
                session.release(roots[position]).unwrap();
                held.retain(|&root| root != roots[position]);
                check_form(&mut session, &mut store, &held, &expected, contracted);
            }
        }
        assert!(in_progress > 0 && stops > in_progress, "{options:?}: {in_progress} of {stops}");
        if options.compaction == CompactionPolicy::STRESS {
            assert_eq!(session.compaction_metrics().compactions, order.len() as u64);
        }
    }
}

#[test]
fn a_session_taken_as_one_term_at_every_stop_reduces_to_the_normal_forms_of_its_roots() {
    for (chain, normalised) in [
        prepared_once(),
        prepared_every_time(),
        arithmetic(),
        partial_sums(),
        prepared_and_read_back(),
        passed_on(),
        squared_sum(),
    ] {
        for order in permutations(&normalised) {
            check_forms(&chain, &order, false);
        }
    }
}

#[test]
fn a_session_taken_as_one_term_after_releases_holds_only_what_is_not_released() {
    for (chain, order) in [prepared_once(), arithmetic(), passed_on()] {
        check_forms(&chain, &order, true);
    }
}
