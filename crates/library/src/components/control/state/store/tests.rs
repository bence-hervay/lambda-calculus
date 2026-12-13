use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::TermId;
use proptest::prelude::*;

use super::{
    Branching, NoSuchVariable, Store, StoreLayout, StoreValue, TooManyBinders, TupleTree, Variable,
    WrongNumberOfValues,
};
use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::{Checkable, Disagreement, DisagreementKind, Specified};
use crate::testing::{FUEL, agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Tuple};

/// Checks a store against what it is meant to hold.
fn store_agrees<L: StoreLayout>(
    library: &mut Library,
    store: &Specified<Store<Binary, L>>,
) -> Result<usize, Disagreement> {
    <Store<Binary, L>>::check(store, library, FUEL)
}

/// The numerals `values` as specified terms.
fn numerals(library: &mut Library, values: &[u64]) -> Vec<Specified<Binary>> {
    let store = library.store_mut();
    values.iter().map(|&value| Specified::value(Natural::from(value), store)).collect()
}

/// The beta-steps of the normal form of `term`.
fn beta_steps(library: &mut Library, term: TermId) -> u64 {
    library.normalize(term, FUEL).unwrap().metrics.beta_steps
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn a_store_reads_back_what_it_holds_and_a_replacement_changes_one_variable(
        values in proptest::collection::vec(0_u64..1_000, 1..70),
        places in 2_usize..7,
        chosen in any::<prop::sample::Index>(),
        replacement in 0_u64..1_000,
    ) {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let layout = TupleTree::with_branching(values.len(), Branching::new(places).unwrap()).unwrap();
        let variable = Variable::new(chosen.index(values.len()));
        let fields = numerals(&mut library, &values);
        let store = library.store_mut();
        let made = layout.construct(&fields, store).unwrap();
        let read = layout.get::<Binary>(variable, store).unwrap().apply(&made, store);
        let set = layout.set::<Binary>(variable, store).unwrap();
        let replaced = set.apply_to(replacement, store).apply(&made, store);
        let read_again = layout.get::<Binary>(variable, store).unwrap().apply(&replaced, store);
        prop_assert_eq!(read.reference(), Ok(&Natural::from(values[variable.position()])));
        prop_assert_eq!(read_again.reference(), Ok(&Natural::from(replacement)));
        prop_assert!(store_agrees(&mut library, &made).is_ok());
        prop_assert!(store_agrees(&mut library, &replaced).is_ok());
        agrees(&mut library, &read)?;
        agrees(&mut library, &read_again)?;
    }
}

#[test]
fn reading_costs_a_beta_step_a_level_and_one_a_place_and_replacing_about_twice_that() {
    // In a full tree of branching b and d levels: 1 + d (b + 1) to read
    // the last variable, and 2 + d (2b + 1) − b more to replace it first,
    // since the bottom tuple is written out without the constructor.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for places in 2_usize..=5 {
        for levels in 0_u32..=4 {
            let variables = places.pow(levels);
            let layout =
                TupleTree::with_branching(variables, Branching::new(places).unwrap()).unwrap();
            assert_eq!(layout.depth(), levels as usize);
            let last = Variable::new(variables - 1);
            let store = library.store_mut();
            let truth = Boolean::encode(&true, store).term();
            let falsity = Boolean::encode(&false, store).term();
            let tree = layout.construct_terms(&vec![truth; variables], store).unwrap();
            let getter = layout.getter(last, store).unwrap();
            let setter = layout.setter(last, store).unwrap();
            let read = store.app(getter, tree);
            let replaced = store.app_many(setter, [falsity, tree]);
            let read_replaced = store.app(getter, replaced);
            let (places, levels) = (places as u64, u64::from(levels));
            // The bottom tuple, if there is one, is written out in place.
            let written_out = if levels > 0 { places } else { 0 };
            assert_eq!(beta_steps(&mut library, read), 1 + levels * (places + 1));
            assert_eq!(
                beta_steps(&mut library, read_replaced),
                1 + levels * (places + 1) + 2 + levels * (2 * places + 1) - written_out,
                "{places} places, {levels} levels"
            );
        }
    }
}

#[test]
fn a_missing_variable_is_an_error_that_says_how_many_there_are() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    for variables in [0, 1, 5, 64] {
        let layout = TupleTree::new(variables);
        let missing = Variable::new(variables);
        let error = NoSuchVariable { variable: missing, variables };
        assert_eq!(layout.getter(missing, store), Err(error));
        assert_eq!(layout.setter(missing, store), Err(error));
        assert!(layout.get::<Binary>(missing, store).is_err());
        assert!(layout.set::<Binary>(missing, store).is_err());
    }
    let error = TupleTree::new(3).getter(Variable::new(7), store).unwrap_err();
    assert_eq!(
        error.to_string(),
        "a store of 3 variable(s) has no variable 7 (positions count from zero)"
    );
    // The native meaning refuses as well.
    let meaning = StoreValue::new(TupleTree::new(2), vec![1, 2]).unwrap();
    assert_eq!(
        meaning.get(Variable::new(2)),
        Err(NoSuchVariable { variable: Variable::new(2), variables: 2 })
    );
    assert!(meaning.set(Variable::new(5), 0).is_err());
}

#[test]
fn a_store_is_made_from_one_value_for_every_variable() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let values = numerals(&mut library, &[1, 2, 3]);
    let store = library.store_mut();
    let Err(error) = TupleTree::new(4).construct(&values, store) else {
        panic!("four variables from three values")
    };
    assert_eq!(error, WrongNumberOfValues { values: 3, variables: 4 });
    assert_eq!(error.to_string(), "a store of 4 variable(s) cannot be made from 3 value(s)");
    assert!(TupleTree::new(2).construct_terms(&[], store).is_err());
    assert_eq!(
        StoreValue::new(TupleTree::new(1), vec![1, 2]),
        Err(WrongNumberOfValues { values: 2, variables: 1 })
    );
}

#[test]
fn a_tuple_has_at_least_two_places() {
    for places in [0, 1] {
        let error = Branching::new(places).unwrap_err();
        assert_eq!(error.places, places);
        assert_eq!(
            error.to_string(),
            format!("a tuple of a store has at least 2 places, not {places}")
        );
    }
    assert_eq!(Branching::new(2), Ok(Branching::MIN));
    assert_eq!(TupleTree::flat(0).unwrap().branching(), Branching::MIN);
    assert_eq!(TupleTree::flat(9).unwrap().branching().places(), 9);
}

#[test]
fn a_store_whose_setter_needs_more_binders_than_an_index_counts_is_refused() {
    // A flat store of n variables puts n + 3 binders around a variable in
    // its setter; an index counts up to 2³¹ − 2, so 2³¹ − 1 binders is the
    // most.
    let maximum = (1_usize << 31) - 1;
    assert!(TupleTree::flat(maximum - 3).is_ok());
    let error = TupleTree::flat(maximum - 2).unwrap_err();
    let places = Branching::new(maximum - 2).unwrap();
    assert_eq!(
        error,
        TooManyBinders { variables: maximum - 2, branching: places, binders: maximum + 1, maximum }
    );
    assert_eq!(
        error.to_string(),
        "a store of 2147483645 variable(s) in tuples of up to 2147483645 places puts 2147483648 \
         binders around a variable, and a term can count no more than 2147483647"
    );
    // A tree counts the places of every tuple on the way down: one more
    // variable than a tuple holds makes a root of two places over a full
    // tuple, and two full levels of 2³⁰ places are too many.
    let wide = Branching::new(1 << 30).unwrap();
    assert!(TupleTree::with_branching((1 << 30) + 1, wide).is_ok());
    let error = TupleTree::with_branching(1 << 60, wide).unwrap_err();
    assert_eq!(error.binders, 3 + (1 << 30) + (1 << 30));
    // A narrow tree never comes near, whatever the number of variables.
    assert!(TupleTree::with_branching(usize::MAX, Branching::MIN).is_ok());
    assert!(TupleTree::with_branching(usize::MAX, Branching::DEFAULT).is_ok());
    assert_eq!(
        TupleTree::with_branching(usize::MAX, Branching::DEFAULT),
        Ok(TupleTree::new(usize::MAX))
    );
}

#[test]
fn a_small_store_is_a_tuple_and_a_store_of_one_variable_is_its_value() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let values: [u64; 4] = [3, 1, 4, 1];
    let as_tuple = <Tuple<Church, 4>>::encode(&values, store).term();
    let fields: Vec<TermId> =
        values.iter().map(|value| Church::encode(value, store).term()).collect();
    assert_eq!(TupleTree::new(4).construct_terms(&fields, store), Ok(as_tuple));
    assert_eq!(TupleTree::flat(4).unwrap().construct_terms(&fields, store), Ok(as_tuple));
    assert_eq!(TupleTree::new(1).construct_terms(&fields[..1], store), Ok(fields[0]));
    let empty = <Tuple<Church, 0>>::encode(&[], store).term();
    assert_eq!(TupleTree::new(0).construct_terms(&[], store), Ok(empty));
    // Depths: one tuple up to four variables, two up to sixteen.
    let depths: Vec<usize> =
        [0, 1, 2, 4, 5, 16, 17, 64, 65].iter().map(|&n| TupleTree::new(n).depth()).collect();
    assert_eq!(depths, [0, 0, 1, 1, 2, 2, 3, 3, 4]);
}

#[test]
fn a_store_that_holds_other_values_than_it_claims_disagrees() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let layout = TupleTree::new(5);
    let values = numerals(&mut library, &[1, 2, 3, 4, 5]);
    let store = library.store_mut();
    let made = layout.construct(&values, store).unwrap();
    let claimed = StoreValue::new(layout, [1, 2, 3, 5, 4].map(Natural::from).to_vec()).unwrap();
    let wrong = Specified::new(made.term(), claimed);
    let disagreement = store_agrees(&mut library, &wrong).unwrap_err();
    assert!(
        matches!(&disagreement.kind, DisagreementKind::Different { reference, .. }
            if reference.contains('5')),
        "{disagreement}"
    );
}

#[test]
#[should_panic(expected = "a value of a store is a closed term")]
fn a_store_holds_closed_terms_only() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let free = store.var(lambda_term::Index::ZERO);
    let _ = TupleTree::new(2).construct_terms(&[free, free], store);
}

/// The most heap objects that survived a collection while `term` was
/// reduced, on a machine that collects from 256 objects on.
fn peak_memory(library: &mut Library, term: TermId) -> usize {
    let often = MachineOptions {
        collection: CollectionPolicy {
            minimum_objects: 256,
            growth_factor: 2,
            young_objects: usize::MAX,
        },
        ..MachineOptions::DEFAULT
    };
    library.normalize_with(term, FUEL, often).unwrap().metrics.peak_survivors
}

/// `v := v + 1` with `setter`, `rounds` times, in a store of `layout`
/// that starts at zeros, with the store and every bit of `v` forced every
/// round, and `v` read at the end.
fn incrementing(
    library: &mut Library,
    layout: &TupleTree,
    variable: Variable,
    setter: TermId,
    rounds: u64,
) -> TermId {
    let repeat = library.lookup("loop_repeat_strict").unwrap();
    let successor = library.lookup("binary_successor").unwrap();
    let force_binary = library.lookup("force_binary").unwrap();
    let store = library.store_mut();
    let getter = layout.getter(variable, store).unwrap();
    let zero = Binary::encode(&Natural::zero(), store).term();
    let start = layout.construct_terms(&vec![zero; layout.variables()], store).unwrap();
    // λt. setter (binary_successor (getter t)) t
    let t = store.var(lambda_term::Index::ZERO);
    let read = store.app(getter, t);
    let incremented = store.app(successor, read);
    let step = store.app_many(setter, [incremented, t]);
    let step = store.abs(step);
    // λt next. force_binary (getter t) next
    let next = store.var(lambda_term::Index::ZERO);
    let t = store.var(lambda_term::Index::new(1));
    let read = store.app(getter, t);
    let forced = store.app_many(force_binary, [read, next]);
    let force = store.abs_many(2, forced);
    let count = Church::encode(&rounds, store).term();
    let term = store.app_many(repeat, [force, count, step, start]);
    store.app(getter, term)
}

#[test]
fn the_setter_writes_only_the_bottom_tuple_in_place_which_costs_least() {
    // The last of 64 variables, three levels down, replaced over and over:
    // with every tuple built by the closed constructor, with every tuple
    // written out in place, and as the layout does it, the bottom one in
    // place and the others by the constructor.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let layout = TupleTree::new(64);
    let last = Variable::new(63);
    let tuple = "(λx0 x1 x2 x3 s. s x0 x1 x2 x3)";
    let closed = format!(
        "λv t. t (λa0 a1 a2 a3. {tuple} a0 a1 a2 (a3 (λb0 b1 b2 b3. {tuple} b0 b1 b2 (b3 \
         (λc0 c1 c2 c3. {tuple} c0 c1 c2 v)))))"
    );
    let in_place = "λv t. t (λa0 a1 a2 a3 s. s a0 a1 a2 (a3 (λb0 b1 b2 b3 s. s b0 b1 b2 (b3 \
                    (λc0 c1 c2 c3 s. s c0 c1 c2 v)))))";
    let closed = library.parse(&closed).unwrap();
    let in_place = library.parse(in_place).unwrap();
    let layouts = layout.setter(last, library.store_mut()).unwrap();
    let mut per_round = Vec::new();
    for setter in [closed, in_place, layouts] {
        let mut counts = Vec::new();
        for rounds in [100, 200] {
            let term = incrementing(&mut library, &layout, last, setter, rounds);
            counts.push(beta_steps(&mut library, term));
        }
        per_round.push((counts[1] - counts[0]) / 100);
    }
    let [closed, in_place, layouts] = per_round[..] else { unreachable!() };
    // Written in place above the bottom, a level is evaluated again at
    // every read; at the bottom, writing it out saves the constructor.
    assert!(in_place > closed, "in place {in_place}, closed {closed}");
    assert_eq!(closed - layouts, 4, "the four places of the bottom tuple");
}

#[test]
fn a_replacement_keeps_none_of_the_old_store() {
    // `v0 := v0 + 1`, rounds times, in a store of six, with the store and
    // every bit of v0 forced every round: memory stays flat.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for layout in [TupleTree::new(6), TupleTree::flat(6).unwrap()] {
        let first = Variable::new(0);
        let setter = layout.setter(first, library.store_mut()).unwrap();
        let mut peak = Vec::new();
        for rounds in [500_u64, 4_000] {
            let term = incrementing(&mut library, &layout, first, setter, rounds);
            peak.push(peak_memory(&mut library, term));
        }
        assert!(peak[1] <= peak[0] + 100 && peak[1] < 600, "{layout:?}: {peak:?}");
    }
}

#[test]
fn checking_a_store_counts_one_evaluation() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let values = numerals(&mut library, &[7, 8]);
    let made = TupleTree::new(2).construct(&values, library.store_mut()).unwrap();
    assert_eq!(store_agrees(&mut library, &made).unwrap(), 1);
}
