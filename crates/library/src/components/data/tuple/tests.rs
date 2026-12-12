use lambda_reduce::Fuel;

use super::*;
use crate::library::LoadErrorKind;
use crate::reference::TermForm;
use crate::testing::{FUEL, assert_agrees};
use crate::typed::{Boolean, List};

/// Loads the tuples of `N` fields into a library of their own and compares
/// every generated component with its reference, in both forms.
fn check_generated<const N: usize>() {
    let mut library = Library::new();
    let tuples = Tuples::<N>::load(&mut library).unwrap_or_else(|error| {
        panic!("{}", error.render(&Tuples::<N>::definitions().text));
    });
    let listing = tuples.listing();
    assert_eq!(listing.len(), 2 * N + 2, "a constructor, N getters, N setters and the map");
    let defined: Vec<&str> =
        library.definitions().iter().map(|definition| definition.name.as_str()).collect();
    let listed: Vec<&str> = listing.iter().map(|listed| listed.name.as_str()).collect();
    assert_eq!(listed, defined, "every generated definition is listed, in order");
    for name in &listed {
        assert!(Tuples::<N>::NAMING.admits(name), "{name}");
    }

    let spliced = tuples.check(&mut library, FUEL).unwrap_or_else(|disagreement| {
        panic!("{}", disagreement.render(&library));
    });
    assert_eq!(spliced.len(), listing.len());
    for (checked, listed) in spliced.iter().zip(&listing) {
        assert_eq!(checked.name, listed.name);
        assert!(checked.evaluations > 0, "{} was not evaluated", checked.name);
    }
    let linked = tuples
        .check_with(&mut library, FUEL, CheckOptions { form: TermForm::Linked })
        .unwrap_or_else(|disagreement| panic!("{}", disagreement.render(&library)));
    assert_eq!(linked, spliced);
}

#[test]
fn the_generated_components_agree_with_their_references_at_several_sizes() {
    check_generated::<0>();
    check_generated::<1>();
    check_generated::<2>();
    check_generated::<3>();
    check_generated::<5>();
    check_generated::<8>();
    check_generated::<17>();
}

#[test]
fn the_text_is_written_out_for_the_smallest_sizes() {
    assert_eq!(
        definitions(0),
        "\
-- Tuples of 0 field(s). Generated: do not edit, change the generator.

tuple0 = λs. s

tuple0_map = λf t. t tuple0
"
    );
    assert_eq!(
        definitions(1),
        "\
-- Tuples of 1 field(s). Generated: do not edit, change the generator.

tuple1 = λx0 s. s x0

tuple1_get_0 = λt. t (λx0. x0)

tuple1_set_0 = λv t. t (λx0. tuple1 v)

tuple1_map = λf t. t (λx0. tuple1 (f x0))
"
    );
}

#[test]
fn the_text_has_two_definitions_per_field_and_two_more() {
    for fields in [0, 1, 4, 32, 256] {
        let text = definitions(fields);
        let defined = text.lines().filter(|line| line.contains(" = ")).count();
        assert_eq!(defined, 2 * fields + 2, "{fields} fields");
        assert!(text.contains(&format!("{} = ", constructor_name(fields))));
        assert!(text.contains(&format!("{} = ", map_name(fields))));
        if let Some(last) = fields.checked_sub(1) {
            assert!(text.contains(&format!("{} = ", getter_name(fields, last))));
            assert!(text.contains(&format!("{} = ", setter_name(fields, last))));
            assert!(!text.contains(&format!("{} = ", getter_name(fields, fields))));
        }
    }
    assert_eq!(getter_name(12, 3), "tuple12_get_3");
    assert_eq!(setter_name(12, 11), "tuple12_set_11");
}

#[test]
fn the_group_says_where_its_text_comes_from() {
    assert_eq!((Tuples::<4>::FAMILY, Tuples::<4>::NAME), ("data", "tuple"));
    let source = Tuples::<4>::definitions();
    assert_eq!(source.label, "data/tuple/definitions(4).lam");
    assert_eq!(source.text, definitions(4));
    let mut library = Library::new();
    let tuples = Tuples::<4>::load(&mut library).unwrap();
    let origin = &library.definition("tuple4_set_2").unwrap().origin;
    assert_eq!(origin.to_string(), "data/tuple/definitions(4).lam:12");
    let signatures: Vec<String> =
        tuples.listing().iter().map(|listed| listed.signature.to_string()).collect();
    assert_eq!(signatures[0], "A → A → A → A → Tuple A 4");
    assert_eq!(signatures[1], "Tuple A 4 → A");
    assert_eq!(signatures[5], "A → Tuple A 4 → Tuple A 4");
    assert_eq!(signatures[9], "(A → B) → Tuple A 4 → Tuple B 4");
}

#[test]
fn tuples_of_several_sizes_live_in_one_library_and_each_size_once() {
    let mut library = Library::new();
    let pairs = Tuples::<2>::load(&mut library).unwrap();
    let triples = Tuples::<3>::load(&mut library).unwrap();
    assert_ne!(pairs.constructor(), triples.constructor());
    let before = library.definitions().len();
    let error = Tuples::<2>::load(&mut library).unwrap_err();
    assert_eq!(error.definition.as_deref(), Some("tuple2"));
    assert!(matches!(error.kind, LoadErrorKind::AlreadyDefined { .. }));
    assert_eq!(library.definitions().len(), before);
}

#[test]
fn a_field_is_read_and_replaced_by_its_position() {
    let mut library = Library::new();
    let triples = Tuples::<3>::load(&mut library).unwrap();
    let store = library.store_mut();
    let fields = [vec![true], vec![], vec![false, true]]
        .map(|field| Specified::<List<Boolean>>::value(field, store));
    let triple = triples.construct(&fields, store);
    assert_eq!(triple.reference(), Ok(&[vec![true], vec![], vec![false, true]]));
    assert_agrees(&mut library, &triple);
    for (position, field) in fields.iter().enumerate() {
        let store = library.store_mut();
        let read = triples.get(position).unwrap().apply(&triple, store);
        assert_eq!(read.reference(), field.reference());
        let replaced =
            triples.set(position).unwrap().apply_to(vec![false; 4], store).apply(&triple, store);
        let read_back = triples.get(position).unwrap().apply(&replaced, store);
        assert_eq!(read_back.reference(), Ok(&vec![false; 4]));
        assert_agrees(&mut library, &read);
        assert_agrees(&mut library, &replaced);
        assert_agrees(&mut library, &read_back);
    }
}

#[test]
fn a_function_is_applied_to_every_field() {
    let mut library = Library::new();
    let triples = Tuples::<3>::load(&mut library).unwrap();
    let is_empty = library.define("is_empty", "λl. l (λa b. a) (λh t a b. b)").unwrap();
    let is_empty = Specified::<Function<List<Church>, Boolean>>::new(
        Typed::assume(is_empty),
        unary(|list: Vec<u64>| list.is_empty()),
    );
    let store = library.store_mut();
    let triple = Specified::<Tuple<List<Church>, 3>>::value([vec![], vec![1, 2], vec![]], store);
    let mapped = triples.map().apply(&is_empty, store).apply(&triple, store);
    assert_eq!(mapped.reference(), Ok(&[true, false, true]));
    assert_agrees(&mut library, &mapped);
}

#[test]
fn a_field_that_does_not_exist_is_refused() {
    let mut library = Library::new();
    let triples = Tuples::<3>::load(&mut library).unwrap();
    let error = triples.get::<Church>(3).map(|_| ()).unwrap_err();
    assert_eq!(error, NoSuchField { position: 3, fields: 3 });
    assert_eq!(
        error.to_string(),
        "a tuple of 3 field(s) has no field 3 (positions count from zero)"
    );
    assert_eq!(
        triples.set::<Church>(usize::MAX).map(|_| ()),
        Err(NoSuchField { position: usize::MAX, fields: 3 })
    );
    let empty = Tuples::<0>::load(&mut library).unwrap();
    assert_eq!(empty.get::<Church>(0).map(|_| ()), Err(NoSuchField { position: 0, fields: 0 }));
}

/// The beta-steps the machine takes to reduce a specified term.
fn beta_steps<T: TermType>(library: &mut Library, specified: &Specified<T>) -> u64 {
    library.normalize(specified.term().term(), FUEL).unwrap().metrics.beta_steps
}

/// The beta-steps of reading and of replacing the field at `position` of a
/// tuple of `N` numerals.
fn access_costs<const N: usize>(position: usize) -> (u64, u64) {
    let mut library = Library::new();
    let tuples = Tuples::<N>::load(&mut library).unwrap();
    let store = library.store_mut();
    let tuple = Specified::<Tuple<Church, N>>::value([3; N], store);
    let read = tuples.get(position).unwrap().apply(&tuple, store);
    let replaced = tuples.set(position).unwrap().apply_to(4, store).apply(&tuple, store);
    (beta_steps(&mut library, &read), beta_steps(&mut library, &replaced))
}

/// A law, not a count: it holds for any machine that takes a beta-step per
/// argument handed over, and must not need adjusting when the machine
/// changes what it shares.
#[test]
fn access_costs_the_same_at_every_position_and_grows_by_a_constant_per_field() {
    for position in [1, 7] {
        assert_eq!(access_costs::<8>(position), access_costs::<8>(0), "position {position}");
    }
    let costs = [access_costs::<4>(0), access_costs::<8>(0), access_costs::<12>(0)];
    let read: Vec<u64> = costs.iter().map(|&(read, _)| read).collect();
    let replaced: Vec<u64> = costs.iter().map(|&(_, replaced)| replaced).collect();
    for costs in [&read, &replaced] {
        let first = costs[1] - costs[0];
        let second = costs[2] - costs[1];
        assert_eq!(first, second, "linear in the number of fields: {costs:?}");
        assert!(first >= 4, "at least a beta-step per field: {costs:?}");
        assert!(first <= 3 * 4, "at most three per field: {costs:?}");
    }
    // The tuple hands over every field to be read: unlike a list it does
    // not get cheaper towards the front.
    assert!(read[0] >= 4);
}

#[test]
fn the_largest_tuple_is_generated_and_loaded() {
    const LARGEST: usize = Tuples::<0>::MAXIMUM_FIELDS;
    assert_eq!(LARGEST, 256);
    let mut library = Library::new();
    let tuples = Tuples::<LARGEST>::load(&mut library).unwrap();
    assert_eq!(library.definitions().len(), 2 * LARGEST + 2);
    let store = library.store_mut();
    let mut fields = [0_u64; LARGEST];
    for (position, field) in fields.iter_mut().enumerate() {
        *field = position as u64 % 5;
    }
    let tuple = Specified::<Tuple<Church, LARGEST>>::value(fields, store);
    let last = tuples.get(LARGEST - 1).unwrap().apply(&tuple, store);
    assert_eq!(last.reference(), Ok(&0));
    assert_eq!(library.evaluate(last.term(), Fuel::steps(1_000)), Ok(0));
    let store = library.store_mut();
    let replaced = tuples.set(100).unwrap().apply_to(9, store).apply(&tuple, store);
    fields[100] = 9;
    assert_eq!(library.evaluate(replaced.term(), Fuel::steps(1_000)), Ok(fields));
}
