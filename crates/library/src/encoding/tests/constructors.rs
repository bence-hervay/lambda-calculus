use super::*;

const LIST: Constructors<'static> = Constructors::new(&[0, 2]);

#[test]
fn constructors_know_their_number_and_their_fields() {
    assert_eq!(LIST.count(), 2);
    assert_eq!((LIST.field_count(0), LIST.field_count(1)), (0, 2));
    assert_eq!((CONSTRUCTORS.count(), CONSTRUCTORS.field_count(ONE_BIT)), (3, 1));
}

#[test]
fn a_value_is_built_and_taken_apart_by_the_same_constructors() {
    let mut store = TermStore::new();
    let empty = LIST.construct(0, &[], &mut store);
    let cell = LIST.construct(1, &[empty, empty], &mut store);
    assert_eq!(named::print(&store, cell), "λa b. b (λc d. c) (λc d. c)");
    // The buffer is reused: what it held before is gone.
    let mut fields = vec![cell; 5];
    assert_eq!(LIST.inspect(&store, cell, &mut fields), Ok(1));
    assert_eq!(fields, [empty, empty]);
    assert_eq!(LIST.inspect(&store, empty, &mut fields), Ok(0));
    assert!(fields.is_empty());
}

#[test]
fn inspection_says_what_it_found_instead_of_a_value() {
    let mut store = TermStore::new();
    let mut fields = Vec::new();
    let mut inspect = |source: &str| {
        let term = parse(&mut store, source);
        let result = LIST.inspect(&store, term, &mut fields);
        assert!(result.is_ok() || fields.is_empty(), "{source}: no fields with an error");
        result
    };
    assert_eq!(inspect("(λx. x) (λn c. n)"), Err(Found::Redex));
    assert_eq!(inspect("λn c. free"), Err(Found::FreeVariables { free_depth: Depth::new(1) }));
    assert_eq!(inspect("λn. n"), Err(Found::Binders { expected: 2, found: 1 }));
    assert_eq!(inspect("λn c d. n"), Err(Found::Binders { expected: 2, found: 3 }));
    assert_eq!(inspect("λn c. c n"), Err(Found::Fields { alternative: 1, expected: 2, found: 1 }));
    assert_eq!(
        inspect("λn c. n c c"),
        Err(Found::Fields { alternative: 0, expected: 0, found: 2 })
    );
    // The fields of a value are not checked: decoding them finds out.
    assert_eq!(inspect("λn c. c n (λx. c)"), Ok(1));
}

#[test]
#[should_panic(expected = "a data type has at least one constructor")]
fn a_data_type_without_constructors_is_a_programming_error() {
    let _ = Constructors::new(&[]);
}

#[test]
#[should_panic(expected = "there is no constructor 2")]
fn a_constructor_that_does_not_exist_is_a_programming_error() {
    let _ = LIST.construct(2, &[], &mut TermStore::new());
}

#[test]
#[should_panic(expected = "constructor 1 takes 2 field(s), not 1")]
fn the_wrong_number_of_fields_is_a_programming_error() {
    let mut store = TermStore::new();
    let empty = LIST.construct(0, &[], &mut store);
    let _ = LIST.construct(1, &[empty], &mut store);
}

#[test]
#[should_panic(expected = "the fields of a value must be closed")]
fn a_field_that_is_not_closed_is_a_programming_error() {
    let mut store = TermStore::new();
    let open = parse(&mut store, "free");
    let _ = LIST.construct(1, &[open, open], &mut store);
}

#[test]
fn the_helpers_of_a_decoder_are_there_for_encodings_that_are_not_sums() {
    let mut store = TermStore::new();
    let numeral = parse(&mut store, "λf x. f (f x)");
    assert_eq!(scott::check_is_value(&store, numeral), Ok(()));
    let (binders, body) = scott::strip_binders(&store, numeral);
    assert_eq!(binders, 2);
    // The free variables are named from the outermost binder inwards.
    assert_eq!(named::print(&store, body), "a (a b)", "f (f x), with generated names");
    let redex = parse(&mut store, "(λx. x) (λx. x)");
    assert_eq!(scott::check_is_value(&store, redex), Err(Found::Redex));
}
