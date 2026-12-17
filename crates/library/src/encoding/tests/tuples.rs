use super::*;

#[test]
fn a_tuple_hands_all_its_fields_to_one_handler() {
    assert_encodes_as::<Tuple<Church, 0>>([], "λs. s");
    assert_encodes_as::<Tuple<Church, 1>>([2], "λs. s (λf x. f (f x))");
    assert_encodes_as::<Tuple<Boolean, 3>>(
        [true, false, true],
        "λs. s (λa b. a) (λa b. b) (λa b. a)",
    );
    // A tuple of two is the pair of the same fields.
    let mut store = TermStore::new();
    let tuple = <Tuple<Church, 2>>::encode(&[1, 2], &mut store);
    let pair = <Pair<Church, Church>>::encode(&(1, 2), &mut store);
    assert_eq!(tuple.term(), pair.term());
}

#[test]
fn a_tuple_has_exactly_its_number_of_fields() {
    let source = "λs. s (λa b. a) (λa b. b)";
    let fields = Found::Fields { alternative: 0, expected: 3, found: 2 };
    let tuple = <Tuple<Boolean, 3>>::signature();
    assert_rejects::<Tuple<Boolean, 3>>(source, tuple, fields, &[], source);
    let fields = Found::Fields { alternative: 0, expected: 1, found: 2 };
    let tuple = <Tuple<Boolean, 1>>::signature();
    assert_rejects::<Tuple<Boolean, 1>>(source, tuple, fields, &[], source);
    let binders = Found::Binders { expected: 1, found: 2 };
    let tuple = <Tuple<Boolean, 0>>::signature();
    assert_rejects::<Tuple<Boolean, 0>>("λa b. a", tuple, binders, &[], "λa b. a");
}

#[test]
fn an_error_inside_a_tuple_names_the_field() {
    let (store, error) = decode_error::<Tuple<Church, 3>>("λs. s (λf x. x) (λf x. f x) (λf. f)");
    assert_eq!(error.expected, Church::signature());
    assert_eq!(error.path, [DecodeStep::Field { constructor: "tuple", position: 2 }]);
    assert_eq!(
        error.render(&store),
        "expected a value of type `Church`, found a term with 1 leading abstraction(s) where \
         the encoding has 2, in field 2 of the tuple\n  decoding λa. a"
    );
    // A field cannot mention the binder of its tuple.
    let (_, error) = decode_error::<Tuple<Church, 1>>("λs. s s");
    assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(1) });
}
