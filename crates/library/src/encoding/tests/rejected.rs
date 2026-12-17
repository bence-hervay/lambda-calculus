use super::*;

#[test]
fn a_term_that_is_not_normal_is_not_decoded() {
    let source = "(λx. x) (λa b. a)";
    assert_rejects::<Boolean>(source, Boolean::signature(), Found::Redex, &[], source);
    assert_rejects::<Church>(source, Church::signature(), Found::Redex, &[], source);
    assert_rejects::<Binary>(source, Binary::signature(), Found::Redex, &[], source);
    let list = <List<Church>>::signature();
    assert_rejects::<List<Church>>(source, list, Found::Redex, &[], source);
    let tuple = <Tuple<Church, 2>>::signature();
    assert_rejects::<Tuple<Church, 2>>(source, tuple, Found::Redex, &[], source);
}

#[test]
fn a_term_with_free_variables_is_not_a_value() {
    let open = Found::FreeVariables { free_depth: Depth::new(1) };
    assert_rejects::<Boolean>("free", Boolean::signature(), open, &[], "free");
    assert_rejects::<Church>("λf x. free", Church::signature(), open, &[], "λf x. free");
    assert_rejects::<Comparison>("λl e. free", Comparison::signature(), open, &[], "λl e. free");
}

#[test]
fn booleans_and_comparisons_have_a_fixed_number_of_alternatives() {
    let one = Found::Binders { expected: 2, found: 1 };
    assert_rejects::<Boolean>("λa. a", Boolean::signature(), one, &[], "λa. a");
    let three = Found::Binders { expected: 2, found: 3 };
    assert_rejects::<Boolean>("λa b c. a", Boolean::signature(), three, &[], "λa b c. a");
    let two = Found::Binders { expected: 3, found: 2 };
    assert_rejects::<Comparison>("λa b. a", Comparison::signature(), two, &[], "λa b. a");
    let applied = Found::Fields { alternative: 0, expected: 0, found: 1 };
    assert_rejects::<Boolean>("λa b. a b", Boolean::signature(), applied, &[], "λa b. a b");
}

#[test]
fn the_eta_short_numeral_one_is_not_a_church_numeral() {
    let found = Found::Binders { expected: 2, found: 1 };
    assert_rejects::<Church>("λf. f", Church::signature(), found, &[], "λf. f");
    // … although it behaves like one: applied to f and x it gives f x.
}

#[test]
fn a_church_numeral_applies_its_first_argument_and_nothing_else() {
    let body = Found::Body;
    let numeral = Church::signature;
    // The path says after how many applications the body went wrong; the
    // term is what was found there, in the scope of f and x.
    let (store, error) = decode_error::<Church>("λf x. f (f (x f))");
    assert_eq!((error.expected, error.found), (numeral(), body));
    assert_eq!(error.path, [DecodeStep::Successors(2)]);
    assert_eq!(named::print(&store, error.term), "b a", "x f, with generated names");

    let (_, error) = decode_error::<Church>("λf x. f");
    assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(0)]));
    let (_, error) = decode_error::<Church>("λf x. x x");
    assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(0)]));
    let (_, error) = decode_error::<Church>("λf x. f x x");
    assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(0)]));
    let (_, error) = decode_error::<Church>("λf x. f (λy. y)");
    assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(1)]));
    let three = Found::Binders { expected: 2, found: 3 };
    assert_rejects::<Church>("λf x y. f x", numeral(), three, &[], "λf x y. f x");
}

#[test]
fn a_binary_numeral_with_a_leading_zero_bit_is_not_canonical() {
    let numeral = Binary::signature;
    let end = "λe z o. e";
    // 0: a single zero bit.
    let source = "λe z o. z (λe z o. e)";
    assert_rejects::<Binary>(source, numeral(), Found::LeadingZeroBit, &[DecodeStep::Bits(1)], end);
    // 010 read from the most significant bit: 2 with a zero in front.
    let source = "λe z o. z (λe z o. o (λe z o. z (λe z o. e)))";
    assert_rejects::<Binary>(source, numeral(), Found::LeadingZeroBit, &[DecodeStep::Bits(3)], end);
}

#[test]
fn a_binary_numeral_must_be_bits_all_the_way() {
    let numeral = Binary::signature;
    let two = Found::Binders { expected: 3, found: 2 };
    assert_rejects::<Binary>("λa b. a", numeral(), two, &[], "λa b. a");
    let source = "λe z o. o (λe z o. z (λa b. a))";
    assert_rejects::<Binary>(source, numeral(), two, &[DecodeStep::Bits(2)], "λa b. a");
    let no_rest = Found::Fields { alternative: 2, expected: 1, found: 0 };
    assert_rejects::<Binary>("λe z o. o", numeral(), no_rest, &[], "λe z o. o");
    let end_with_rest = Found::Fields { alternative: 0, expected: 0, found: 1 };
    assert_rejects::<Binary>("λe z o. e e", numeral(), end_with_rest, &[], "λe z o. e e");
    // The rest of a numeral is a numeral of its own and cannot mention
    // the binders of the bit in front of it.
    let (_, error) = decode_error::<Binary>("λe z o. o e");
    assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(3) });
    assert_eq!(error.path, [DecodeStep::Bits(1)]);
}

#[test]
fn errors_inside_pairs_and_optionals_say_where() {
    let one = Found::Binders { expected: 2, found: 1 };
    assert_rejects::<Pair<Boolean, Church>>(
        "λs. s (λa b. a) (λf. f)",
        Church::signature(),
        one,
        &[DecodeStep::Second],
        "λf. f",
    );
    assert_rejects::<Pair<Boolean, Church>>(
        "λs. s (λa. a) (λf x. x)",
        Boolean::signature(),
        one,
        &[DecodeStep::First],
        "λa. a",
    );
    assert_rejects::<Optional<Boolean>>(
        "λn s. s (λa. a)",
        Boolean::signature(),
        one,
        &[DecodeStep::Content],
        "λa. a",
    );
    let lone = Found::Fields { alternative: 0, expected: 2, found: 1 };
    let pair = <Pair<Boolean, Boolean>>::signature();
    assert_rejects::<Pair<Boolean, Boolean>>("λs. s s", pair, lone, &[], "λs. s s");
    let empty = Found::Fields { alternative: 1, expected: 1, found: 0 };
    let optional = <Optional<Boolean>>::signature();
    assert_rejects::<Optional<Boolean>>("λn s. s", optional, empty, &[], "λn s. s");
    // A component that mentions the pair's own binder is not a value.
    let (_, error) = decode_error::<Pair<Boolean, Boolean>>("λs. s s (λa b. a)");
    assert_eq!(error.expected, Boolean::signature());
    assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(1) });
    assert_eq!(error.path, [DecodeStep::First]);
}

#[test]
fn errors_inside_lists_say_at_which_element_or_after_how_many() {
    let one = Found::Binders { expected: 2, found: 1 };
    let nil = "(λn c. n)";
    let truth = "(λa b. a)";
    assert_rejects::<List<Boolean>>(
        &format!("λn c. c {truth} (λn c. c (λa. a) {nil})"),
        Boolean::signature(),
        one,
        &[DecodeStep::Element(1)],
        "λa. a",
    );
    assert_rejects::<List<Boolean>>(
        &format!("λn c. c {truth} (λn c. c {truth} (λx. x))"),
        <List<Boolean>>::signature(),
        one,
        &[DecodeStep::Tail(2)],
        "λx. x",
    );
    assert_rejects::<List<Pair<Church, Optional<Binary>>>>(
        &format!("λn c. c (λs. s (λf x. x) (λn s. s (λe z o. z (λe z o. e)))) {nil}"),
        Binary::signature(),
        Found::LeadingZeroBit,
        &[DecodeStep::Element(0), DecodeStep::Second, DecodeStep::Content, DecodeStep::Bits(1)],
        "λe z o. e",
    );
    let no_tail = Found::Fields { alternative: 1, expected: 2, found: 1 };
    let source = format!("λn c. c {truth}");
    assert_rejects::<List<Boolean>>(&source, <List<Boolean>>::signature(), no_tail, &[], &source);
}

#[test]
fn errors_read_as_sentences() {
    let (store, error) = decode_error::<List<Pair<Boolean, Church>>>(
        "λn c. c (λs. s (λa b. a) (λf x. x)) (λn c. c (λs. s (λa b. b) (λf. f)) (λn c. n))",
    );
    assert_eq!(
        error.to_string(),
        "expected a value of type `Church`, found a term with 1 leading abstraction(s) where \
         the encoding has 2, in element 1 › the second component"
    );
    assert_eq!(
        error.render(&store),
        format!("{error}\n  decoding λa. a"),
        "the offending subterm is shown"
    );

    let (_, error) = decode_error::<Binary>("λe z o. z (λe z o. e)");
    assert_eq!(
        error.to_string(),
        "expected a value of type `Binary`, found a numeral whose most significant bit is \
         zero (not canonical), in the rest after 1 bit(s)"
    );
    let (_, error) = decode_error::<Boolean>("(λx. x) (λa b. a)");
    assert_eq!(
        error.to_string(),
        "expected a value of type `Boolean`, found a term that is not in normal form"
    );
}

#[test]
fn every_step_and_finding_has_a_description() {
    let steps = [
        (DecodeStep::First, "the first component"),
        (DecodeStep::Second, "the second component"),
        (DecodeStep::Content, "the content of the optional"),
        (DecodeStep::Element(3), "element 3"),
        (DecodeStep::Tail(2), "the tail after 2 element(s)"),
        (DecodeStep::Bits(5), "the rest after 5 bit(s)"),
        (DecodeStep::Successors(7), "the rest after 7 application(s)"),
        (DecodeStep::Units(4), "the rest after 4 successor(s)"),
        (DecodeStep::Magnitude, "the magnitude"),
        (DecodeStep::Field { constructor: "node", position: 1 }, "field 1 of the node"),
    ];
    for (step, description) in steps {
        assert_eq!(step.to_string(), description);
    }
    let found = [
        Found::Redex,
        Found::FreeVariables { free_depth: Depth::new(2) },
        Found::Binders { expected: 2, found: 0 },
        Found::Fields { alternative: 1, expected: 2, found: 3 },
        Found::Body,
        Found::LeadingZeroBit,
        Found::Length { expected: 3, found: 2 },
        Found::Width { expected: 3, found: 2 },
        Found::ZeroMagnitude,
        Found::NoDigits,
        Found::LeadingZeroDigit,
        Found::Float(crate::number::FloatDefect::SignificandZero),
    ];
    let descriptions: std::collections::HashSet<String> =
        found.iter().map(ToString::to_string).collect();
    assert_eq!(descriptions.len(), found.len());
}

#[test]
fn a_large_offending_term_is_described_by_its_size() {
    let mut store = TermStore::new();
    let numeral = Church::encode(&500, &mut store).term();
    let error = Boolean::decode(&store, numeral).unwrap_err();
    assert_eq!(error.found, Found::Fields { alternative: 0, expected: 0, found: 1 });
    assert!(error.render(&store).ends_with("\n  decoding a term of 1003 nodes"));
}
