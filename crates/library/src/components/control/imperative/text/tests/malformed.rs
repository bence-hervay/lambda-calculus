use super::*;

#[test]
fn a_text_is_refused_from_one_byte_past_the_longest() {
    let source = "skip";
    assert!(tokens_within(source, source.len()).is_ok());
    let error = tokens_within(source, source.len() - 1).unwrap_err();
    assert_eq!(error, ParseError::new(ParseErrorKind::SourceTooLarge, Span::empty(0)));
    assert_eq!(error.render(source), "1:1: the text is longer than 4 GiB\nskip\n^");
    assert_eq!(error.to_string(), "the text is longer than 4 GiB at bytes 0..0");
}

#[test]
fn a_character_of_no_token_is_refused_where_it_is() {
    assert_eq!(failure("variables a\na := 1 @ 2"), (ParseErrorKind::UnexpectedCharacter('@'), "@"));
    assert_eq!(failure("variables a\na : 1"), (ParseErrorKind::UnexpectedCharacter(':'), ":"));
    assert_eq!(
        failure("variables a\nif a ! 1 {}"),
        (ParseErrorKind::UnexpectedCharacter('!'), "!")
    );
    assert_eq!(failure("variables a\na := 1 → 2"), (ParseErrorKind::UnexpectedCharacter('→'), "→"));
    let error = error("variables a\na := 1 → 2");
    assert_eq!(
        error.render("variables a\na := 1 → 2"),
        "2:8: unexpected character '→'\na := 1 → 2\n       ^"
    );
}

#[test]
fn digits_run_into_letters_are_no_number() {
    assert_eq!(failure("variables a\na := 12ab + 1"), (ParseErrorKind::MalformedNumber, "12ab"));
    assert_eq!(failure("variables a\na := 1_000"), (ParseErrorKind::MalformedNumber, "1_000"));
}

#[test]
fn the_variables_are_names_each_named_once() {
    assert_eq!(failure("variables"), (expected(Expected::Name), ""));
    assert_eq!(failure("variables 1"), (expected(Expected::Name), "1"));
    assert_eq!(failure("variables a,"), (expected(Expected::Name), ""));
    assert_eq!(failure("variables a, while"), (expected(Expected::Name), "while"));
    assert_eq!(
        failure("variables a, b, a"),
        (ParseErrorKind::DuplicateVariable("a".to_owned()), "a")
    );
    // The header comes first or not at all.
    assert_eq!(failure("skip\nvariables a"), (expected(Expected::Command), "variables"));
}

#[test]
fn a_command_is_expected_where_none_begins() {
    for (source, found) in [
        (";", ";"),
        ("skip;;", ";"),
        ("}", "}"),
        (")", ")"),
        ("else {}", "else"),
        ("and", "and"),
        ("1 := 2", "1"),
        ("block { ; }", ";"),
    ] {
        assert_eq!(failure(source), (expected(Expected::Command), found), "{source:?}");
    }
}

#[test]
fn an_assignment_needs_its_sign_and_a_known_variable() {
    assert_eq!(failure("variables a\na = 1"), (expected(Expected::Assign), "="));
    assert_eq!(failure("variables a\na"), (expected(Expected::Assign), ""));
    assert_eq!(
        failure("variables a\nb := 1"),
        (ParseErrorKind::UnknownVariable("b".to_owned()), "b")
    );
    assert_eq!(
        failure("variables a\na := a + c"),
        (ParseErrorKind::UnknownVariable("c".to_owned()), "c")
    );
    assert_eq!(failure("a := 1"), (ParseErrorKind::UnknownVariable("a".to_owned()), "a"));
}

#[test]
fn an_array_is_only_indexed_and_a_number_never() {
    let kind = |name: &str, holds, used_as| ParseErrorKind::WrongKind {
        name: name.to_owned(),
        holds,
        used_as,
    };
    let numbers_and_an_array = "variables n\narrays a\n";
    let refused = |commands: &str| failure_of(&format!("{numbers_and_an_array}{commands}"));
    assert_eq!(refused("a := 1"), (kind("a", Kind::Array, Kind::Number), "a".to_owned()));
    assert_eq!(refused("n := a + 1"), (kind("a", Kind::Array, Kind::Number), "a".to_owned()));
    assert_eq!(refused("n[0] := 1"), (kind("n", Kind::Number, Kind::Array), "n".to_owned()));
    assert_eq!(refused("n := 1 + n[0]"), (kind("n", Kind::Number, Kind::Array), "n".to_owned()));
    let error = error(&format!("{numbers_and_an_array}a := 1"));
    assert_eq!(
        error.render(&format!("{numbers_and_an_array}a := 1")),
        "3:1: `a` holds an array, and is used here as a number\na := 1\n^"
    );
    // A name is declared once, as a number or as an array.
    assert_eq!(
        failure("variables a\narrays a"),
        (ParseErrorKind::DuplicateVariable("a".to_owned()), "a")
    );
}

#[test]
fn an_index_is_an_expression_and_a_bracket_is_closed() {
    let source = "variables n\narrays a\nn := a[n";
    assert_eq!(failure(source), (ParseErrorKind::UnclosedBracket, "["));
    assert_eq!(
        failure("variables n\narrays a\nn := a[n)"),
        (expected(Expected::CloseBracket), ")")
    );
    assert_eq!(failure("variables n\narrays a\nn := a[]"), (expected(Expected::Expression), "]"));
    assert_eq!(failure("variables n\narrays a\na[0] 1"), (expected(Expected::Assign), "1"));
    assert_eq!(failure("arrays"), (expected(Expected::Name), ""));
    assert_eq!(failure("variables arrays"), (expected(Expected::Name), "arrays"));
}

#[test]
fn a_body_is_braces_and_a_brace_is_closed() {
    assert_eq!(failure("variables a\nwhile a < 1 a := 1"), (expected(Expected::Body), "a"));
    assert_eq!(failure("variables a\nif a < 1"), (expected(Expected::Body), ""));
    assert_eq!(failure("block skip"), (expected(Expected::Body), "skip"));
    assert_eq!(failure("variables a\nif a = 1 {} else skip"), (expected(Expected::Body), "skip"));
    let source = "variables a\nwhile a < 1 {\n    a := 1\n";
    assert_eq!(failure(source), (ParseErrorKind::UnclosedBrace, "{"));
    assert_eq!(
        error(source).render(source),
        "2:13: this `{` is never closed\nwhile a < 1 {\n            ^"
    );
    assert_eq!(failure("block { block { }"), (ParseErrorKind::UnclosedBrace, "{"));
    assert_eq!(error("block { block { }").span, Span::new(6, 7));
}

#[test]
fn a_test_and_its_relation_are_expected_where_missing() {
    assert_eq!(failure("while { }"), (expected(Expected::Test), "{"));
    assert_eq!(failure("variables a\nif a = 1 and { }"), (expected(Expected::Test), "{"));
    assert_eq!(failure("variables a\nif not or { }"), (expected(Expected::Test), "or"));
    assert_eq!(failure("variables a\nif a { }"), (expected(Expected::Relation), "{"));
    assert_eq!(failure("variables a\nif (a + 1) { }"), (expected(Expected::Relation), "{"));
    assert_eq!(failure("variables a\nif a < 1 < 2 { }"), (expected(Expected::Body), "<"));
    assert_eq!(failure("variables a\nif a = { }"), (expected(Expected::Expression), "{"));
    // A test is no expression.
    assert_eq!(failure("variables a\na := (a < 1)"), (expected(Expected::CloseParenthesis), "<"));
}

#[test]
fn an_expression_is_expected_where_missing() {
    assert_eq!(failure("variables a\na :="), (expected(Expected::Expression), ""));
    assert_eq!(failure("variables a\na := * 2"), (expected(Expected::Expression), "*"));
    assert_eq!(failure("variables a\na := 1 +"), (expected(Expected::Expression), ""));
    assert_eq!(failure("variables a\na := ()"), (expected(Expected::Expression), ")"));
    assert_eq!(failure("variables a\na := -a"), (expected(Expected::Number), "a"));
    assert_eq!(failure("variables a\na := halve a"), (expected(Expected::OpenParenthesis), "a"));
    assert_eq!(failure("variables a\nif odd a {}"), (expected(Expected::OpenParenthesis), "a"));
    assert_eq!(failure("variables a\na := (1 + 2 3"), (expected(Expected::CloseParenthesis), "3"));
    assert_eq!(failure("variables a\na := double(1"), (ParseErrorKind::UnclosedParenthesis, "("));
    assert_eq!(failure("variables a\na := ((1)"), (ParseErrorKind::UnclosedParenthesis, "("));
    assert_eq!(error("variables a\na := ((1)").span, Span::new(17, 18));
}

#[test]
fn a_leave_must_be_inside_the_block_it_names() {
    let outside =
        |block: u64, blocks| ParseErrorKind::LeavesOutside { block: Natural::from(block), blocks };
    assert_eq!(failure("leave"), (outside(0, 0), "leave"));
    assert_eq!(failure("block { leave 1 }"), (outside(1, 1), "leave 1"));
    assert_eq!(failure("block { } leave"), (outside(0, 0), "leave"));
    let huge = "block { leave 99999999999999999999 }";
    let (kind, text) = failure(huge);
    assert_eq!(
        kind,
        ParseErrorKind::LeavesOutside { block: "99999999999999999999".parse().unwrap(), blocks: 1 }
    );
    assert_eq!(text, "leave 99999999999999999999");
    // The same programs are refused when built.
    let leave = Command::<Binary>::leave(BlockIndex::new(1));
    assert_eq!(
        Program::new(TupleTree::new(0), Command::block(leave)),
        Err(ProgramError::LeavesOutside { block: BlockIndex::new(1), blocks: 1 })
    );
}

#[test]
fn every_kind_of_error_has_a_message() {
    let kinds = [
        ParseErrorKind::SourceTooLarge,
        ParseErrorKind::UnexpectedCharacter('@'),
        ParseErrorKind::MalformedNumber,
        ParseErrorKind::NumberTooLong { digits: 1001, maximum: 1000 },
        ParseErrorKind::Expected(Expected::Command),
        ParseErrorKind::UnclosedBrace,
        ParseErrorKind::UnclosedParenthesis,
        ParseErrorKind::UnclosedBracket,
        ParseErrorKind::UnknownVariable("b".to_owned()),
        ParseErrorKind::WrongKind {
            name: "a".to_owned(),
            holds: Kind::Array,
            used_as: Kind::Number,
        },
        ParseErrorKind::DuplicateVariable("a".to_owned()),
        ParseErrorKind::NegativeNatural,
        ParseErrorKind::LeavesOutside { block: Natural::from(2_u64), blocks: 1 },
        ParseErrorKind::TooDeep { maximum: MAXIMUM_NESTING },
    ];
    for kind in kinds {
        assert!(!kind.to_string().is_empty());
    }
    let all = [
        Expected::Command,
        Expected::Body,
        Expected::Test,
        Expected::Relation,
        Expected::Expression,
        Expected::OpenParenthesis,
        Expected::CloseParenthesis,
        Expected::CloseBracket,
        Expected::Assign,
        Expected::Name,
        Expected::Number,
    ];
    for what in all {
        assert!(ParseErrorKind::Expected(what).to_string().starts_with("expected "));
    }
    let source = "variables n\nn := m + 1\n";
    assert_eq!(error(source).to_string(), "no variable is called `m` at bytes 17..18");
}
