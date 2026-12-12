use lambda_reduce::Fuel;
use lambda_syntax::Span;
use proptest::prelude::*;

use super::lexer::tokens_within;
use super::*;
use crate::StandardLibrary;
use crate::components::control::imperative::{
    ArrayValue, BlockIndex, Command, ExecuteError, Expression, Kind, MAXIMUM_NESTING, Program,
    ProgramError, SlotValue, StepLimit, Test, execute, interpret, programs,
};
use crate::components::control::state::store::{TupleTree, Variable};
use crate::library::{Library, NormalizeError};
use crate::number::{Integer, Natural};
use crate::typed::number::{Binary, Signed};

/// The error `source` fails with, natural numbers.
fn error(source: &str) -> ParseError {
    parse::<Binary>(source).expect_err("the text is no program")
}

/// What kind of error `source` fails with, and the text of its span.
fn failure(source: &str) -> (ParseErrorKind, &str) {
    let error = error(source);
    (error.kind, error.span.text(source))
}

/// [`failure`] for a source made on the spot.
fn failure_of(source: &str) -> (ParseErrorKind, String) {
    let (kind, text) = failure(source);
    (kind, text.to_owned())
}

fn expected(what: Expected) -> ParseErrorKind {
    ParseErrorKind::Expected(what)
}

/// The body of the program `source`, natural numbers.
fn body(source: &str) -> Command<Binary> {
    parse::<Binary>(source).expect("a program").program().body().clone()
}

fn variable(position: usize) -> Variable {
    Variable::new(position)
}

fn read(position: usize) -> Expression<Binary> {
    Expression::read(variable(position))
}

fn number(value: u64) -> Expression<Binary> {
    Expression::natural(Natural::from(value))
}

mod reading {
    use super::*;

    #[test]
    fn a_program_reads_as_the_program_it_spells() {
        let source = "variables x, y\n\
                      x := 1 + 2 * y - 3   # the products first\n\
                      if x < y and not odd(x) or y = 0 { y := halve(x) } else { y := double(x) }\n\
                      while 0 < x { x := x - 1; y := y % 2 }\n";
        let (x, y) = (0, 1);
        let test = Test::or(
            Test::and(Test::less(read(x), read(y)), Test::Not(Box::new(Test::odd(read(x))))),
            Test::equal(read(y), number(0)),
        );
        let expected = Command::sequence([
            Command::assign(variable(x), number(1) + number(2) * read(y) - number(3)),
            Command::if_else(
                test,
                Command::assign(variable(y), read(x).halve()),
                Command::assign(variable(y), read(x).double()),
            ),
            Command::while_loop(
                Test::less(number(0), read(x)),
                Command::sequence([
                    Command::assign(variable(x), read(x) - number(1)),
                    Command::assign(variable(y), read(y) % number(2)),
                ]),
            ),
        ]);
        let program = parse::<Binary>(source).unwrap();
        assert_eq!(program.program().body(), &expected);
        assert_eq!(program.names().iter().collect::<Vec<_>>(), ["x", "y"]);
        assert_eq!(program.program().layout(), &TupleTree::new(2));
    }

    #[test]
    fn the_derived_tests_are_held_as_the_library_builds_them() {
        let source = "variables a, b\n\
                      if a != b and even(a) and a > b and a >= b { skip }";
        let (a, b) = (0, 1);
        let test = Test::and(
            Test::and(
                Test::and(Test::not_equal(read(a), read(b)), Test::even(read(a))),
                Test::greater(read(a), read(b)),
            ),
            Test::greater_or_equal(read(a), read(b)),
        );
        assert_eq!(body(source), Command::when(test, Command::Skip));
    }

    #[test]
    fn operators_group_to_the_left_and_products_bind_first() {
        let source = "variables a\na := 10 - 3 - 2 / 1 % 4 + a * a";
        let expected =
            number(10) - number(3) - number(2) / number(1) % number(4) + read(0) * read(0);
        assert_eq!(body(source), Command::assign(variable(0), expected));
        let source = "variables a\na := 10 - (3 - 2) * (a + 1)";
        let expected = number(10) - (number(3) - number(2)) * (read(0) + number(1));
        assert_eq!(body(source), Command::assign(variable(0), expected));
    }

    #[test]
    fn not_binds_before_and_and_and_before_or() {
        let source = "variables a\nif not a = 0 or a = 1 and a = 2 { }";
        let test = Test::or(
            Test::Not(Box::new(Test::equal(read(0), number(0)))),
            Test::and(Test::equal(read(0), number(1)), Test::equal(read(0), number(2))),
        );
        assert_eq!(body(source), Command::when(test, Command::Skip));
        let source = "variables a\nif not (a = 0 or a = 1) and (a = 2) { }";
        let test = Test::and(
            Test::Not(Box::new(Test::or(
                Test::equal(read(0), number(0)),
                Test::equal(read(0), number(1)),
            ))),
            Test::equal(read(0), number(2)),
        );
        assert_eq!(body(source), Command::when(test, Command::Skip));
    }

    #[test]
    fn a_parenthesis_opens_a_test_only_if_it_holds_one() {
        // `(a + 1)` is an expression and `(a < 1)` a test, at the same
        // place.
        let compared = "variables a\nif (a + 1) * 2 < 3 { }";
        let test = Test::less((read(0) + number(1)) * number(2), number(3));
        assert_eq!(body(compared), Command::when(test, Command::Skip));
        let grouped = "variables a\nif ((a < 1)) { }";
        let test = Test::less(read(0), number(1));
        assert_eq!(body(grouped), Command::when(test, Command::Skip));
        let nested = "variables a\nif ((a) < (1)) or (odd((a))) { }";
        let test = Test::or(Test::less(read(0), number(1)), Test::odd(read(0)));
        assert_eq!(body(nested), Command::when(test, Command::Skip));
    }

    #[test]
    fn the_symbols_of_mathematics_stand_for_their_ascii_forms() {
        let unicode = "variables a\nif a ≠ 1 and a ≤ 2 and a ≥ 3 { a := a − 1 · 2 × 3 }";
        let ascii = "variables a\nif a != 1 and a <= 2 and a >= 3 { a := a - 1 * 2 * 3 }";
        assert_eq!(body(unicode), body(ascii));
    }

    #[test]
    fn semicolons_comments_and_line_breaks_only_separate() {
        let spaced = "# a program\nvariables a, b;\na := 1; b := 2;  # two\n# and done\n";
        let dense = "variables a,b a:=1 b:=2";
        assert_eq!(body(spaced), body(dense));
        assert_eq!(
            body(dense),
            Command::sequence([
                Command::assign(variable(0), number(1)),
                Command::assign(variable(1), number(2)),
            ])
        );
    }

    #[test]
    fn braces_of_one_command_are_that_command_and_of_none_skip() {
        let source = "variables a\nwhile a < 1 { { a := 1 } }\nif a = 0 {} else {}\n{}";
        let expected = Command::sequence([
            Command::while_loop(
                Test::less(read(0), number(1)),
                Command::assign(variable(0), number(1)),
            ),
            Command::when(Test::equal(read(0), number(0)), Command::Skip),
            Command::Skip,
        ]);
        assert_eq!(body(source), expected);
        let source = "variables a\n{ a := 1; a := 2 } a := 3";
        let expected = Command::sequence([
            Command::sequence([
                Command::assign(variable(0), number(1)),
                Command::assign(variable(0), number(2)),
            ]),
            Command::assign(variable(0), number(3)),
        ]);
        assert_eq!(body(source), expected);
    }

    #[test]
    fn else_if_nests_a_conditional_in_the_otherwise() {
        let source = "variables a\nif a = 0 { a := 1 } else if a = 1 { a := 2 } else { a := 3 }";
        let expected = Command::if_else(
            Test::equal(read(0), number(0)),
            Command::assign(variable(0), number(1)),
            Command::if_else(
                Test::equal(read(0), number(1)),
                Command::assign(variable(0), number(2)),
                Command::assign(variable(0), number(3)),
            ),
        );
        assert_eq!(body(source), expected);
    }

    #[test]
    fn leave_names_a_block_counting_outward_from_zero() {
        let source = "block { block { leave; leave 0; leave 1 } }";
        let leaves = Command::sequence([
            Command::leave(BlockIndex::INNERMOST),
            Command::leave(BlockIndex::INNERMOST),
            Command::leave(BlockIndex::new(1)),
        ]);
        assert_eq!(body(source), Command::block(Command::block(leaves)));
    }

    #[test]
    fn arrays_are_declared_beside_the_variables_and_indexed_in_brackets() {
        let source = "variables n\narrays a, b\nvariables m\na[n] := b[a[1]] + m; m := a[0]";
        let program = parse::<Binary>(source).unwrap();
        let kinds = [Kind::Number, Kind::Array, Kind::Array, Kind::Number];
        assert_eq!(program.program().kinds(), kinds);
        let element = |array, index| Expression::element(variable(array), index);
        let expected = Command::sequence([
            Command::assign_element(
                variable(1),
                read(0),
                element(2, element(1, number(1))) + read(3),
            ),
            Command::assign(variable(3), element(1, number(0))),
        ]);
        assert_eq!(program.program().body(), &expected);
        // The declarations are written a line for every run of one kind.
        assert_eq!(
            print(&program),
            "variables n\narrays a, b\nvariables m\n\na[n] := b[a[1]] + m\nm := a[0]\n"
        );
        // A program of arrays alone, and an element in a test.
        let program = parse::<Binary>("arrays a; if a[0] < a[1] { a[0] := a[1] }").unwrap();
        assert_eq!(program.program().kinds(), [Kind::Array]);
    }

    #[test]
    fn a_program_may_have_no_variables_and_no_commands() {
        for source in ["", "  # nothing\n", "skip", "variables a"] {
            let program = parse::<Binary>(source).unwrap();
            assert_eq!(program.program().body(), &Command::Skip, "{source:?}");
        }
        assert_eq!(parse::<Binary>("").unwrap().names().len(), 0);
        let program = parse::<Binary>("").unwrap();
        let start = program.start::<Natural>([]).unwrap();
        assert_eq!(interpret(program.program(), &start, StepLimit::DEFAULT).unwrap().store, start);
    }

    #[test]
    fn negative_numbers_are_integers() {
        let source = "variables a\na := -3 - -4 * a";
        let program = parse::<Signed>(source).unwrap();
        let minus = |value: i64| Expression::<Signed>::Constant(Integer::from(value));
        let expected = minus(-3) - minus(-4) * Expression::read(variable(0));
        assert_eq!(program.program().body(), &Command::assign(variable(0), expected));
        assert_eq!(failure(source), (ParseErrorKind::NegativeNatural, "-3"));
        assert_eq!(failure("variables a\na := - 7"), (ParseErrorKind::NegativeNatural, "- 7"));
    }

    #[test]
    fn a_number_may_have_the_most_digits_and_no_more() {
        let longest = "9".repeat(MAXIMUM_DIGITS);
        let program = parse::<Binary>(&format!("variables a\na := {longest}")).unwrap();
        let value: Natural = longest.parse().unwrap();
        assert_eq!(
            program.program().body(),
            &Command::assign(variable(0), Expression::natural(value))
        );
        let source = format!("variables a\na := 1{longest}");
        let error = parse::<Binary>(&source).unwrap_err();
        let kind =
            ParseErrorKind::NumberTooLong { digits: MAXIMUM_DIGITS + 1, maximum: MAXIMUM_DIGITS };
        assert_eq!(error, ParseError::new(kind, Span::new(17, 17 + 1001)));
    }
}

mod malformed {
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
        assert_eq!(
            failure("variables a\na := 1 @ 2"),
            (ParseErrorKind::UnexpectedCharacter('@'), "@")
        );
        assert_eq!(failure("variables a\na : 1"), (ParseErrorKind::UnexpectedCharacter(':'), ":"));
        assert_eq!(
            failure("variables a\nif a ! 1 {}"),
            (ParseErrorKind::UnexpectedCharacter('!'), "!")
        );
        assert_eq!(
            failure("variables a\na := 1 → 2"),
            (ParseErrorKind::UnexpectedCharacter('→'), "→")
        );
        let error = error("variables a\na := 1 → 2");
        assert_eq!(
            error.render("variables a\na := 1 → 2"),
            "2:8: unexpected character '→'\na := 1 → 2\n       ^"
        );
    }

    #[test]
    fn digits_run_into_letters_are_no_number() {
        assert_eq!(
            failure("variables a\na := 12ab + 1"),
            (ParseErrorKind::MalformedNumber, "12ab")
        );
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
        assert_eq!(
            refused("n := 1 + n[0]"),
            (kind("n", Kind::Number, Kind::Array), "n".to_owned())
        );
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
        assert_eq!(
            failure("variables n\narrays a\nn := a[]"),
            (expected(Expected::Expression), "]")
        );
        assert_eq!(failure("variables n\narrays a\na[0] 1"), (expected(Expected::Assign), "1"));
        assert_eq!(failure("arrays"), (expected(Expected::Name), ""));
        assert_eq!(failure("variables arrays"), (expected(Expected::Name), "arrays"));
    }

    #[test]
    fn a_body_is_braces_and_a_brace_is_closed() {
        assert_eq!(failure("variables a\nwhile a < 1 a := 1"), (expected(Expected::Body), "a"));
        assert_eq!(failure("variables a\nif a < 1"), (expected(Expected::Body), ""));
        assert_eq!(failure("block skip"), (expected(Expected::Body), "skip"));
        assert_eq!(
            failure("variables a\nif a = 1 {} else skip"),
            (expected(Expected::Body), "skip")
        );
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
        assert_eq!(
            failure("variables a\na := (a < 1)"),
            (expected(Expected::CloseParenthesis), "<")
        );
    }

    #[test]
    fn an_expression_is_expected_where_missing() {
        assert_eq!(failure("variables a\na :="), (expected(Expected::Expression), ""));
        assert_eq!(failure("variables a\na := * 2"), (expected(Expected::Expression), "*"));
        assert_eq!(failure("variables a\na := 1 +"), (expected(Expected::Expression), ""));
        assert_eq!(failure("variables a\na := ()"), (expected(Expected::Expression), ")"));
        assert_eq!(failure("variables a\na := -a"), (expected(Expected::Number), "a"));
        assert_eq!(
            failure("variables a\na := halve a"),
            (expected(Expected::OpenParenthesis), "a")
        );
        assert_eq!(failure("variables a\nif odd a {}"), (expected(Expected::OpenParenthesis), "a"));
        assert_eq!(
            failure("variables a\na := (1 + 2 3"),
            (expected(Expected::CloseParenthesis), "3")
        );
        assert_eq!(
            failure("variables a\na := double(1"),
            (ParseErrorKind::UnclosedParenthesis, "(")
        );
        assert_eq!(failure("variables a\na := ((1)"), (ParseErrorKind::UnclosedParenthesis, "("));
        assert_eq!(error("variables a\na := ((1)").span, Span::new(17, 18));
    }

    #[test]
    fn a_leave_must_be_inside_the_block_it_names() {
        let outside = |block: u64, blocks| ParseErrorKind::LeavesOutside {
            block: Natural::from(block),
            blocks,
        };
        assert_eq!(failure("leave"), (outside(0, 0), "leave"));
        assert_eq!(failure("block { leave 1 }"), (outside(1, 1), "leave 1"));
        assert_eq!(failure("block { } leave"), (outside(0, 0), "leave"));
        let huge = "block { leave 99999999999999999999 }";
        let (kind, text) = failure(huge);
        assert_eq!(
            kind,
            ParseErrorKind::LeavesOutside {
                block: "99999999999999999999".parse().unwrap(),
                blocks: 1
            }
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
}

/// The nesting limit, as the parser and [`Program::new`] see it.
mod nesting {
    use super::*;

    fn too_deep() -> ParseErrorKind {
        ParseErrorKind::TooDeep { maximum: MAXIMUM_NESTING }
    }

    /// `a := 1 + 1 + …` with `operators` additions: an assignment above
    /// an expression `operators + 1` deep.
    fn sum(operators: usize) -> String {
        format!("variables a\na := 1{}", " + 1".repeat(operators))
    }

    #[test]
    fn a_program_as_deep_as_the_limit_is_read_and_one_deeper_is_not() {
        let deepest = MAXIMUM_NESTING - 2;
        let program = parse::<Binary>(&sum(deepest)).unwrap();
        // The same body is a program when built, one level deeper is not.
        let body = program.program().body().clone();
        assert!(Program::new(TupleTree::new(1), body.clone()).is_ok());
        let source = sum(deepest + 1);
        let (kind, text) = failure(&source);
        assert_eq!((kind, text), (too_deep(), ":="));
        let Command::Assign(_, expression) = body else { panic!("an assignment") };
        let deeper = Command::assign(variable(0), expression + number(1));
        assert_eq!(
            Program::new(TupleTree::new(1), deeper),
            Err(ProgramError::TooDeep { depth: MAXIMUM_NESTING + 1, maximum: MAXIMUM_NESTING })
        );
        // A chain far too long stops at the operator that goes too deep.
        let source = sum(10 * MAXIMUM_NESTING);
        let refused = error(&source);
        assert_eq!(refused.kind, too_deep());
        assert_eq!(refused.span.text(&source), "+");
        let operators_before = source[..refused.span.start as usize].matches('+').count();
        assert_eq!(operators_before, MAXIMUM_NESTING - 1);
    }

    #[test]
    fn brackets_and_nots_are_bounded_even_where_the_program_is_not_deep() {
        let parenthesised =
            |depth: usize| format!("variables a\na := {}a{}", "(".repeat(depth), ")".repeat(depth));
        let program = parse::<Binary>(&parenthesised(MAXIMUM_NESTING)).unwrap();
        assert_eq!(program.program().body(), &Command::assign(variable(0), read(0)));
        let source = parenthesised(MAXIMUM_NESTING + 1);
        let refused = error(&source);
        assert_eq!(refused.kind, too_deep());
        assert_eq!(refused.span.start as usize, "variables a\na := ".len() + MAXIMUM_NESTING);
        let braces = |depth: usize| format!("{}skip{}", "{".repeat(depth), "}".repeat(depth));
        assert_eq!(body(&braces(MAXIMUM_NESTING)), Command::Skip);
        assert_eq!(failure(&braces(MAXIMUM_NESTING + 1)), (too_deep(), "{"));
        let tests = |depth: usize| {
            format!("variables a\nif {}a = 0) {{}}", "(".repeat(depth)).replacen(
                ')',
                &")".repeat(depth),
                1,
            )
        };
        assert!(parse::<Binary>(&tests(MAXIMUM_NESTING)).is_ok());
        assert_eq!(failure(&tests(MAXIMUM_NESTING + 1)).0, too_deep());
        // A million brackets are refused, not overflowed.
        let source = parenthesised(1_000_000);
        assert_eq!(error(&source).kind, too_deep());
        let nots = |count: usize| format!("variables a\nif {}a = 0 {{}}", "not ".repeat(count));
        let source = nots(MAXIMUM_NESTING - 3);
        assert!(parse::<Binary>(&source).is_ok());
        // The `if` above the `not`s is one level too deep.
        assert_eq!(failure(&nots(MAXIMUM_NESTING - 2)), (too_deep(), "if"));
        // The parser stops at a `not`, before it builds what it would refuse.
        assert_eq!(failure(&nots(1_000_000)), (too_deep(), "not"));
    }

    #[test]
    fn a_long_chain_of_else_ifs_is_bounded() {
        let chain = |count: usize| {
            let mut source = String::from("variables a\nif a = 0 { }");
            for _ in 0..count {
                source.push_str(" else if a = 0 { }");
            }
            source
        };
        let longest = MAXIMUM_NESTING - 3;
        assert!(parse::<Binary>(&chain(longest)).is_ok());
        assert_eq!(failure(&chain(longest + 1)).0, too_deep());
        assert_eq!(failure(&chain(1_000_000)).0, too_deep());
    }

    #[test]
    fn the_deepest_programs_of_every_kind_survive_the_round_trip() {
        // Blocks in blocks, each a sequence, to the limit.
        let mut command = Command::<Binary>::leave(BlockIndex::new(0));
        let mut depth = 1;
        while depth + 2 <= MAXIMUM_NESTING {
            command = Command::block(Command::sequence([command, Command::Skip]));
            depth += 2;
        }
        let program = NamedProgram::numbered(Program::new(TupleTree::new(0), command).unwrap());
        assert_eq!(parse::<Binary>(&print(&program)).unwrap(), program);
        // Negations, parenthesised conjunctions and products to the limit.
        let mut test = Test::<Binary>::equal(read(0), number(0));
        let mut depth = 3;
        while depth + 2 <= MAXIMUM_NESTING {
            test = Test::Not(Box::new(Test::and(test, Test::odd(read(0)))));
            depth += 2;
        }
        let program = Program::new(TupleTree::new(1), Command::when(test, Command::Skip)).unwrap();
        let program = NamedProgram::numbered(program);
        assert_eq!(parse::<Binary>(&print(&program)).unwrap(), program);
        let mut expression = read(0);
        let mut depth = 2;
        while depth + 2 <= MAXIMUM_NESTING {
            expression = number(2) * (expression + number(1));
            depth += 2;
        }
        let program = Program::new(TupleTree::new(1), Command::assign(variable(0), expression));
        let program = NamedProgram::numbered(program.unwrap());
        assert_eq!(parse::<Binary>(&print(&program)).unwrap(), program);
    }
}

mod printing {
    use super::*;

    /// The texts of the programs, beside the group, and the programs the
    /// library builds.
    fn programs<N: Arithmetic>() -> [(&'static str, Program<N, TupleTree>); 7] {
        [
            (include_str!("../programs/factorial.imp"), programs::factorial()),
            (
                include_str!("../programs/greatest_common_divisor.imp"),
                programs::greatest_common_divisor(),
            ),
            (include_str!("../programs/collatz_steps.imp"), programs::collatz_steps()),
            (
                include_str!("../programs/collatz_steps_by_division.imp"),
                programs::collatz_steps_by_division(),
            ),
            (include_str!("../programs/sum_of_squares.imp"), programs::sum_of_squares()),
            (include_str!("../programs/primes_below.imp"), programs::primes_below()),
            (include_str!("../programs/sieve.imp"), programs::sieve()),
        ]
    }

    /// The text without the comment at its head.
    fn uncommented(text: &str) -> &str {
        let mut rest = text;
        while rest.starts_with('#') {
            rest = rest.split_once('\n').map_or("", |(_, rest)| rest);
        }
        rest
    }

    fn texts_are_the_programs<N: Arithmetic>() {
        for (text, built) in programs::<N>() {
            let read = parse::<N>(text).unwrap();
            assert_eq!(read.program(), &built, "{text}");
            let named = NamedProgram::new(built, read.names().clone()).unwrap();
            assert_eq!(print(&named), uncommented(text));
        }
    }

    #[test]
    fn the_texts_of_the_programs_are_the_programs_the_library_builds() {
        texts_are_the_programs::<Binary>();
        texts_are_the_programs::<Signed>();
    }

    #[test]
    fn a_program_is_written_a_command_a_line_with_only_the_needed_parentheses() {
        let source = "variables x, y\n\
                      if not (x = 0 or y = 1) and not odd(x) { x := (x - (y - 1)) * (2 * y) }\n\
                      else if (x < 1 and y < 1) or 0 < x { block { leave } } else { y := halve(x + 1) }";
        let printed = print(&parse::<Binary>(source).unwrap());
        assert_eq!(
            printed,
            "variables x, y\n\
             \n\
             if not (x = 0 or y = 1) and even(x) {\n    x := (x - (y - 1)) * (2 * y)\n} \
             else if x < 1 and y < 1 or 0 < x {\n    block {\n        leave\n    }\n} \
             else {\n    y := halve(x + 1)\n}\n"
        );
    }

    #[test]
    fn sequences_of_fewer_than_two_commands_read_back_as_what_they_mean() {
        let assign = Command::<Binary>::assign(variable(0), number(1));
        let nested = Command::sequence([
            Command::sequence([assign.clone(), assign.clone()]),
            Command::Skip,
            Command::sequence([]),
            Command::sequence([assign.clone()]),
        ]);
        let program = NamedProgram::numbered(Program::new(TupleTree::new(1), nested).unwrap());
        let printed = print(&program);
        assert_eq!(
            printed,
            "variables v0\n\n{\n    v0 := 1\n    v0 := 1\n}\nskip\n{}\n{\n    v0 := 1\n}\n"
        );
        let expected = Command::sequence([
            Command::sequence([assign.clone(), assign.clone()]),
            Command::Skip,
            Command::Skip,
            assign.clone(),
        ]);
        assert_eq!(parse::<Binary>(&printed).unwrap().program().body(), &expected);
        for body in [Command::<Binary>::sequence([]), Command::Skip] {
            let program = NamedProgram::numbered(Program::new(TupleTree::new(0), body).unwrap());
            assert_eq!(print(&program), "");
        }
        let lonely = Command::sequence([assign.clone()]);
        let program = NamedProgram::numbered(Program::new(TupleTree::new(1), lonely).unwrap());
        assert_eq!(print(&program), "variables v0\n\nv0 := 1\n");
    }

    #[test]
    fn negative_constants_are_written_with_their_sign() {
        let minus = |value: i64| Expression::<Signed>::Constant(Integer::from(value));
        let body = Command::assign(variable(0), minus(-3) - minus(-4) * minus(5));
        let program = NamedProgram::numbered(Program::new(TupleTree::new(1), body).unwrap());
        assert_eq!(print(&program), "variables v0\n\nv0 := -3 - -4 * 5\n");
        assert_eq!(parse::<Signed>(&print(&program)).unwrap(), program);
    }

    #[test]
    fn writing_onto_a_writer_and_displaying_agree_with_print() {
        let program = parse::<Binary>(include_str!("../programs/primes_below.imp")).unwrap();
        let mut written = String::new();
        write(&program, &mut written).unwrap();
        assert_eq!(written, print(&program));
        assert_eq!(program.to_string(), print(&program));
    }

    /// The positions of the variables of `kinds` that hold `kind`.
    fn positions(kinds: &[Kind], kind: Kind) -> Vec<usize> {
        (0..kinds.len()).filter(|&position| kinds[position] == kind).collect()
    }

    /// Any expression over variables of `kinds`, of which the first holds a
    /// number, `depth` deep at most.
    fn expressions<N: Arithmetic>(
        kinds: &[Kind],
        constants: BoxedStrategy<N::Value>,
    ) -> BoxedStrategy<Expression<N>> {
        let numbers = positions(kinds, Kind::Number);
        let arrays = positions(kinds, Kind::Array);
        let leaf = prop_oneof![
            constants.prop_map(Expression::Constant),
            prop::sample::select(numbers)
                .prop_map(|position| Expression::read(Variable::new(position))),
        ];
        leaf.prop_recursive(5, 32, 2, move |inner| {
            let operations = prop_oneof![
                (0..5_usize, inner.clone(), inner.clone()).prop_map(|(operator, left, right)| {
                    match operator {
                        0 => left + right,
                        1 => left - right,
                        2 => left * right,
                        3 => left / right,
                        _ => left % right,
                    }
                }),
                (any::<bool>(), inner.clone()).prop_map(|(halve, operand)| {
                    if halve { operand.halve() } else { operand.double() }
                }),
            ];
            if arrays.is_empty() {
                return operations.boxed();
            }
            let elements = (prop::sample::select(arrays.clone()), inner)
                .prop_map(|(array, index)| Expression::element(Variable::new(array), index));
            prop_oneof![operations, elements].boxed()
        })
        .boxed()
    }

    fn tests<N: Arithmetic>(expressions: BoxedStrategy<Expression<N>>) -> BoxedStrategy<Test<N>> {
        let leaf = prop_oneof![
            (0..3_usize, expressions.clone(), expressions.clone()).prop_map(
                |(relation, left, right)| match relation {
                    0 => Test::equal(left, right),
                    1 => Test::less(left, right),
                    _ => Test::less_or_equal(left, right),
                }
            ),
            expressions.prop_map(Test::odd),
        ];
        leaf.prop_recursive(4, 16, 2, |inner| {
            prop_oneof![
                inner.clone().prop_map(|test| Test::Not(Box::new(test))),
                (inner.clone(), inner.clone()).prop_map(|(first, second)| Test::and(first, second)),
                (inner.clone(), inner).prop_map(|(first, second)| Test::or(first, second)),
            ]
        })
        .boxed()
    }

    fn commands<N: Arithmetic>(
        kinds: &[Kind],
        expressions: BoxedStrategy<Expression<N>>,
        tests: BoxedStrategy<Test<N>>,
    ) -> BoxedStrategy<Command<N>> {
        let assignments =
            (prop::sample::select(positions(kinds, Kind::Number)), expressions.clone())
                .prop_map(|(position, value)| Command::assign(Variable::new(position), value));
        let arrays = positions(kinds, Kind::Array);
        let assignments = if arrays.is_empty() {
            assignments.boxed()
        } else {
            let writes = (prop::sample::select(arrays), expressions.clone(), expressions).prop_map(
                |(array, index, value)| Command::assign_element(Variable::new(array), index, value),
            );
            prop_oneof![assignments, writes].boxed()
        };
        let leaf = prop_oneof![
            Just(Command::Skip),
            assignments,
            (0..3_u32).prop_map(|block| Command::leave(BlockIndex::new(block))),
        ];
        leaf.prop_recursive(4, 24, 4, move |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 2..4).prop_map(Command::sequence),
                (tests.clone(), inner.clone(), inner.clone())
                    .prop_map(|(test, then, otherwise)| Command::if_else(test, then, otherwise)),
                (tests.clone(), inner.clone())
                    .prop_map(|(test, body)| Command::while_loop(test, body)),
                inner.prop_map(Command::block),
            ]
        })
        .boxed()
    }

    /// `command` with every leave of a block it is not in made `skip`.
    fn leaving_only_blocks_around<N: Arithmetic>(command: Command<N>, blocks: u32) -> Command<N> {
        let within = |command: Box<Command<N>>, blocks| {
            Box::new(leaving_only_blocks_around(*command, blocks))
        };
        match command {
            Command::Leave(block) if block.get() >= blocks => Command::Skip,
            Command::Sequence(commands) => Command::Sequence(
                commands
                    .into_iter()
                    .map(|command| leaving_only_blocks_around(command, blocks))
                    .collect(),
            ),
            Command::If(test, then, otherwise) => {
                Command::If(test, within(then, blocks), within(otherwise, blocks))
            }
            Command::While(test, body) => Command::While(test, within(body, blocks)),
            Command::Block(body) => Command::Block(within(body, blocks + 1)),
            command @ (Command::Skip
            | Command::Assign(..)
            | Command::AssignElement(..)
            | Command::Leave(_)) => command,
        }
    }

    fn named_programs<N: Arithmetic>(
        constants: fn() -> BoxedStrategy<N::Value>,
    ) -> impl Strategy<Value = NamedProgram<N>> {
        let names = prop::sample::subsequence(vec!["a", "b2", "_c", "élan", "x_y", "Z"], 1..=6);
        let declared = names.prop_flat_map(|names| {
            // The first variable holds a number, and any other may hold an
            // array.
            let arrays = prop::collection::vec(any::<bool>(), names.len() - 1);
            (Just(names), arrays)
        });
        declared.prop_flat_map(move |(names, arrays)| {
            let kinds: Vec<Kind> = std::iter::once(Kind::Number)
                .chain(arrays.iter().map(|&array| if array { Kind::Array } else { Kind::Number }))
                .collect();
            let variables = names.len();
            let expressions = expressions::<N>(&kinds, constants());
            let tests = tests(expressions.clone());
            let arrays: Vec<Variable> =
                positions(&kinds, Kind::Array).into_iter().map(Variable::new).collect();
            commands(&kinds, expressions, tests).prop_map(move |body| {
                let body = leaving_only_blocks_around(body, 0);
                let layout = TupleTree::new(variables);
                let program = Program::with_arrays(layout, arrays.clone(), body).unwrap();
                let names = Names::new(names.iter().map(|&name| name.to_owned()).collect());
                NamedProgram::new(program, names.unwrap()).unwrap()
            })
        })
    }

    /// Words to make texts of, most of them the language's.
    const WORDS: [&str; 37] = [
        "variables",
        "arrays",
        "[",
        "]",
        "a",
        "b",
        ",",
        ":=",
        "1",
        "-",
        "+",
        "*",
        "/",
        "%",
        "(",
        ")",
        "{",
        "}",
        "if",
        "else",
        "while",
        "block",
        "leave",
        "skip",
        "not",
        "and",
        "or",
        "odd",
        "even",
        "<",
        "=",
        "!=",
        ">=",
        ";",
        "\n",
        "# x\n",
        "halve",
    ];

    fn naturals() -> BoxedStrategy<Natural> {
        prop_oneof![0..20_u64, any::<u64>()].prop_map(Natural::from).boxed()
    }

    fn integers() -> BoxedStrategy<Integer> {
        prop_oneof![-20..20_i64, any::<i64>()].prop_map(Integer::from).boxed()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn a_printed_program_reads_back_as_itself(program in named_programs::<Binary>(naturals)) {
            let printed = print(&program);
            let read = parse::<Binary>(&printed);
            prop_assert_eq!(read.as_ref(), Ok(&program), "{}", printed);
        }

        #[test]
        fn any_string_of_words_is_a_program_or_an_error_in_it(
            words in prop::collection::vec(prop::sample::select(WORDS.to_vec()), 0..40),
        ) {
            let source = words.join(" ");
            match parse::<Signed>(&source) {
                Ok(program) => {
                    let (checked, body) = (program.program(), program.program().body().clone());
                    let arrays = checked.arrays();
                    prop_assert!(Program::with_arrays(*checked.layout(), arrays, body).is_ok());
                    let printed = print(&program);
                    let again = parse::<Signed>(&printed).unwrap();
                    prop_assert_eq!(print(&again), printed);
                }
                Err(error) => {
                    prop_assert!(error.span.end as usize <= source.len());
                    prop_assert!(error.span.start <= error.span.end);
                    prop_assert!(!error.render(&source).is_empty());
                }
            }
        }

        #[test]
        fn a_printed_integer_program_reads_back_as_itself(program in named_programs::<Signed>(integers)) {
            let printed = print(&program);
            let read = parse::<Signed>(&printed);
            prop_assert_eq!(read.as_ref(), Ok(&program), "{}", printed);
        }
    }
}

mod running {
    use super::*;

    #[test]
    fn a_program_starts_on_the_values_named_and_zero_elsewhere() {
        let program = parse::<Binary>(include_str!("../programs/factorial.imp")).unwrap();
        let start = program.start([("n", Natural::from(5_u64))]).unwrap();
        assert_eq!(start.values(), [Natural::from(5_u64).into(), Natural::zero().into()]);
        assert_eq!(
            program.start([("m", Natural::zero())]),
            Err(InputError::NoSuchVariable("m".to_owned()))
        );
        assert_eq!(
            program.start([("n", Natural::zero()), ("n", Natural::zero())]),
            Err(InputError::Twice("n".to_owned()))
        );
        let end = interpret(program.program(), &start, StepLimit::DEFAULT).unwrap();
        assert_eq!(end.store.values()[1].number(), Some(&Natural::from(120_u64)));
    }

    #[test]
    fn every_program_runs_as_a_term_to_the_store_it_runs_to_natively() {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let inputs: [(&str, &[(&str, u64)]); 7] = [
            ("factorial", &[("n", 6)]),
            ("greatest_common_divisor", &[("a", 84), ("b", 36)]),
            ("collatz_steps", &[("n", 7)]),
            ("collatz_steps_by_division", &[("n", 7)]),
            ("sum_of_squares", &[("n", 5)]),
            ("primes_below", &[("n", 20)]),
            ("sieve", &[("n", 30)]),
        ];
        let texts = [
            include_str!("../programs/factorial.imp"),
            include_str!("../programs/greatest_common_divisor.imp"),
            include_str!("../programs/collatz_steps.imp"),
            include_str!("../programs/collatz_steps_by_division.imp"),
            include_str!("../programs/sum_of_squares.imp"),
            include_str!("../programs/primes_below.imp"),
            include_str!("../programs/sieve.imp"),
        ];
        for ((name, inputs), text) in inputs.into_iter().zip(texts) {
            let program = parse::<Binary>(text).unwrap();
            let values = inputs.iter().map(|&(name, value)| (name, Natural::from(value)));
            let start = program.start(values).unwrap();
            let native = interpret(program.program(), &start, StepLimit::DEFAULT).unwrap();
            let run = execute(program.program(), &mut library, &start, Fuel::DEFAULT).unwrap();
            assert_eq!(run.store, native.store, "{name}");
            assert!(run.metrics.beta_steps > 0);
        }
    }

    #[test]
    fn a_run_as_a_term_fails_without_its_components_or_its_fuel() {
        let program = parse::<Binary>(include_str!("../programs/factorial.imp")).unwrap();
        let start = program.start([("n", Natural::from(5_u64))]).unwrap();
        let mut empty = Library::new();
        let error = execute(program.program(), &mut empty, &start, Fuel::DEFAULT).unwrap_err();
        assert!(matches!(error, ExecuteError::Load(_)), "{error}");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let fuel = Fuel::steps(100);
        let error = execute(program.program(), &mut library, &start, fuel).unwrap_err();
        assert!(matches!(error, ExecuteError::Run(NormalizeError::OutOfFuel(_))), "{error}");
    }

    #[test]
    fn an_array_is_given_to_a_program_by_name_and_starts_empty_otherwise() {
        let program = parse::<Binary>(include_str!("../programs/sieve.imp")).unwrap();
        let start = program.start([("n", SlotValue::Number(Natural::from(9_u64)))]).unwrap();
        assert_eq!(start.values()[4], SlotValue::Array(ArrayValue::new()));
        let given = ArrayValue::from_elements([Natural::from(1_u64)]);
        let start = program.start([("composite", SlotValue::Array(given.clone()))]).unwrap();
        assert_eq!(start.values()[4], SlotValue::Array(given.clone()));
        assert_eq!(
            program.start([("composite", SlotValue::Number(Natural::zero()))]),
            Err(InputError::WrongKind {
                name: "composite".to_owned(),
                holds: Kind::Array,
                given: Kind::Number
            })
        );
        let error = program.start([("n", SlotValue::Array(given))]).unwrap_err();
        assert_eq!(error.to_string(), "`n` holds a number, and is given an array");
    }

    #[test]
    fn an_array_is_read_as_a_program_writes_one() {
        let array =
            |values: &[u64]| ArrayValue::from_elements(values.iter().map(|&v| Natural::from(v)));
        assert_eq!(parse_array::<Binary>("[3, 1, 2]"), Ok(array(&[3, 1, 2])));
        assert_eq!(parse_array::<Binary>(" [ 3,1 ,2 ] "), Ok(array(&[3, 1, 2])));
        assert_eq!(parse_array::<Binary>("[]"), Ok(array(&[])));
        assert_eq!(parse_array::<Binary>("[ ]"), Ok(array(&[])));
        for text in ["", "3", "[3", "3]", "[3,]", "[,]", "[-1]", "[a]", "[[1]]"] {
            let error = parse_array::<Binary>(text).unwrap_err();
            assert_eq!(error, NotAnArray { numbers: "natural numbers", given: text.to_owned() });
        }
        assert_eq!(
            parse_array::<Signed>("[1, -2]").map(|array| print_array::<Signed>(&array)),
            Ok("[1, -2]".to_owned())
        );
        assert_eq!(parse_array::<Signed>("[x]").unwrap_err().numbers, "whole numbers");
        assert_eq!(
            NotAnArray { numbers: "natural numbers", given: "3".to_owned() }.to_string(),
            "\"3\" is not an array of natural numbers: they stand in brackets, separated by \
             commas, as in [3, 1, 2]"
        );
        // An array is written as long as it is, its zeros included.
        let mut sparse = array(&[]);
        sparse.set(Natural::from(3_u64), Natural::from(5_u64));
        assert_eq!(print_array::<Binary>(&sparse), "[0, 0, 0, 5]");
        let mut text = String::new();
        write_array::<Binary>(&array(&[7]), &mut text).unwrap();
        assert_eq!(text, "[7]");
    }

    #[test]
    fn a_value_is_read_as_a_program_writes_a_number() {
        assert_eq!(parse_value::<Binary>("120"), Ok(Natural::from(120_u64)));
        assert_eq!(parse_value::<Signed>("-120"), Ok(Integer::from(-120)));
        assert_eq!(parse_value::<Signed>("-0"), Ok(Integer::from(0)));
        for text in ["", "-", "1a", " 1", "+1", "--1"] {
            let error = parse_value::<Signed>(text).unwrap_err();
            assert_eq!((error.expected, error.given.as_str()), ("whole number", text));
        }
        let error = parse_value::<Binary>("-1").unwrap_err();
        assert_eq!((error.expected, error.given.as_str()), ("natural number", "-1"));
        for text in ["0", "120", "-120", "123456789012345678901234567890"] {
            let value = parse_value::<Signed>(text).unwrap();
            assert_eq!(print_value::<Signed>(&value), text);
        }
        assert_eq!(print_value::<Signed>(&Integer::from(0)), "0");
        assert_eq!(print_value::<Binary>(&Natural::from(7_u64)), "7");
    }

    #[test]
    fn names_are_names_once_each_and_one_for_every_variable() {
        let names =
            |names: &[&str]| Names::new(names.iter().map(|&name| name.to_owned()).collect());
        assert!(names(&["a", "_b", "c3", "δ"]).is_ok());
        assert_eq!(names(&[""]), Err(NameError::NotAName(String::new())));
        assert_eq!(names(&["3a"]), Err(NameError::NotAName("3a".to_owned())));
        assert_eq!(names(&["a-b"]), Err(NameError::NotAName("a-b".to_owned())));
        assert_eq!(names(&["while"]), Err(NameError::Keyword("while".to_owned())));
        assert_eq!(names(&["a", "b", "a"]), Err(NameError::Twice("a".to_owned())));
        let program = programs::factorial::<Binary>();
        assert_eq!(
            NamedProgram::new(program.clone(), Names::numbered(3)),
            Err(WrongNumberOfNames { names: 3, variables: 2 })
        );
        let numbered = NamedProgram::numbered(program);
        assert_eq!(numbered.names().iter().collect::<Vec<_>>(), ["v0", "v1"]);
        assert_eq!(numbered.names().name(variable(1)), Some("v1"));
        assert_eq!(numbered.names().name(variable(2)), None);
        for error in [
            NameError::NotAName("3a".to_owned()).to_string(),
            WrongNumberOfNames { names: 3, variables: 2 }.to_string(),
            InputError::Twice("n".to_owned()).to_string(),
        ] {
            assert!(!error.is_empty());
        }
    }
}
