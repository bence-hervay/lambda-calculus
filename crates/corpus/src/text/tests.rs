use lambda_syntax::{LineNumber, Location, Span, SyntaxErrorKind, named};
use lambda_term::TermStore;

use super::{Key, ReadError, ReadErrorKind};
use crate::case::{Case, Expectation, Mark};

/// Reads `source` as the cases of a suite called `examples`.
fn read(source: &str) -> Result<Vec<Case>, ReadError> {
    super::read(source, "examples")
}

/// The example of the module documentation.
const EXAMPLE: &str = "\
-- Combinators and the identities between them.

let K = λx y. x
let S = λx y z. x z (y z)

case S K K is the identity
term S K K
normal λx. x

case K keeps its first argument
free a b
term K a b
normal a

case a long term may continue on indented lines
term S (K (S K K))
       (S K K)
normal λx. x

case omega has no normal form
term (λx. x x) (λx. x x)
diverges

case applicative order never gets past the argument
term (λx y. y) ((λx. x x) (λx. x x))
normal λy. y
beyond applicative-order
";

/// Decodes a case into a fresh store and prints its term and expectation.
fn printed(case: &Case) -> (String, Expectation<String>) {
    let mut store = TermStore::new();
    let decoded = case.decode(&mut store).expect("a case that was read decodes");
    let free_variables: Vec<&str> = case.free_variables().iter().map(String::as_str).collect();
    let options = named::PrintOptions { free_variables: &free_variables, ..Default::default() };
    let print = |term| named::print_with(&store, term, options);
    let expectation = match decoded.expectation {
        Expectation::NormalForm(normal_form) => Expectation::NormalForm(print(normal_form)),
        Expectation::Diverges => Expectation::Diverges,
    };
    (print(decoded.term), expectation)
}

fn normal(text: &str) -> Expectation<String> {
    Expectation::NormalForm(text.to_owned())
}

/// The error of reading `source`, with the text its span covers.
#[track_caller]
fn error_at(source: &str) -> (ReadErrorKind, &str) {
    let error = read(source).expect_err("the source is malformed");
    (error.kind, error.span.text(source))
}

mod reading {
    use super::*;

    #[test]
    fn the_documented_example_reads_as_documented() {
        let cases = read(EXAMPLE).unwrap();
        let names: Vec<&str> = cases.iter().map(Case::name).collect();
        assert_eq!(
            names,
            [
                "S K K is the identity",
                "K keeps its first argument",
                "a long term may continue on indented lines",
                "omega has no normal form",
                "applicative order never gets past the argument",
            ]
        );
        let lines: Vec<u32> = cases.iter().map(|case| case.line().get()).collect();
        assert_eq!(lines, [6, 10, 15, 20, 24]);
        assert!(cases.iter().all(|case| case.suite() == "examples"));

        assert_eq!(
            printed(&cases[0]),
            ("(λa b c. a c (b c)) (λa b. a) (λa b. a)".to_owned(), normal("λa. a"))
        );
        assert_eq!(cases[1].free_variables(), ["a", "b"]);
        assert_eq!(printed(&cases[1]), ("(λc d. c) a b".to_owned(), normal("a")));
        assert_eq!(
            printed(&cases[2]).0,
            "(λa b c. a c (b c)) ((λa b. a) ((λa b c. a c (b c)) (λa b. a) (λa b. a))) \
             ((λa b c. a c (b c)) (λa b. a) (λa b. a))"
        );
        assert!(cases[3].expects_divergence());
        assert_eq!(printed(&cases[3]), ("(λa. a a) (λa. a a)".to_owned(), Expectation::Diverges));
        assert_eq!(cases[4].marks(), [Mark::BeyondApplicativeOrder]);
        assert!(cases[..4].iter().all(|case| case.marks().is_empty()));
    }

    #[test]
    fn entries_of_a_case_may_come_in_any_order() {
        let cases = read("case backwards\nnormal x\nterm (λy. y) x\nfree x\n").unwrap();
        assert_eq!(printed(&cases[0]), ("(λa. a) x".to_owned(), normal("x")));
    }

    #[test]
    fn free_variables_are_listed_outermost_first() {
        let cases = read("case open\nfree a b c\nterm λx. x a c\nnormal λx. x a c\n").unwrap();
        assert_eq!(cases[0].free_variables(), ["a", "b", "c"]);
        let mut store = TermStore::new();
        let decoded = cases[0].decode(&mut store).unwrap();
        // Under λx, `a` is three binders out and `c` one.
        assert_eq!(
            lambda_syntax::de_bruijn::print(
                &store,
                decoded.term,
                lambda_syntax::de_bruijn::IndexBase::Zero
            ),
            "λ 0 3 1"
        );
    }

    #[test]
    fn definitions_may_build_on_earlier_ones_and_serve_normal_forms_too() {
        let source = "\
let I = λx. x
let pair = λa b f. f a b
let both = pair I I
case uses definitions on both sides
term (λx. x) both
normal λf. f I I
";
        let cases = read(source).unwrap();
        assert_eq!(
            printed(&cases[0]),
            (
                "(λa. a) ((λa b c. c a b) (λa. a) (λa. a))".to_owned(),
                normal("λa. a (λb. b) (λb. b)")
            )
        );
    }

    #[test]
    fn a_case_sees_only_the_definitions_above_it() {
        let source = "\
let I = λx. x
case before
term I
normal I
let K = λx y. x
case after
term K I
normal λy. I
";
        assert_eq!(read(source).unwrap().len(), 2);
        let early_use = source.replace("term I\n", "term K\n");
        assert_eq!(
            error_at(&early_use),
            (ReadErrorKind::Syntax(SyntaxErrorKind::UnboundVariable("K".into())), "K")
        );
    }

    #[test]
    fn a_variable_hides_a_definition_of_the_same_name() {
        let source = "\
let K = λx y. x
case bound
term λK. K
normal λx. x
case free
free K
term K K
normal K K
";
        let cases = read(source).unwrap();
        assert_eq!(printed(&cases[0]).0, "λa. a");
        assert_eq!(printed(&cases[1]).0, "K K");
    }

    #[test]
    fn comments_and_blank_lines_may_stand_anywhere() {
        let source = "\
-- A title.

let I = λx. x -- the identity

case commented -- this is not part of the name
free a -- one variable

term I -- applied to
     -- (a comment between continuation lines)

     a
normal a -- done
-- The end.
";
        let cases = read(source).unwrap();
        assert_eq!(cases[0].name(), "commented");
        assert_eq!(printed(&cases[0]), ("(λb. b) a".to_owned(), normal("a")));
    }

    #[test]
    fn a_definition_may_continue_on_indented_lines() {
        let source = "let S =\n  λx y z.\n    x z (y z)\ncase s\nterm S\nnormal S\n";
        assert_eq!(printed(&read(source).unwrap()[0]).0, "λa b c. a c (b c)");
    }

    #[test]
    fn both_lambda_symbols_and_windows_line_endings_are_accepted() {
        let cases = read("case ascii\r\nterm \\x. x\r\nnormal λx. x\r\n").unwrap();
        assert_eq!(printed(&cases[0]), ("λa. a".to_owned(), normal("λa. a")));
    }

    #[test]
    fn a_case_may_be_marked_beyond_strategies_in_any_place() {
        let source = "case marked\nbeyond applicative-order -- why\nterm (λx y. y) ((λx. x x) (λx. x x))\n\
                      normal λy. y\nbeyond normal-order\n\
                      case plain\nterm λx. x\nnormal λx. x\n";
        let cases = read(source).unwrap();
        assert_eq!(cases[0].marks(), [Mark::BeyondApplicativeOrder, Mark::BeyondNormalOrder]);
        assert_eq!(cases[1].marks(), []);
        assert_eq!(printed(&cases[0]).1, normal("λa. a"));
    }

    #[test]
    fn cases_of_one_file_share_their_definitions() {
        let cases = read(EXAMPLE).unwrap();
        let mut store = TermStore::new();
        let first = cases[0].decode(&mut store).unwrap();
        let nodes = store.len();
        // S K K again, now as part of the third case: nothing new is built
        // for it, because every case decodes the same definitions.
        let third = cases[2].decode(&mut store).unwrap();
        assert_eq!(first.expectation, third.expectation);
        assert!(store.len() > nodes);
        assert!(store.len() < nodes + 8);
    }
}

mod rejecting {
    use super::*;

    #[test]
    fn an_empty_file_has_no_cases() {
        for source in ["", "\n\n", "-- only a comment\n", "let I = λx. x\n"] {
            let error = read(source).unwrap_err();
            assert_eq!(error.kind, ReadErrorKind::NoCases, "{source:?}");
            assert_eq!(error.span, Span::empty(u32::try_from(source.len()).unwrap()));
        }
        assert_eq!(
            read("-- nothing\n").unwrap_err().render("-- nothing\n"),
            "2:1: the file contains no case\n\n^"
        );
    }

    #[test]
    fn an_unknown_key_is_reported_at_the_word() {
        let source = "case one\nterm λx. x\nexpect λx. x\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::UnknownKey("expect".into()));
        assert_eq!(error.location(source), Location::new(3, 1));
        assert_eq!(
            error.render(source),
            "3:1: unknown key `expect`; expected one of \
             `let`, `case`, `free`, `term`, `normal`, `diverges`, `beyond`\n\
             expect λx. x\n\
             ^^^^^^"
        );
        assert_eq!(error_at("Case one\n"), (ReadErrorKind::UnknownKey("Case".into()), "Case"));
        assert_eq!(error_at("λx. x\n"), (ReadErrorKind::UnknownKey("λx.".into()), "λx."));
    }

    #[test]
    fn a_case_without_a_term_is_reported_at_its_header() {
        let source = "case first\nterm λx. x\nnormal λx. x\n\ncase second\nnormal λx. x\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::MissingTerm);
        assert_eq!(error.render(source), "5:1: this case has no `term`\ncase second\n^^^^^^^^^^^");
        // Also when the file ends, or a definition follows, right after it.
        assert_eq!(error_at("case alone"), (ReadErrorKind::MissingTerm, "case alone"));
        assert_eq!(
            error_at("case alone\nlet I = λx. x\n"),
            (ReadErrorKind::MissingTerm, "case alone")
        );
    }

    #[test]
    fn a_case_without_an_expectation_is_reported_at_its_header() {
        assert_eq!(
            error_at("case undecided -- so far\nterm λx. x\n"),
            (ReadErrorKind::MissingExpectation, "case undecided")
        );
    }

    #[test]
    fn a_case_cannot_expect_both_a_normal_form_and_divergence() {
        let source = "case both\nterm (λx. x x) (λx. x x)\nnormal λx. x\ndiverges\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::ConflictingExpectations);
        assert_eq!(
            error.render(source),
            "4:1: a case cannot have both `normal` and `diverges`\ndiverges\n^^^^^^^^"
        );
        let reversed = "case both\nterm (λx. x x) (λx. x x)\ndiverges\nnormal λx. x\n";
        assert_eq!(error_at(reversed), (ReadErrorKind::ConflictingExpectations, "normal"));
    }

    #[test]
    fn a_duplicate_case_name_is_reported_with_the_line_of_the_first() {
        let source = "\
case same name
term λx. x
normal λx. x

case   same name -- spacing around the name does not matter
term λy. y
normal λy. y
";
        let error = read(source).unwrap_err();
        assert_eq!(
            error.kind,
            ReadErrorKind::DuplicateCase {
                name: "same name".into(),
                first_line: LineNumber::FIRST
            }
        );
        assert_eq!(error.location(source), Location::new(5, 8));
        assert_eq!(error.span.text(source), "same name");
        assert_eq!(error.kind.to_string(), "a case named `same name` already starts on line 1");
    }

    #[test]
    fn a_malformed_term_is_reported_at_its_line_and_column_in_the_file() {
        let source = "\
let I = λx. x

case broken
free a
term I (λy. y z) a
normal a
";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::Syntax(SyntaxErrorKind::UnboundVariable("z".into())));
        assert_eq!(error.location(source), Location::new(5, 15));
        assert_eq!(
            error.render(source),
            "5:15: unbound variable `z`\nterm I (λy. y z) a\n              ^"
        );
    }

    #[test]
    fn a_malformed_term_is_located_on_continuation_lines_too() {
        let source = "case broken\nterm (λx. x)\n       (λy. y\nnormal λx. x\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::Syntax(SyntaxErrorKind::UnclosedParenthesis));
        assert_eq!(error.location(source), Location::new(3, 8));
        assert_eq!(error.render(source), "3:8: this `(` is never closed\n       (λy. y\n       ^");
    }

    #[test]
    fn malformed_normal_forms_and_definitions_are_located_as_well() {
        let in_normal = "case broken\nterm λx. x\nnormal (λx. x) )\n";
        assert_eq!(
            error_at(in_normal),
            (ReadErrorKind::Syntax(SyntaxErrorKind::UnmatchedParenthesis), ")")
        );
        let in_definition = "let K = λx y. z\n";
        assert_eq!(
            error_at(in_definition),
            (ReadErrorKind::Syntax(SyntaxErrorKind::UnboundVariable("z".into())), "z")
        );
        let source = "case empty\nterm\nnormal λx. x\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::Syntax(SyntaxErrorKind::ExpectedTerm));
        assert_eq!(error.location(source), Location::new(2, 5));
    }

    #[test]
    fn a_definition_must_be_closed() {
        // The free variables of a case are not in scope in a definition.
        let source = "case one\nfree a\nterm a\nnormal a\nlet A = a\n";
        assert_eq!(
            error_at(source),
            (ReadErrorKind::Syntax(SyntaxErrorKind::UnboundVariable("a".into())), "a")
        );
    }

    #[test]
    fn a_term_may_only_use_the_free_variables_its_own_case_declares() {
        let source = "case one\nfree a\nterm a\nnormal a\ncase two\nterm λx. a\nnormal λx. a\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::Syntax(SyntaxErrorKind::UnboundVariable("a".into())));
        assert_eq!(error.location(source), Location::new(6, 10));
    }

    #[test]
    fn an_expected_normal_form_must_be_normal() {
        let source = "case lazy author\nterm (λx. x) (λy. y)\nnormal  (λx. x) (λy. y)  \n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::ExpectationNotNormal);
        assert_eq!(error.span.text(source), "(λx. x) (λy. y)");
        // A definition is spliced in before the check.
        let through_definition =
            "let II = (λx. x) (λy. y)\ncase hidden\nterm λz. z\nnormal λz. z II\n";
        assert_eq!(error_at(through_definition), (ReadErrorKind::ExpectationNotNormal, "λz. z II"));
    }

    #[test]
    fn a_normal_term_cannot_be_expected_to_diverge() {
        let source = "case confused\nterm λx. x x\ndiverges\n";
        assert_eq!(error_at(source), (ReadErrorKind::NormalTermCannotDiverge, "λx. x x"));
    }

    #[test]
    fn entries_of_a_case_need_a_case() {
        for key in [Key::Free, Key::Term, Key::Normal, Key::Diverges, Key::Beyond] {
            let source = format!("{key} x\ncase late\nterm λx. x\nnormal λx. x\n");
            let error = read(&source).unwrap_err();
            assert_eq!(error.kind, ReadErrorKind::OutsideCase(key));
            assert_eq!(error.span.text(&source), key.as_str());
        }
        // A definition ends the case above it.
        let source = "case one\nterm λx. x\nnormal λx. x\nlet I = λx. x\nfree a\n";
        assert_eq!(error_at(source), (ReadErrorKind::OutsideCase(Key::Free), "free"));
        // And an unfinished case above a definition is reported as such.
        let source = "case one\nterm λx. x\nlet I = λx. x\nnormal I\n";
        assert_eq!(error_at(source), (ReadErrorKind::MissingExpectation, "case one"));
        assert_eq!(
            ReadErrorKind::OutsideCase(Key::Normal).to_string(),
            "`normal` must follow a `case`"
        );
    }

    #[test]
    fn a_key_may_appear_once_per_case() {
        let duplicated = [
            (Key::Free, "case c\nfree a\nfree b\nterm a\nnormal a\n"),
            (Key::Term, "case c\nterm λx. x\nterm λy. y\nnormal λx. x\n"),
            (Key::Normal, "case c\nnormal λx. x\nnormal λx. x\nterm λx. x\n"),
            (Key::Diverges, "case c\ndiverges\ndiverges\nterm (λx. x x) (λx. x x)\n"),
        ];
        for (key, source) in duplicated {
            let error = read(source).unwrap_err();
            assert_eq!(error.kind, ReadErrorKind::DuplicateKey(key));
            assert_eq!(error.span.text(source), key.as_str());
            assert_eq!(error.location(source), Location::new(3, 1));
        }
    }

    #[test]
    fn names_are_required_where_the_grammar_has_them() {
        assert_eq!(error_at("case\nterm λx. x\n"), (ReadErrorKind::MissingName(Key::Case), ""));
        assert_eq!(
            error_at("case -- only a comment\n"),
            (ReadErrorKind::MissingName(Key::Case), "")
        );
        assert_eq!(
            error_at("case c\nfree\nterm λx. x\nnormal λx. x\n"),
            (ReadErrorKind::MissingName(Key::Free), "")
        );
        assert_eq!(error_at("let = λx. x\n"), (ReadErrorKind::MissingName(Key::Let), ""));
        assert_eq!(error_at("let\n"), (ReadErrorKind::MissingName(Key::Let), ""));
        let source = "case one\nterm λx. x\nnormal λx. x\ncase\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.render(source), "4:5: expected a name after `case`\ncase\n    ^");
    }

    #[test]
    fn a_mark_names_one_known_strategy_once_and_only_where_there_is_a_normal_form() {
        let unknown = "case c\nterm λx. x\nnormal λx. x\nbeyond call-by-name\n";
        assert_eq!(
            error_at(unknown),
            (ReadErrorKind::UnknownStrategy("call-by-name".into()), "call-by-name")
        );
        assert_eq!(
            read(unknown).unwrap_err().render(unknown),
            "4:8: no case can be marked beyond `call-by-name`; \
             expected one of `normal-order`, `applicative-order`\n\
             beyond call-by-name\n       ^^^^^^^^^^^^"
        );
        assert_eq!(
            error_at("case c\nbeyond\nterm λx. x\nnormal λx. x\n"),
            (ReadErrorKind::MissingName(Key::Beyond), "")
        );
        let twice = "case c\nbeyond normal-order\nterm λx. x\nnormal λx. x\nbeyond normal-order\n";
        let error = read(twice).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::DuplicateMark(Mark::BeyondNormalOrder));
        assert_eq!(
            (error.location(twice), error.span.text(twice)),
            (Location::new(5, 8), "normal-order")
        );
        assert_eq!(
            error_at("case c\nbeyond normal-order\nterm (λx. x x) (λx. x x)\ndiverges\n"),
            (ReadErrorKind::MarkedDivergence(Mark::BeyondNormalOrder), "normal-order")
        );
        assert_eq!(
            ReadErrorKind::MarkedDivergence(Mark::BeyondApplicativeOrder).to_string(),
            "`beyond applicative-order` marks a normal form that a strategy does not reach, \
             and this case expects none"
        );
        assert_eq!(
            error_at(
                "case c\nterm λx. x\nnormal λx. x\nbeyond normal-order\n  applicative-order\n"
            ),
            (ReadErrorKind::UnexpectedContinuation, "applicative-order")
        );
    }

    #[test]
    fn names_must_be_variable_names() {
        assert_eq!(error_at("let 2 = λx. x\n"), (ReadErrorKind::InvalidName("2".into()), "2"));
        assert_eq!(
            error_at("let a-b = λx. x\n"),
            (ReadErrorKind::InvalidName("a-b".into()), "a-b")
        );
        assert_eq!(error_at("let λ = λx. x\n"), (ReadErrorKind::InvalidName("λ".into()), "λ"));
        assert_eq!(
            error_at("case c\nfree a (b)\nterm a\nnormal a\n"),
            (ReadErrorKind::InvalidName("(b)".into()), "(b)")
        );
        assert!(read("let x_1' = λx. x\ncase c\nterm x_1'\nnormal x_1'\n").is_ok());
    }

    #[test]
    fn a_definition_needs_an_equals_sign() {
        assert_eq!(error_at("let I λx. x\n"), (ReadErrorKind::ExpectedEquals, ""));
        let source = "let I\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::ExpectedEquals);
        assert_eq!(error.span, Span::empty(5));
    }

    #[test]
    fn a_name_is_defined_once() {
        let source = "let I = λx. x\nlet K = λx y. x\nlet I = λy. y\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::DuplicateDefinition("I".into()));
        assert_eq!(error.location(source), Location::new(3, 5));
    }

    #[test]
    fn a_free_variable_is_declared_once() {
        let source = "case c\nfree a b a\nterm a\nnormal a\n";
        let error = read(source).unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::DuplicateFreeVariable("a".into()));
        assert_eq!(error.location(source), Location::new(2, 10));
    }

    #[test]
    fn diverges_takes_no_value() {
        let source = "case c\nterm (λx. x x) (λx. x x)\ndiverges forever -- and ever\n";
        assert_eq!(error_at(source), (ReadErrorKind::UnexpectedValue(Key::Diverges), "forever"));
        assert!(read("case c\nterm (λx. x x) (λx. x x)\ndiverges -- forever\n").is_ok());
    }

    #[test]
    fn only_terms_continue_on_indented_lines() {
        let after_case = "case a name\n  that goes on\nterm λx. x\nnormal λx. x\n";
        assert_eq!(error_at(after_case), (ReadErrorKind::UnexpectedContinuation, "that goes on"));
        let after_free = "case c\nfree a\n  b\nterm a\nnormal a\n";
        assert_eq!(error_at(after_free), (ReadErrorKind::UnexpectedContinuation, "b"));
        let after_diverges = "case c\nterm (λx. x x) (λx. x x)\ndiverges\n  really\n";
        assert_eq!(error_at(after_diverges), (ReadErrorKind::UnexpectedContinuation, "really"));
        let at_the_start = "  term λx. x\n";
        assert_eq!(error_at(at_the_start), (ReadErrorKind::UnexpectedContinuation, "term λx. x"));
    }

    #[test]
    fn every_error_renders_with_its_line() {
        let sources = [
            "",
            "expect x\n",
            "  stray\n",
            "term x\n",
            "case c\nterm λx. x\nterm λx. x\n",
            "case\n",
            "let 2 = λx. x\n",
            "let I λx. x\n",
            "let I = λx. x\nlet I = λx. x\n",
            "case c\nfree a a\n",
            "case c\nterm λx. x\nnormal λx. x\ncase c\n",
            "case c\n",
            "case c\nterm λx. x\n",
            "case c\nterm λx. x\nnormal λx. x\ndiverges\n",
            "case c\nterm λx. x\ndiverges now\n",
            "case c\nterm λx. y\nnormal λx. x\n",
            "case c\nterm λx. x\nnormal (λx. x) (λx. x)\n",
            "case c\nterm λx. x\ndiverges\n",
            "case c\nterm λx. x\nnormal λx. x\nbeyond nothing\n",
            "case c\nterm λx. x\nnormal λx. x\nbeyond normal-order\nbeyond normal-order\n",
            "case c\nterm (λx. x x) (λx. x x)\ndiverges\nbeyond applicative-order\n",
        ];
        let mut kinds = std::collections::HashSet::new();
        for source in sources {
            let error: ReadError = read(source).unwrap_err();
            let rendered = error.render(source);
            let location = error.location(source);
            assert!(rendered.starts_with(&format!("{location}: {}\n", error.kind)), "{rendered:?}");
            assert!(rendered.ends_with('^'), "{rendered:?}");
            assert!(error.to_string().starts_with(&error.kind.to_string()));
            kinds.insert(std::mem::discriminant(&error.kind));
        }
        assert_eq!(kinds.len(), sources.len(), "each source shows a different kind of error");
    }
}
