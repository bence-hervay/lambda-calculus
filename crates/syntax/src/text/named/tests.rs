use std::collections::HashMap;

use lambda_term::testing::{abs, app, var};
use lambda_term::{TermId, TermStore, TermTree};

use super::{NoDefinitions, ParseOptions, PrintOptions, parse, parse_with, print, print_with};
use crate::{LambdaSymbol, Span, SyntaxError, SyntaxErrorKind};

fn parse_tree(source: &str) -> Result<TermTree, SyntaxError> {
    let mut store = TermStore::new();
    parse(source, &mut store).map(|term| store.extract_tree(term))
}

fn parse_open(source: &str, free_variables: &[&str]) -> Result<TermTree, SyntaxError> {
    let mut store = TermStore::new();
    let options = ParseOptions { free_variables, definitions: &NoDefinitions };
    parse_with(source, &mut store, options).map(|term| store.extract_tree(term))
}

fn print_tree(tree: &TermTree) -> String {
    let mut store = TermStore::new();
    let term = store.insert_tree(tree);
    print(&store, term)
}

fn error(kind: SyntaxErrorKind, start: u32, end: u32) -> SyntaxError {
    SyntaxError { kind, span: Span::new(start, end) }
}

mod parsing {
    use super::*;

    #[test]
    fn variables_resolve_to_the_distance_from_their_binder() {
        assert_eq!(parse_tree("λx. x"), Ok(abs(var(0))));
        assert_eq!(parse_tree("λx. λy. x"), Ok(abs(abs(var(1)))));
        assert_eq!(parse_tree("λx. λy. y"), Ok(abs(abs(var(0)))));
    }

    #[test]
    fn several_binders_abbreviate_nested_lambdas() {
        assert_eq!(parse_tree("λx y z. x z (y z)"), parse_tree("λx. λy. λz. x z (y z)"));
        assert_eq!(
            parse_tree("λx y z. x z (y z)"),
            Ok(abs(abs(abs(app(app(var(2), var(0)), app(var(1), var(0)))))))
        );
    }

    #[test]
    fn application_associates_to_the_left() {
        let expected = abs(abs(abs(app(app(var(2), var(1)), var(0)))));
        assert_eq!(parse_tree("λa b c. a b c"), Ok(expected.clone()));
        assert_eq!(parse_tree("λa b c. (a b) c"), Ok(expected));
        assert_ne!(parse_tree("λa b c. a (b c)"), parse_tree("λa b c. a b c"));
    }

    #[test]
    fn an_abstraction_extends_as_far_right_as_possible() {
        assert_eq!(parse_tree("λx. x x"), Ok(abs(app(var(0), var(0)))));
        assert_eq!(parse_tree("λf. f λx. x f"), Ok(abs(app(var(0), abs(app(var(0), var(1)))))));
        assert_eq!(
            parse_tree("λf. (λx. x) f"),
            Ok(abs(app(abs(var(0)), var(0)))),
            "parentheses end the abstraction early"
        );
    }

    #[test]
    fn an_inner_binder_shadows_an_outer_one_of_the_same_name() {
        assert_eq!(parse_tree("λx. λx. x"), Ok(abs(abs(var(0)))));
        assert_eq!(parse_tree("λx. (λx. x) x"), Ok(abs(app(abs(var(0)), var(0)))));
        assert_eq!(parse_tree("λx x. x"), Ok(abs(abs(var(0)))));
    }

    #[test]
    fn both_lambda_symbols_and_free_layout_are_accepted() {
        let expected = parse_tree("λf x. f (f x)");
        assert_eq!(parse_tree("\\f x. f (f x)"), expected);
        assert_eq!(parse_tree("\\f.\\x.f(f x)"), expected);
        assert_eq!(parse_tree("  λ f\n\tx .\n f ( f x )  "), expected);
        assert_eq!(parse_tree("λf x. -- a numeral\n f (f x) -- two"), expected);
        assert_eq!(parse_tree("((λf x. ((f) ((f x)))))"), expected);
    }

    #[test]
    fn names_may_contain_digits_underscores_and_primes() {
        assert_eq!(parse_tree("λx1 x_2 x'. x1 x_2 x'"), parse_tree("λa b c. a b c"));
        assert_eq!(parse_tree("λ_ längd. längd"), parse_tree("λa b. b"));
    }

    #[test]
    fn declared_free_variables_are_numbered_from_the_outside_in() {
        assert_eq!(parse_open("f x", &["f", "x"]), Ok(app(var(1), var(0))));
        assert_eq!(parse_open("λy. f y x", &["f", "x"]), Ok(abs(app(app(var(2), var(0)), var(1)))));
        assert_eq!(parse_open("λf. f", &["f"]), Ok(abs(var(0))), "a binder shadows a free name");
    }

    #[test]
    fn definitions_are_spliced_in_unless_shadowed() {
        let mut store = TermStore::new();
        let identity = parse("λx. x", &mut store).unwrap();
        let definitions: HashMap<&str, TermId> = HashMap::from([("id", identity)]);
        let options = ParseOptions { free_variables: &["free"], definitions: &definitions };

        let applied = parse_with("λy. id y", &mut store, options).unwrap();
        assert_eq!(store.extract_tree(applied), abs(app(abs(var(0)), var(0))));

        let shadowed = parse_with("λid. id", &mut store, options).unwrap();
        assert_eq!(store.extract_tree(shadowed), abs(var(0)));

        let owned: HashMap<String, TermId> =
            HashMap::from([("free".to_owned(), identity), ("id".to_owned(), identity)]);
        let options = ParseOptions { free_variables: &["free"], definitions: &owned };
        let free_wins = parse_with("free", &mut store, options).unwrap();
        assert_eq!(store.extract_tree(free_wins), var(0));
        assert_eq!(parse_with("λy. id y", &mut store, options), Ok(applied));
    }

    #[test]
    fn a_definition_with_free_variables_cannot_be_referenced() {
        let mut store = TermStore::new();
        let open = store.insert_tree(&var(0));
        let definitions: HashMap<&str, TermId> = HashMap::from([("open", open)]);
        let options = ParseOptions { free_variables: &[], definitions: &definitions };
        assert_eq!(
            parse_with("λx. open", &mut store, options),
            Err(error(SyntaxErrorKind::DefinitionNotClosed("open".into()), 5, 9))
        );
    }
}

mod rejecting {
    use super::*;
    use SyntaxErrorKind::{
        ExpectedBinder, ExpectedDot, ExpectedTerm, MalformedNumber, UnboundVariable,
        UnclosedParenthesis, UnexpectedCharacter, UnexpectedDot, UnexpectedNumber,
        UnmatchedParenthesis,
    };

    #[test]
    fn malformed_input_is_reported_with_its_position() {
        let cases: &[(&str, SyntaxError)] = &[
            ("", error(ExpectedTerm, 0, 0)),
            ("   ", error(ExpectedTerm, 3, 3)),
            ("-- only a comment", error(ExpectedTerm, 17, 17)),
            ("()", error(ExpectedTerm, 1, 2)),
            ("λx.", error(ExpectedTerm, 4, 4)),
            ("λx. )", error(ExpectedTerm, 5, 6)),
            ("(λx.)", error(ExpectedTerm, 5, 6)),
            ("λx. x ()", error(ExpectedTerm, 8, 9)),
            ("(", error(UnclosedParenthesis, 0, 1)),
            ("λx. (x", error(UnclosedParenthesis, 5, 6)),
            ("λx. (x (x)", error(UnclosedParenthesis, 5, 6)),
            (")", error(UnmatchedParenthesis, 0, 1)),
            ("λx. x)", error(UnmatchedParenthesis, 6, 7)),
            ("λx. (x))", error(UnmatchedParenthesis, 8, 9)),
            ("λ", error(ExpectedBinder, 2, 2)),
            ("λ. x", error(ExpectedBinder, 2, 3)),
            ("λ λx. x", error(ExpectedBinder, 3, 5)),
            ("λ(x). x", error(ExpectedBinder, 2, 3)),
            ("λ1. x", error(ExpectedBinder, 2, 3)),
            ("λx", error(ExpectedDot, 3, 3)),
            ("λx y (z)", error(ExpectedDot, 6, 7)),
            ("λx λy. x", error(ExpectedDot, 4, 6)),
            ("λx. x . x", error(UnexpectedDot, 7, 8)),
            (". x", error(UnexpectedDot, 0, 1)),
            ("x", error(UnboundVariable("x".into()), 0, 1)),
            ("λx. y", error(UnboundVariable("y".into()), 5, 6)),
            ("(λx. x) x", error(UnboundVariable("x".into()), 9, 10)),
            ("λx. 1", error(UnexpectedNumber, 5, 6)),
            ("λx. x 12ab", error(MalformedNumber, 7, 11)),
            ("λx. x $", error(UnexpectedCharacter('$'), 7, 8)),
            ("λx. x → x", error(UnexpectedCharacter('→'), 7, 10)),
            ("λx, y. x", error(UnexpectedCharacter(','), 3, 4)),
        ];
        for (source, expected) in cases {
            assert_eq!(parse_tree(source).as_ref(), Err(expected), "source: {source:?}");
        }
    }

    #[test]
    fn a_failed_parse_explains_itself() {
        let source = "λf. f (λx. x y)";
        let error = parse_tree(source).unwrap_err();
        assert_eq!(
            error.render(source),
            "1:14: unbound variable `y`\nλf. f (λx. x y)\n             ^"
        );
    }
}

mod printing {
    use super::*;

    #[test]
    fn binders_are_named_by_nesting_depth() {
        assert_eq!(print_tree(&abs(var(0))), "λa. a");
        assert_eq!(print_tree(&abs(abs(var(1)))), "λa b. a");
        let s = abs(abs(abs(app(app(var(2), var(0)), app(var(1), var(0))))));
        assert_eq!(print_tree(&s), "λa b c. a c (b c)");
    }

    #[test]
    fn parentheses_appear_only_where_the_grammar_needs_them() {
        // Applications nest to the left without parentheses, to the right with.
        let left = abs(abs(abs(app(app(var(2), var(1)), var(0)))));
        let right = abs(abs(abs(app(var(2), app(var(1), var(0))))));
        assert_eq!(print_tree(&left), "λa b c. a b c");
        assert_eq!(print_tree(&right), "λa b c. a (b c)");

        // An abstraction is parenthesised as a function and as an argument.
        let identity = abs(var(0));
        assert_eq!(print_tree(&app(identity.clone(), identity.clone())), "(λa. a) (λa. a)");
        assert_eq!(print_tree(&abs(app(var(0), identity))), "λa. a (λb. b)");
    }

    #[test]
    fn sibling_binders_reuse_names_and_nested_ones_do_not() {
        let omega_half = abs(app(var(0), var(0)));
        assert_eq!(print_tree(&app(omega_half.clone(), omega_half)), "(λa. a a) (λa. a a)");
        assert_eq!(print_tree(&abs(app(abs(var(1)), abs(var(0))))), "λa. (λb. a) (λb. b)");
    }

    #[test]
    fn the_lambda_symbol_is_configurable() {
        let mut store = TermStore::new();
        let term = store.insert_tree(&abs(abs(var(1))));
        let options = PrintOptions { free_variables: &[], lambda: LambdaSymbol::Backslash };
        assert_eq!(print_with(&store, term, options), "\\a b. a");
    }

    #[test]
    fn free_variables_use_the_given_names() {
        let mut store = TermStore::new();
        let term = store.insert_tree(&abs(app(app(var(2), var(0)), var(1))));
        let options = PrintOptions { free_variables: &["f", "x"], ..PrintOptions::default() };
        assert_eq!(print_with(&store, term, options), "λa. f a x");
    }

    #[test]
    fn generated_names_avoid_the_given_ones() {
        let mut store = TermStore::new();
        let term = store.insert_tree(&abs(abs(app(app(var(3), var(2)), app(var(1), var(0))))));
        let options = PrintOptions { free_variables: &["b", "a"], ..PrintOptions::default() };
        assert_eq!(print_with(&store, term, options), "λc d. b a (c d)");
    }

    #[test]
    fn binders_are_named_after_every_free_variable_in_scope() {
        // Nine free variables, of which only the outermost occurs.
        let mut store = TermStore::new();
        let term = store.insert_tree(&abs(var(9)));
        assert_eq!(print(&store, term), "λj. a");
        let names: Vec<String> = (0..9).map(crate::named::default_name).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(parse_open("λj. a", &names), Ok(abs(var(9))));
    }

    #[test]
    fn unnamed_free_variables_get_generated_names_outside_the_given_ones() {
        let mut store = TermStore::new();
        // Three free variables, only the innermost of which has a name.
        let term = store.insert_tree(&app(app(var(2), var(1)), var(0)));
        let options = PrintOptions { free_variables: &["x"], ..PrintOptions::default() };
        assert_eq!(print_with(&store, term, options), "a b x");
        assert_eq!(print(&store, term), "a b c");

        let reparsed = parse_open("a b c", &["a", "b", "c"]).unwrap();
        assert_eq!(store.insert_tree(&reparsed), term);
    }
}

mod describing {
    use super::*;

    #[test]
    fn options_describe_themselves_when_debugged() {
        let print = PrintOptions { free_variables: &["f", "x"], lambda: LambdaSymbol::Backslash };
        assert_eq!(
            format!("{print:?}"),
            "PrintOptions { free_variables: [\"f\", \"x\"], lambda: Backslash }"
        );
        // A source of definitions need not be printable, so it is left out.
        let definitions: HashMap<&str, TermId> = HashMap::new();
        let parse = ParseOptions { free_variables: &["x"], definitions: &definitions };
        assert_eq!(format!("{parse:?}"), "ParseOptions { free_variables: [\"x\"], .. }");
        assert_eq!(
            format!("{:?}", ParseOptions::default()),
            "ParseOptions { free_variables: [], .. }"
        );
    }
}
