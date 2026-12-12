use lambda_syntax::{LineNumber, Span, SyntaxErrorKind};
use lambda_term::{Node, TermId};

use super::{DefinitionFile, Entry, LoadError, LoadErrorKind};
use crate::library::{Library, Origin};

const BOOLEANS: &str = "\
-- Church booleans.

true  = λa b. a
false = λa b. b
not   = λp. p false true           -- a comment after a definition
xor   = λp q.
          p (not q) q              -- an indented line continues the term
";

fn file(text: &str) -> DefinitionFile<'_> {
    DefinitionFile { name: "test.lam", text, family: None }
}

/// Loads `text` into a fresh library and returns the error it causes.
#[track_caller]
fn load_error(text: &str) -> LoadError {
    let mut library = Library::new();
    let error = library.load(&file(text)).expect_err("the file is wrong");
    assert!(library.definitions().is_empty(), "a failed load adds nothing");
    error
}

/// The span of the first occurrence of `needle` in `text`.
#[track_caller]
fn span_of(text: &str, needle: &str) -> Span {
    let start = u32::try_from(text.find(needle).expect("the needle occurs")).unwrap();
    Span::new(start, start + u32::try_from(needle.len()).unwrap())
}

mod reading {
    use super::*;

    #[test]
    fn a_file_is_split_into_named_terms() {
        let entries = file(BOOLEANS).entries().unwrap();
        let names: Vec<&str> = entries.iter().map(|entry| entry.name).collect();
        assert_eq!(names, ["true", "false", "not", "xor"]);
        let lines: Vec<u32> = entries.iter().map(|entry| entry.line.get()).collect();
        assert_eq!(lines, [3, 4, 5, 6]);
        assert_eq!(entries[0].term, " λa b. a");
        assert_eq!(entries[0].name_span, span_of(BOOLEANS, "true"));
        assert_eq!(entries[0].name_span.text(BOOLEANS), "true");
        // The term's text runs to the next definition, comments included.
        assert_eq!(entries[2].term, " λp. p false true           -- a comment after a definition");
        assert!(entries[3].term.starts_with(" λp q.\n"));
        assert!(entries[3].term.ends_with("continues the term"));
        for entry in &entries {
            let offset = entry.term_offset as usize;
            assert_eq!(&BOOLEANS[offset..offset + entry.term.len()], entry.term);
            assert!(!entry.is_internal());
        }
    }

    #[test]
    fn an_empty_file_has_no_definitions() {
        assert_eq!(file("").entries(), Ok(vec![]));
        assert_eq!(file("\n\n  \n").entries(), Ok(vec![]));
        assert_eq!(file("-- only a comment\n   -- and an indented one\n").entries(), Ok(vec![]));
    }

    #[test]
    fn spacing_around_the_equals_sign_is_free() {
        let entries = file("a=λx. x\nb   =   λx. x\nc =\n  λx. x").entries().unwrap();
        let terms: Vec<&str> = entries.iter().map(|entry| entry.term.trim()).collect();
        assert_eq!(terms, ["λx. x", "λx. x", "λx. x"]);
    }

    #[test]
    fn windows_line_endings_are_accepted() {
        let text = "true = λa b. a\r\nnot = λp.\r\n  p (λa b. b) true\r\n";
        let mut library = Library::new();
        let definitions = library.load(&file(text)).unwrap();
        assert_eq!(definitions.len(), 2);
    }

    #[test]
    fn blank_lines_and_comments_do_not_end_a_definition() {
        let text = "\
pair = λa b s.

-- a comment in the first column, in the middle of a term
    s a b
first = λp. p (λa b. a)
";
        let entries = file(text).entries().unwrap();
        assert_eq!(entries.len(), 2);
        let mut library = Library::new();
        library.load(&file(text)).unwrap();
        let expected = library.parse("λa b s. s a b").unwrap();
        assert_eq!(library.lookup("pair"), Some(expected));
    }

    #[test]
    fn names_use_the_alphabet_of_the_named_notation() {
        let entries = file("x' = λa. a\n_under_score1 = λa. a\ngröße = λa. a\n").entries().unwrap();
        let names: Vec<&str> = entries.iter().map(|entry| entry.name).collect();
        assert_eq!(names, ["x'", "_under_score1", "größe"]);
        assert_eq!(
            entries[2].name_span.text("x' = λa. a\n_under_score1 = λa. a\ngröße = λa. a\n"),
            "größe"
        );
    }
}

mod loading {
    use super::*;

    #[test]
    fn definitions_are_added_in_order_with_their_origins() {
        let mut library = Library::new();
        let loaded = library.load(&file(BOOLEANS)).unwrap().to_vec();
        assert_eq!(loaded, library.definitions());
        let names: Vec<&str> = loaded.iter().map(|definition| definition.name.as_str()).collect();
        assert_eq!(names, ["true", "false", "not", "xor"]);
        assert_eq!(
            loaded[3].origin,
            Origin::File { file: "test.lam".into(), line: LineNumber::new(6) }
        );
        let expected = library.parse("λp q. p ((λp. p (λa b. b) (λa b. a)) q) q").unwrap();
        assert_eq!(library.lookup("xor"), Some(expected));
    }

    #[test]
    fn a_definition_points_at_the_nodes_of_those_it_mentions() {
        let mut library = Library::new();
        library.load(&file("identity = λx. x\ntwice = identity identity\n")).unwrap();
        let identity = library.lookup("identity").unwrap();
        let twice = library.lookup("twice").unwrap();
        assert_eq!(library.store().node(twice), Node::App(identity, identity));
    }

    #[test]
    fn a_definition_records_the_definitions_its_text_mentions() {
        let mut library = Library::new();
        library.load(&file(BOOLEANS)).unwrap();
        let text = "_flip = λp q. q p\nnand = λp q. not (p q false) -- not again: not\n\
                    swapped = λnot. _flip not nand false\n";
        library.load(&file(text)).unwrap();
        let flip = library.parse("λp q. q p").unwrap();
        let mentioned = |name: &str| -> Vec<(String, TermId)> {
            let definition = library.definition(name).unwrap();
            definition.mentions.iter().map(|mention| (mention.name.clone(), mention.term)).collect()
        };
        let term = |name: &str| library.lookup(name).unwrap();
        assert_eq!(mentioned("true"), []);
        assert_eq!(mentioned("xor"), [("not".to_owned(), term("not"))]);
        // Each once, in the order of their first mention.
        assert_eq!(
            mentioned("nand"),
            [("not".to_owned(), term("not")), ("false".to_owned(), term("false"))]
        );
        // A bound variable is no mention, and a local name is recorded as
        // it is written, though it is gone now.
        assert_eq!(
            mentioned("swapped"),
            [
                ("_flip".to_owned(), flip),
                ("nand".to_owned(), term("nand")),
                ("false".to_owned(), term("false"))
            ]
        );
    }

    #[test]
    fn a_later_file_builds_on_an_earlier_one() {
        let mut library = Library::new();
        library.load(&file(BOOLEANS)).unwrap();
        let more = DefinitionFile {
            name: "more.lam",
            text: "nand = λp q. not (p q false)\n",
            family: None,
        };
        let loaded = library.load(&more).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(
            loaded[0].origin,
            Origin::File { file: "more.lam".into(), line: LineNumber::new(1) }
        );
        assert_eq!(library.definitions().len(), 5);
    }

    #[test]
    fn a_failed_load_leaves_the_library_as_it_was() {
        let mut library = Library::new();
        library.load(&file(BOOLEANS)).unwrap();
        let before = library.definitions().to_vec();
        let broken = DefinitionFile {
            name: "broken.lam",
            text: "nand = λp q. not (p q false)\nnor = λp q. not (or p q)\n",
            family: None,
        };
        let error = library.load(&broken).unwrap_err();
        assert_eq!(error.kind, LoadErrorKind::UnknownName("or".into()));
        assert_eq!(library.definitions(), before, "nand was not kept either");
        assert_eq!(library.lookup("nand"), None);
        // The name is free again.
        assert!(library.define("nand", "λp q. not (p q false)").is_ok());
    }
}

mod local_definitions {
    use super::*;

    const WITH_HELPER: &str = "\
_flip = λf a b. f b a
true  = λa b. a
false = _flip true
";

    #[test]
    fn a_local_name_serves_the_file_and_then_disappears() {
        let mut library = Library::new();
        let loaded = library.load(&file(WITH_HELPER)).unwrap();
        let names: Vec<&str> = loaded.iter().map(|definition| definition.name.as_str()).collect();
        assert_eq!(names, ["true", "false"]);
        assert_eq!(library.lookup("_flip"), None);
        assert_eq!(library.definitions().len(), 2);
        // The helper's term is part of what it helped to define.
        let expected = library.parse("(λf a b. f b a) true").unwrap();
        assert_eq!(library.lookup("false"), Some(expected));
        assert!(file(WITH_HELPER).entries().unwrap()[0].is_internal());
    }

    #[test]
    fn another_file_can_neither_see_nor_clash_with_a_local_name() {
        let mut library = Library::new();
        library.load(&file(WITH_HELPER)).unwrap();
        let outsider =
            DefinitionFile { name: "outsider.lam", text: "third = _flip\n", family: None };
        let error = library.load(&outsider).unwrap_err();
        assert_eq!(error.kind, LoadErrorKind::UnknownName("_flip".into()));
        let reuse = DefinitionFile {
            name: "reuse.lam",
            text: "_flip = λx. x\nfourth = _flip\n",
            family: None,
        };
        let loaded = library.load(&reuse).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "fourth");
    }

    #[test]
    fn a_local_name_cannot_be_defined_twice_in_one_file() {
        let text = "_helper = λx. x\n_helper = λx y. x\n";
        let error = load_error(text);
        assert_eq!(
            error.kind,
            LoadErrorKind::AlreadyDefined {
                previous: Origin::File { file: "test.lam".into(), line: LineNumber::new(1) }
            }
        );
    }
}

mod families {
    use super::*;

    fn member<'text>(name: &'text str, text: &'text str) -> DefinitionFile<'text> {
        DefinitionFile { name, text, family: Some("bits") }
    }

    const CONSTRUCTORS: &str =
        "_zero_bit = λr e z o. z r\n_one_bit = λr e z o. o r\nend = λe z o. e\n";

    #[test]
    fn an_internal_name_is_shared_with_the_later_files_of_its_family() {
        let mut library = Library::new();
        let loaded = library.load(&member("bits/constructors.lam", CONSTRUCTORS)).unwrap();
        assert_eq!(loaded.len(), 1, "only `end` is a definition of the library");
        library.load(&member("bits/numbers.lam", "two = _zero_bit (_one_bit end)\n")).unwrap();
        let expected = library.parse("(λr e z o. z r) ((λr e z o. o r) end)").unwrap();
        assert_eq!(library.lookup("two"), Some(expected));
        let names: Vec<&str> =
            library.definitions().iter().map(|definition| definition.name.as_str()).collect();
        assert_eq!(names, ["end", "two"]);
    }

    #[test]
    fn an_internal_name_is_reached_through_its_family_and_in_no_other_way() {
        let mut library = Library::new();
        library.load(&member("bits/constructors.lam", CONSTRUCTORS)).unwrap();
        let zero_bit = library.parse("λr e z o. z r").unwrap();
        assert_eq!(library.lookup_internal("bits", "_zero_bit"), Some(zero_bit));
        assert_eq!(library.lookup_internal("bits", "_no_such_bit"), None);
        assert_eq!(library.lookup_internal("bytes", "_zero_bit"), None);
        assert_eq!(library.lookup_internal("bits", "end"), None, "`end` is not internal");
        assert_eq!(library.lookup("_zero_bit"), None);
        assert!(library.definition("_zero_bit").is_none());
        assert!(library.parse("_zero_bit").is_err());
        assert!(library.define("uses_it", "_zero_bit").is_err());
    }

    #[test]
    fn a_file_of_another_family_or_of_none_does_not_see_an_internal_name() {
        let mut library = Library::new();
        library.load(&member("bits/constructors.lam", CONSTRUCTORS)).unwrap();
        for family in [None, Some("bytes")] {
            let stranger =
                DefinitionFile { name: "stranger.lam", text: "four = _zero_bit end\n", family };
            let error = library.load(&stranger).unwrap_err();
            assert_eq!(error.kind, LoadErrorKind::UnknownName("_zero_bit".into()), "{family:?}");
        }
        // Each may use the name for something of its own.
        for family in [None, Some("bytes")] {
            let own = DefinitionFile { name: "own.lam", text: "_zero_bit = λx. x\n", family };
            assert!(library.load(&own).is_ok(), "{family:?}");
        }
        let zero_bit = library.parse("λr e z o. z r").unwrap();
        assert_eq!(library.lookup_internal("bits", "_zero_bit"), Some(zero_bit));
        let identity = library.parse("λx. x").unwrap();
        assert_eq!(library.lookup_internal("bytes", "_zero_bit"), Some(identity));
    }

    #[test]
    fn an_internal_name_is_defined_once_in_its_family() {
        let mut library = Library::new();
        library.load(&member("bits/constructors.lam", CONSTRUCTORS)).unwrap();
        let text = "three = _one_bit (_one_bit end)\n_one_bit = λx. x\n";
        let error = library.load(&member("bits/again.lam", text)).unwrap_err();
        assert_eq!(error.definition.as_deref(), Some("_one_bit"));
        assert_eq!(
            error.kind,
            LoadErrorKind::AlreadyDefined {
                previous: Origin::File {
                    file: "bits/constructors.lam".into(),
                    line: LineNumber::new(2)
                }
            }
        );
        assert_eq!(library.lookup("three"), None, "the file left nothing behind");
    }

    #[test]
    fn a_failed_load_takes_its_internal_names_back() {
        let mut library = Library::new();
        let broken = "_half = λx. x\nwhole = _half _half\nbroken = unknown\n";
        let error = library.load(&member("bits/broken.lam", broken)).unwrap_err();
        assert_eq!(error.kind, LoadErrorKind::UnknownName("unknown".into()));
        assert_eq!(library.lookup_internal("bits", "_half"), None);
        assert!(library.definitions().is_empty());
        // The repaired file loads, and may give the name another meaning.
        let repaired = "_half = λx y. x\nwhole = _half _half\n";
        library.load(&member("bits/broken.lam", repaired)).unwrap();
        let half = library.parse("λx y. x").unwrap();
        assert_eq!(library.lookup_internal("bits", "_half"), Some(half));
    }

    #[test]
    fn a_definition_may_not_mention_an_internal_name_of_its_family_before_it_exists() {
        let mut library = Library::new();
        let text = "early = _late\n_late = λx. x\n";
        let error = library.load(&member("bits/order.lam", text)).unwrap_err();
        assert_eq!(
            error.kind,
            LoadErrorKind::DefinedLater { name: "_late".into(), line: LineNumber::new(2) }
        );
    }
}

mod rejected {
    use super::*;

    #[test]
    fn an_unknown_name_is_reported_where_it_stands() {
        let text = "true = λa b. a\nnot = λp. p fals true\n";
        let error = load_error(text);
        assert_eq!(
            error,
            LoadError {
                file: "test.lam".into(),
                definition: Some("not".into()),
                kind: LoadErrorKind::UnknownName("fals".into()),
                span: span_of(text, "fals"),
            }
        );
        assert_eq!(
            error.render(text),
            "test.lam:2:13: in the definition of `not`: `fals` is neither bound by a lambda nor \
             defined, so the term is not closed\n\
             not = λp. p fals true\n            ^^^^"
        );
        assert_eq!(
            error.to_string(),
            "test.lam: in the definition of `not`: `fals` is neither bound by a lambda nor \
             defined, so the term is not closed at bytes 29..33"
        );
    }

    #[test]
    fn a_definition_must_be_closed() {
        // A free variable is an unknown name: there is no other way to
        // write one.
        let text = "constant = λx. y\n";
        let error = load_error(text);
        assert_eq!(error.kind, LoadErrorKind::UnknownName("y".into()));
        assert_eq!(error.definition.as_deref(), Some("constant"));
        assert_eq!(error.span, span_of(text, "y"));
        assert!(error.kind.to_string().ends_with("so the term is not closed"));
    }

    #[test]
    fn a_name_cannot_be_defined_twice_in_a_file() {
        let text = "true = λa b. a\nfalse = λa b. b\ntrue = λa b. b\n";
        let error = load_error(text);
        assert_eq!(
            error,
            LoadError {
                file: "test.lam".into(),
                definition: Some("true".into()),
                kind: LoadErrorKind::AlreadyDefined {
                    previous: Origin::File { file: "test.lam".into(), line: LineNumber::new(1) }
                },
                span: Span::new(33, 37),
            }
        );
        assert_eq!(
            error.render(text),
            "test.lam:3:1: in the definition of `true`: the name is already defined (in \
             test.lam:1)\ntrue = λa b. b\n^^^^"
        );
    }

    #[test]
    fn a_name_cannot_be_redefined_by_a_later_file_or_after_a_direct_definition() {
        let mut library = Library::new();
        library.load(&file(BOOLEANS)).unwrap();
        library.define("nand", "λp q. not (p q false)").unwrap();
        let again = DefinitionFile { name: "again.lam", text: "\nnot = λp. p\n", family: None };
        let error = library.load(&again).unwrap_err();
        assert_eq!(
            error.kind,
            LoadErrorKind::AlreadyDefined {
                previous: Origin::File { file: "test.lam".into(), line: LineNumber::new(5) }
            }
        );
        assert_eq!(error.file, "again.lam");
        assert_eq!(error.span, Span::new(1, 4));
        let direct = DefinitionFile { name: "direct.lam", text: "nand = λp. p\n", family: None };
        let error = library.load(&direct).unwrap_err();
        assert_eq!(error.kind, LoadErrorKind::AlreadyDefined { previous: Origin::Direct });
        assert_eq!(
            error.render(direct.text),
            "direct.lam:1:1: in the definition of `nand`: the name is already defined (in a \
             direct definition)\nnand = λp. p\n^^^^"
        );
    }

    #[test]
    fn a_definition_cannot_mention_a_later_one() {
        let text = "not = λp. p false true\n\ntrue = λa b. a\nfalse = λa b. b\n";
        let error = load_error(text);
        assert_eq!(
            error,
            LoadError {
                file: "test.lam".into(),
                definition: Some("not".into()),
                kind: LoadErrorKind::DefinedLater {
                    name: "false".into(),
                    line: LineNumber::new(4)
                },
                span: span_of(text, "false"),
            }
        );
        assert_eq!(
            error.render(text),
            "test.lam:1:13: in the definition of `not`: `false` is only defined later, on line \
             4; definitions are read in order\nnot = λp. p false true\n            ^^^^^"
        );
    }

    #[test]
    fn a_definition_cannot_mention_itself() {
        let text = "true = λa b. a\nforever = λx. forever x\n";
        let error = load_error(text);
        assert_eq!(error.kind, LoadErrorKind::DefinedByItself);
        assert_eq!(error.definition.as_deref(), Some("forever"));
        let mention = u32::try_from(text.rfind("forever").unwrap()).unwrap();
        assert_eq!(error.span, Span::new(mention, mention + 7));
        assert!(error.render(text).contains("use a fixed-point combinator for recursion"));
    }

    #[test]
    fn a_malformed_term_is_reported_at_its_place_in_the_file() {
        let text = "\
true = λa b. a
choose = λp x y.
    p (x
      y
false = λa b. b
";
        let error = load_error(text);
        assert_eq!(
            error,
            LoadError {
                file: "test.lam".into(),
                definition: Some("choose".into()),
                kind: LoadErrorKind::MalformedTerm(SyntaxErrorKind::UnclosedParenthesis),
                span: span_of(text, "("),
            }
        );
        assert_eq!(
            error.render(text),
            "test.lam:3:7: in the definition of `choose`: this `(` is never closed\n    p (x\n      ^"
        );

        let stray = load_error("apply = λf x. f + x\n");
        assert_eq!(
            stray.kind,
            LoadErrorKind::MalformedTerm(SyntaxErrorKind::UnexpectedCharacter('+'))
        );
        assert_eq!(stray.span, Span::new(17, 18));
        let lambda = load_error("apply = λ. x\n");
        assert_eq!(lambda.kind, LoadErrorKind::MalformedTerm(SyntaxErrorKind::ExpectedBinder));
    }

    #[test]
    fn a_definition_needs_a_term() {
        let text = "true = λa b. a\nempty =\nfalse = λa b. b\n";
        let error = load_error(text);
        assert_eq!(error.kind, LoadErrorKind::MalformedTerm(SyntaxErrorKind::ExpectedTerm));
        assert_eq!(error.definition.as_deref(), Some("empty"));
        assert_eq!(
            error.render(text),
            "test.lam:2:8: in the definition of `empty`: expected a term\nempty =\n       ^"
        );
        let commented = load_error("empty = -- nothing yet\n");
        assert_eq!(commented.kind, LoadErrorKind::MalformedTerm(SyntaxErrorKind::ExpectedTerm));
    }

    #[test]
    fn a_name_must_be_followed_by_an_equals_sign() {
        let text = "true = λa b. a\nfalse λa b. b\n";
        let error = load_error(text);
        assert_eq!(
            error,
            LoadError {
                file: "test.lam".into(),
                definition: Some("false".into()),
                kind: LoadErrorKind::MissingEquals,
                // The lambda that stands where the equals sign should.
                span: Span::new(span_of(text, "λa b. b").start, span_of(text, "a b. b").start),
            }
        );
        assert_eq!(
            error.render(text),
            "test.lam:2:7: in the definition of `false`: expected `=` after the name\n\
             false λa b. b\n      ^"
        );
        // A name alone on its line: the equals sign is missing at its end.
        let alone = load_error("true\n");
        assert_eq!(alone.kind, LoadErrorKind::MissingEquals);
        assert_eq!(alone.span, Span::empty(4));
        assert_eq!(
            alone.render("true\n"),
            "test.lam:1:5: in the definition of `true`: expected `=` after the name\ntrue\n    ^"
        );
    }

    #[test]
    fn a_continuation_line_that_is_not_indented_is_caught() {
        // The second line was meant to continue the first.
        let text = "xor = λp q.\np (q false true) q\n";
        let error = load_error(text);
        assert_eq!(error.kind, LoadErrorKind::MissingEquals);
        assert_eq!(error.definition.as_deref(), Some("p"));
        assert_eq!(error.span, span_of(text, "("));
    }

    #[test]
    fn a_line_in_the_first_column_must_start_with_a_name() {
        for (text, width) in
            [("λx. x\n", 2), ("(a) = λx. x\n", 1), ("1st = λx. x\n", 1), ("= λx. x", 1)]
        {
            let error = load_error(text);
            assert_eq!(
                error,
                LoadError {
                    file: "test.lam".into(),
                    definition: None,
                    kind: LoadErrorKind::ExpectedName,
                    span: Span::new(0, width),
                },
                "{text:?}"
            );
        }
        let error = load_error("true = λa b. a\n(true)\n");
        assert_eq!(
            error.render("true = λa b. a\n(true)\n"),
            "test.lam:2:1: expected `name = term`; a line that continues a term must be \
             indented\n(true)\n^"
        );
    }

    #[test]
    fn an_indented_line_needs_a_definition_to_continue() {
        let text = "-- a comment\n   λx. x\ntrue = λa b. a\n";
        let error = load_error(text);
        assert_eq!(
            error,
            LoadError {
                file: "test.lam".into(),
                definition: None,
                kind: LoadErrorKind::UnexpectedIndentation,
                span: Span::new(16, 22),
            }
        );
        assert_eq!(
            error.render(text),
            "test.lam:2:4: an indented line continues a definition, but none is open\n   λx. x\n   ^^^^^"
        );
    }

    #[test]
    fn every_kind_of_error_has_its_own_message() {
        let kinds = [
            LoadErrorKind::ExpectedName,
            LoadErrorKind::MissingEquals,
            LoadErrorKind::UnexpectedIndentation,
            LoadErrorKind::AlreadyDefined { previous: Origin::Direct },
            LoadErrorKind::DefinedLater { name: "later".into(), line: LineNumber::new(9) },
            LoadErrorKind::DefinedByItself,
            LoadErrorKind::UnknownName("unknown".into()),
            LoadErrorKind::MalformedTerm(SyntaxErrorKind::ExpectedTerm),
            LoadErrorKind::SourceTooLarge,
            LoadErrorKind::NotDefined { name: "missing".into() },
        ];
        let messages: std::collections::HashSet<String> =
            kinds.iter().map(ToString::to_string).collect();
        assert_eq!(messages.len(), kinds.len());
        let outside = LoadError {
            file: "f.lam".into(),
            definition: None,
            kind: LoadErrorKind::SourceTooLarge,
            span: Span::empty(0),
        };
        assert_eq!(outside.to_string(), "f.lam: the file exceeds 4 GiB at bytes 0..0");
    }

    #[test]
    fn entries_alone_report_the_problems_of_the_line_structure() {
        let unparsed: Result<Vec<Entry<'_>>, LoadError> = file("true λa b. a").entries();
        assert_eq!(unparsed.unwrap_err().kind, LoadErrorKind::MissingEquals);
        // Problems inside a term are not found before the term is parsed.
        assert_eq!(file("broken = (((").entries().map(|entries| entries.len()), Ok(1));
    }
}
