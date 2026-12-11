use proptest::prelude::*;

use super::{EntriesError, EntriesErrorKind, Entry, Fragment, entries, split};
use crate::source::{LineNumber, Span};

/// The head, the body and the whole of every entry, as text.
fn texts(source: &str) -> Vec<(&str, &str, &str)> {
    entries(source)
        .expect("the layout is fine")
        .iter()
        .map(|entry| (entry.head().text, entry.body().text, entry.whole().text))
        .collect()
}

fn lines(source: &str) -> Vec<u32> {
    entries(source).expect("the layout is fine").iter().map(|entry| entry.line().get()).collect()
}

/// The span of the first occurrence of `needle` in `source`.
#[track_caller]
fn span_of(source: &str, needle: &str) -> Span {
    let start = u32::try_from(source.find(needle).expect("the needle occurs")).unwrap();
    Span::new(start, start + u32::try_from(needle.len()).unwrap())
}

mod splitting {
    use super::*;

    #[test]
    fn a_line_in_the_first_column_begins_an_entry() {
        let source = "true = λa b. a\nfalse = λa b. b\ndiverges\n";
        assert_eq!(
            texts(source),
            [
                ("true = λa b. a", "", "true = λa b. a"),
                ("false = λa b. b", "", "false = λa b. b"),
                ("diverges", "", "diverges"),
            ]
        );
        assert_eq!(lines(source), [1, 2, 3]);
    }

    #[test]
    fn indented_lines_continue_the_entry_above() {
        let source = "term f\n  a\n\tb\nnormal c";
        assert_eq!(
            texts(source),
            [("term f", "a\n\tb", "term f\n  a\n\tb"), ("normal c", "", "normal c")]
        );
        assert_eq!(lines(source), [1, 4]);
    }

    #[test]
    fn every_piece_knows_where_it_stands() {
        let source = "-- title\nxor = λp q.\n    p (not q)\n      q\nlast = λx. x";
        let entries = entries(source).unwrap();
        let xor = entries[0];
        assert_eq!(xor.head().span(), span_of(source, "xor = λp q."));
        assert_eq!(xor.body().span(), span_of(source, "p (not q)\n      q"));
        assert_eq!(xor.whole().span(), span_of(source, "xor = λp q.\n    p (not q)\n      q"));
        assert_eq!(xor.line(), LineNumber::new(2).unwrap());
        // An entry that nothing continues has an empty body at its end.
        let last = entries[1];
        assert_eq!(
            last.body(),
            Fragment { text: "", offset: u32::try_from(source.len()).unwrap() }
        );
        assert_eq!(last.body().span(), last.head().end());
        assert_eq!(last.whole(), last.head());
        assert_eq!(last.line().get(), 5);
    }

    #[test]
    fn blank_lines_and_comment_lines_belong_to_no_entry_and_end_none() {
        let source = "\
-- title

term f

  -- about a
-- in the first column, too
  a
-- trailing

next
  -- an indented comment continues nothing
";
        assert_eq!(
            texts(source),
            [
                ("term f", "a", "term f\n\n  -- about a\n-- in the first column, too\n  a"),
                ("next", "", "next"),
            ]
        );
        assert_eq!(lines(source), [3, 10]);
    }

    #[test]
    fn a_text_without_entries_is_fine() {
        for source in ["", "\n\n", "   \n\t\n", "-- only a comment", "  -- an indented comment\n"] {
            assert_eq!(entries(source), Ok(vec![]), "{source:?}");
        }
    }

    #[test]
    fn a_comment_after_text_stays_in_its_line() {
        let source = "not = λp. p   -- flips\n   x -- applied\nkey-- directly\n";
        assert_eq!(
            texts(source),
            [
                (
                    "not = λp. p   -- flips",
                    "x -- applied",
                    "not = λp. p   -- flips\n   x -- applied"
                ),
                ("key-- directly", "", "key-- directly"),
            ]
        );
    }

    #[test]
    fn white_space_at_the_end_of_a_line_is_kept_and_line_endings_are_not() {
        assert_eq!(texts("a  \n  b \t\nc\t"), [("a  ", "b \t", "a  \n  b \t"), ("c\t", "", "c\t")]);
    }

    #[test]
    fn windows_line_endings_are_not_part_of_any_piece() {
        let source = "case one\r\nterm x\r\n  y\r\n\r\n  z\r\nlast\r\r\n";
        assert_eq!(
            texts(source),
            [
                ("case one", "", "case one"),
                ("term x", "y\r\n\r\n  z", "term x\r\n  y\r\n\r\n  z"),
                ("last", "", "last"),
            ]
        );
        assert_eq!(lines(source), [1, 2, 6]);
        // A carriage return that ends the text is a line ending as well, and
        // one inside a line is white space like any other.
        assert_eq!(texts("a\r"), [("a", "", "a")]);
        assert_eq!(texts("a\rb\n\rc\n"), [("a\rb", "c", "a\rb\n\rc")]);
    }

    #[test]
    fn any_white_space_indents() {
        // A tab, a no-break space and an ideographic space.
        for indentation in ["\t", "\u{a0}", "\u{3000}", " \t "] {
            let source = format!("head\n{indentation}more\n");
            let entries = entries(&source).unwrap();
            assert_eq!(entries.len(), 1, "{indentation:?}");
            assert_eq!(entries[0].body().text, "more");
            assert_eq!(entries[0].body().span().text(&source), "more");
        }
    }

    #[test]
    fn what_starts_an_entry_is_not_judged() {
        // Names, keys, symbols: the layout does not care.
        let source = "λx. x\n= 1\n(a)\n- b\n";
        assert_eq!(
            texts(source).iter().map(|(head, _, _)| *head).collect::<Vec<_>>(),
            ["λx. x", "= 1", "(a)", "- b"]
        );
    }

    #[test]
    fn many_entries_with_many_lines_need_no_stack() {
        let test = || {
            let mut source = String::new();
            for entry in 0..50_000 {
                source.push_str(&format!("name{entry} = λx.\n    x\n\n    -- and\n    x\n"));
            }
            let entries = entries(&source).unwrap();
            assert_eq!(entries.len(), 50_000);
            let last = entries[49_999];
            assert_eq!(last.head().text, "name49999 = λx.");
            assert_eq!(last.body().text, "x\n\n    -- and\n    x");
            assert_eq!(last.line().get(), 49_999 * 5 + 1);
            assert_eq!(last.whole().span().text(&source), last.whole().text);
        };
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(test)
            .expect("thread spawns")
            .join()
            .expect("the test passes on a small stack");
    }
}

mod rejecting {
    use super::*;

    #[test]
    fn an_indented_line_before_any_entry_has_nothing_to_continue() {
        let source = "-- title\n\n   λx. x  \ntrue = λa b. a\n";
        let error = entries(source).unwrap_err();
        assert_eq!(
            error,
            EntriesError {
                kind: EntriesErrorKind::NothingToContinue,
                span: span_of(source, "λx. x")
            }
        );
        assert_eq!(
            error.render(source),
            "3:4: an indented line continues the entry above it, but there is none\n   λx. x  \n   ^^^^^"
        );
        assert_eq!(
            error.to_string(),
            "an indented line continues the entry above it, but there is none at bytes 13..19"
        );
    }

    #[test]
    fn the_first_line_may_be_the_one_that_is_wrong() {
        let error = entries("\tterm x -- indented\r\n").unwrap_err();
        assert_eq!(error.kind, EntriesErrorKind::NothingToContinue);
        assert_eq!(error.span, Span::new(1, 19), "the line without indentation and line ending");
        assert_eq!(entries(" x").unwrap_err().span, Span::new(1, 2));
    }

    #[test]
    fn once_an_entry_stands_every_indented_line_has_one_to_continue() {
        assert!(entries("a\n  b\n\n  c\n-- comment\n  d\n").is_ok());
    }

    #[test]
    fn a_text_is_refused_from_one_byte_past_the_longest() {
        let source = "a = b\n  c\n";
        assert_eq!(split(source, source.len()).map(|entries| entries.len()), Ok(1));
        assert_eq!(split(source, source.len() + 1).map(|entries| entries.len()), Ok(1));
        let error = split(source, source.len() - 1).unwrap_err();
        assert_eq!(
            error,
            EntriesError { kind: EntriesErrorKind::SourceTooLarge, span: Span::empty(0) }
        );
        assert_eq!(error.render(source), "1:1: source text exceeds 4 GiB\na = b\n^");
        assert_eq!(error.to_string(), "source text exceeds 4 GiB at bytes 0..0");
        // The size is checked before the layout.
        assert_eq!(split("  x", 2).unwrap_err().kind, EntriesErrorKind::SourceTooLarge);
        assert_eq!(split("  x", 3).unwrap_err().kind, EntriesErrorKind::NothingToContinue);
        assert_eq!(split("", 0), Ok(vec![]));
    }

    #[test]
    fn the_longest_text_is_the_longest_a_span_can_address() {
        assert_eq!(super::super::LONGEST_SOURCE as u64, u64::from(u32::MAX));
    }

    #[test]
    fn every_kind_of_error_has_its_own_message() {
        let kinds = [EntriesErrorKind::NothingToContinue, EntriesErrorKind::SourceTooLarge];
        assert_ne!(kinds[0].to_string(), kinds[1].to_string());
    }
}

mod fragments {
    use super::*;

    fn fragment(source: &str, needle: &str) -> Fragment<'static> {
        let span = span_of(source, needle);
        // Leaked so that the helper can hand out fragments of a temporary.
        let text: &'static str = Box::leak(needle.to_owned().into_boxed_str());
        Fragment { text, offset: span.start }
    }

    #[test]
    fn a_fragment_spans_its_text() {
        let source = "case one\nfree  a  bc -- names\n";
        let names = fragment(source, "  a  bc -- names");
        assert_eq!(names.span(), Span::new(13, 29));
        assert_eq!(names.span().text(source), names.text);
        assert_eq!(names.start(), Span::empty(13));
        assert_eq!(names.end(), Span::empty(29));
        assert!(!names.is_empty());
        assert!(names.before(0).is_empty());
    }

    #[test]
    fn cutting_keeps_the_position() {
        let source = "case one\nfree  a  bc -- names\n";
        let line = fragment(source, "free  a  bc -- names");
        assert_eq!(line.before(4), Fragment { text: "free", offset: 9 });
        assert_eq!(line.after(4), Fragment { text: "  a  bc -- names", offset: 13 });
        assert_eq!(line.after(line.text.len()), Fragment { text: "", offset: 29 });
        let names = line.after(4).without_comment();
        assert_eq!(names, Fragment { text: "  a  bc ", offset: 13 });
        assert_eq!(names.trimmed(), Fragment { text: "a  bc", offset: 15 });
        assert_eq!(names.trimmed_start(), Fragment { text: "a  bc ", offset: 15 });
        assert_eq!(names.trimmed_end(), Fragment { text: "  a  bc", offset: 13 });
        assert_eq!(line.without_comment().span().text(source), "free  a  bc ");
        // Nothing but white space trims to nothing, at its start.
        assert_eq!(fragment(source, "  ").trimmed(), Fragment { text: "", offset: 15 });
        // No comment, nothing cut.
        assert_eq!(line.before(4).without_comment(), line.before(4));
    }

    #[test]
    fn words_are_what_white_space_separates() {
        let source = "case one\nfree  a\t bc\u{a0}λd  \n";
        let names = fragment(source, "  a\t bc\u{a0}λd  ");
        let words: Vec<(&str, Span)> = names.words().map(|word| (word.text, word.span())).collect();
        assert_eq!(
            words,
            [
                ("a", span_of(source, "a\t")),
                ("bc", span_of(source, "bc")),
                ("λd", span_of(source, "λd"))
            ]
            .map(|(word, span)| (word, Span::new(span.start, span.start + word.len() as u32)))
        );
        for (text, span) in words {
            assert_eq!(span.text(source), text);
        }
        assert_eq!(fragment(source, "  ").words().count(), 0);
        assert_eq!(names.before(0).words().count(), 0);
    }

    #[test]
    fn the_first_line_ends_before_its_line_ending() {
        let source = "term f\n  a b  \r\n  c\n";
        let body = entries(source).unwrap()[0].body();
        assert_eq!(body.text, "a b  \r\n  c");
        assert_eq!(body.first_line(), Fragment { text: "a b", offset: 9 });
        assert_eq!(body.first_line().first_line(), body.first_line());
        assert!(body.before(0).first_line().is_empty());
    }

    #[test]
    fn a_leading_name_is_split_off_where_the_lexer_ends_it() {
        let source = "x'=λa. a\ngröße = 1\n_ a\n";
        let entries = entries(source).unwrap();
        let (name, rest) = entries[0].head().split_name().unwrap();
        assert_eq!((name.text, rest.text), ("x'", "=λa. a"));
        assert_eq!((name.span(), rest.span()), (Span::new(0, 2), Span::new(2, 9)));
        let (name, rest) = entries[1].head().split_name().unwrap();
        assert_eq!((name.text, rest.text), ("größe", " = 1"));
        assert_eq!(name.span().text(source), "größe");
        let (name, rest) = entries[2].head().split_name().unwrap();
        assert_eq!((name.text, rest.text), ("_", " a"));
        for no_name in ["1st = λx. x", "= λx. x", "(a) b", "λx. x", " x", ""] {
            assert_eq!(Fragment { text: no_name, offset: 0 }.split_name(), None, "{no_name:?}");
        }
    }

    #[test]
    fn a_made_up_fragment_cannot_overflow_its_span() {
        let far = Fragment { text: "abc", offset: u32::MAX - 1 };
        assert_eq!(far.span(), Span::new(u32::MAX - 1, u32::MAX));
        assert_eq!(far.after(2).offset, u32::MAX);
        assert_eq!(far.end(), Span::empty(u32::MAX));
    }

    #[test]
    #[should_panic(expected = "byte index 9 is out of bounds")]
    fn cutting_past_the_end_is_the_callers_mistake() {
        let _ = Fragment { text: "abc", offset: 0 }.after(9);
    }

    #[test]
    fn an_entry_is_four_words_and_a_fragment_three() {
        // Entries are collected by the thousand; they should stay plain.
        assert!(size_of::<Fragment<'_>>() <= 3 * size_of::<usize>());
        assert!(size_of::<Entry<'_>>() <= 6 * size_of::<usize>());
    }
}

/// The lines of `source` with their offsets, without line endings: the
/// definition of a line that the properties below check the entries against.
fn plain_lines(source: &str) -> Vec<(usize, &str)> {
    let mut lines = Vec::new();
    let mut start = 0;
    for raw in source.split('\n') {
        lines.push((start, raw.trim_end_matches('\r')));
        start += raw.len() + 1;
    }
    lines
}

fn is_blank_or_comment(line: &str) -> bool {
    line.trim().is_empty() || line.trim_start().starts_with("--")
}

proptest! {
    #[test]
    fn any_text_splits_into_pieces_of_itself(source in r"[ab=λ \t\r\n-]{0,48}") {
        let Ok(entries) = entries(&source) else {
            return Ok(());
        };
        let mut previous_end = 0;
        let mut previous_line = 0;
        for entry in &entries {
            let (head, body, whole) = (entry.head(), entry.body(), entry.whole());
            // Each piece is the text at its span.
            for piece in [head, body, whole] {
                prop_assert_eq!(piece.span().text(&source), piece.text);
            }
            // The head begins the whole and the body ends it.
            prop_assert_eq!(head.offset, whole.offset);
            prop_assert_eq!(body.span().end, whole.span().end);
            prop_assert!(head.span().end <= body.span().start);
            // A head is one line that starts in the first column.
            prop_assert!(!head.text.contains('\n'));
            prop_assert!(!head.text.starts_with(char::is_whitespace));
            prop_assert!(!head.is_empty());
            prop_assert!(head.offset == 0 || source.as_bytes()[head.offset as usize - 1] == b'\n');
            // No piece ends with a line ending, and a body starts with text.
            prop_assert!(!whole.text.ends_with(['\n', '\r']));
            prop_assert!(!head.text.ends_with('\r'));
            prop_assert!(!body.text.starts_with(char::is_whitespace));
            prop_assert_eq!(body.is_empty(), whole == head);
            // Entries come in order, do not overlap, and know their lines.
            prop_assert!(whole.offset as usize >= previous_end);
            previous_end = whole.span().end as usize;
            prop_assert!(entry.line().get() > previous_line);
            previous_line = entry.line().get();
            prop_assert_eq!(entry.line(), head.span().line(&source));
        }
    }

    #[test]
    fn every_line_with_text_belongs_to_exactly_one_entry(source in r"[ab=λ \t\r\n-]{0,48}") {
        let lines = plain_lines(&source);
        let text_lines: Vec<&(usize, &str)> =
            lines.iter().filter(|(_, line)| !is_blank_or_comment(line)).collect();
        match entries(&source) {
            Err(error) => {
                // The only thing wrong with a layout: the first line with
                // text is indented.
                prop_assert_eq!(error.kind, EntriesErrorKind::NothingToContinue);
                let (start, line) = **text_lines.first().expect("a line is indented");
                prop_assert!(line.starts_with(char::is_whitespace));
                prop_assert_eq!(error.span.text(&source), line.trim());
                prop_assert!(error.span.start as usize > start);
            }
            Ok(entries) => {
                let heads = text_lines.iter().filter(|(_, line)| !line.starts_with(char::is_whitespace));
                prop_assert_eq!(heads.count(), entries.len());
                for (start, line) in text_lines {
                    let end = start + line.len();
                    let owners = entries.iter().filter(|entry| {
                        let whole = entry.whole().span();
                        whole.start as usize <= *start && end <= whole.end as usize
                    });
                    prop_assert_eq!(owners.count(), 1, "line {:?} at {}", line, start);
                }
                // Nothing but blank and comment lines lies outside.
                for (start, line) in &lines {
                    let inside = entries.iter().any(|entry| {
                        let whole = entry.whole().span();
                        whole.start as usize <= *start && start + line.len() <= whole.end as usize
                    });
                    prop_assert!(inside || is_blank_or_comment(line));
                }
            }
        }
    }

    #[test]
    fn carving_a_fragment_never_loses_its_place(
        source in r"[ab=λ \t\r\n-]{0,32}",
        offset in 0_u32..1000,
    ) {
        let fragment = Fragment { text: &source, offset };
        let within = |part: Fragment<'_>| {
            let start = (part.offset - offset) as usize;
            source.get(start..start + part.text.len()) == Some(part.text)
        };
        prop_assert!(within(fragment.trimmed()));
        prop_assert_eq!(fragment.trimmed().text, source.trim());
        prop_assert!(within(fragment.trimmed_start()));
        prop_assert_eq!(fragment.trimmed_start().text, source.trim_start());
        prop_assert!(within(fragment.trimmed_end()));
        prop_assert_eq!(fragment.trimmed_end().text, source.trim_end());
        prop_assert!(within(fragment.without_comment()));
        prop_assert!(!fragment.without_comment().text.contains("--"));
        prop_assert!(within(fragment.first_line()));
        let words: Vec<Fragment<'_>> = fragment.words().collect();
        prop_assert!(words.iter().all(|&word| within(word)));
        let texts: Vec<&str> = words.iter().map(|word| word.text).collect();
        prop_assert_eq!(texts, source.split_whitespace().collect::<Vec<_>>());
        if let Some((name, rest)) = fragment.split_name() {
            prop_assert!(within(name) && within(rest));
            prop_assert!(crate::named::is_name(name.text));
            prop_assert_eq!(name.text.len() + rest.text.len(), source.len());
        }
    }
}
