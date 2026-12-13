//! Vocabulary files: written and read back, and every way a file can be
//! wrong, each reported at its place.

use lambda_syntax::Span;
use lambda_syntax::entries::EntriesErrorKind;

use super::super::checks::known_bytes_vocabulary;
use super::super::file::{self, Field, FileError, FileErrorKind};
use super::super::specification;
use super::super::{Entry, Pairs, Rank, Shortcut, Start, TokenId, Vocabulary, VocabularyError};
use super::trainer::{PARAGRAPHS, train_on_bytes, train_on_characters};

/// The header and a text for every byte, ranked by its value, numbered 0
/// to 255.
fn bytes_file() -> String {
    let mut source = String::from("vocabulary bytes never\n");
    for byte in 0..=255 {
        source.push_str(&format!("text {byte} {byte} \"\\x{byte:02X}\"\n"));
    }
    source
}

/// The error of reading `source`.
fn error(source: &str) -> FileError {
    file::read(source).expect_err("the file is wrong")
}

/// Where the last `needle` stands in `source`.
fn last(source: &str, needle: &str) -> Span {
    let start = source.rfind(needle).expect("the needle is in the source");
    Span::new(start as u32, (start + needle.len()) as u32)
}

/// The error of the bytes file with `line` after it, which `needle` in
/// `line` is to be blamed for.
fn after_bytes(line: &str, kind: FileErrorKind, needle: &str) {
    let source = bytes_file() + line + "\n";
    assert_eq!(error(&source), FileError::new(kind, last(&source, needle)), "{line}");
}

/// A vocabulary of characters whose bytes need every escape: every byte
/// in one special token, quotes, backslashes, a `--`, control characters
/// of both kinds, bytes that are no character, and characters of several
/// bytes.
fn awkward() -> Vocabulary {
    let mut entries = vec![
        Entry::Special((0..=u8::MAX).collect()),
        Entry::Special(b"-- not a comment \"quoted\" \\ ".to_vec()),
        Entry::Special(Vec::new()),
    ];
    entries.extend((0..=u8::MAX).map(Entry::Byte));
    let texts: [&[u8]; 7] = [
        b"\t\r\n",
        " --".as_bytes(),
        "é".as_bytes(),
        &[0xFF, 0xC3],
        "\u{85}x".as_bytes(),
        b"\x7F",
        "😀\\".as_bytes(),
    ];
    entries.extend(
        texts
            .iter()
            .zip(0..)
            .map(|(bytes, rank)| Entry::Text { bytes: bytes.to_vec(), rank: Rank::new(rank) }),
    );
    Vocabulary::new(entries, Start::Characters, Shortcut::WholePiece).unwrap()
}

#[test]
fn a_written_vocabulary_reads_back_as_itself() {
    let text = PARAGRAPHS.as_bytes();
    for vocabulary in [
        train_on_characters(text, 512).vocabulary,
        train_on_bytes(text, 400, Shortcut::WholePiece).vocabulary,
        train_on_bytes(text, 300, Shortcut::Never).vocabulary,
        awkward(),
    ] {
        let written = file::text(&vocabulary);
        assert_eq!(file::read(&written), Ok(vocabulary), "{written}");
    }
}

#[test]
fn a_file_is_written_one_token_a_line_with_escapes_where_they_are_needed() {
    let written = file::text(&awkward());
    let lines: Vec<&str> = written.lines().collect();
    assert_eq!(lines[0], "vocabulary characters whole-piece");
    let every_byte: String = (0..=u8::MAX)
        .map(|byte| match byte {
            b'\t' => "\\t".to_owned(),
            b'\n' => "\\n".to_owned(),
            b'\r' => "\\r".to_owned(),
            b'"' => "\\\"".to_owned(),
            b'\\' => "\\\\".to_owned(),
            b' '..=b'~' => char::from(byte).to_string(),
            _ => format!("\\x{byte:02X}"),
        })
        .collect();
    assert_eq!(lines[1], format!("special 0 \"{every_byte}\""));
    assert_eq!(lines[2], r#"special 1 "-- not a comment \"quoted\" \\ ""#);
    assert_eq!(lines[3], r#"special 2 """#);
    assert_eq!(lines[4], "byte 3 0x00");
    assert_eq!(lines[260], r#"text 259 0 "\t\r\n""#);
    assert_eq!(lines[262], r#"text 261 2 "é""#);
    assert_eq!(lines[263], r#"text 262 3 "\xFF\xC3""#);
    assert_eq!(lines[264], r#"text 263 4 "\xC2\x85x""#);
    assert_eq!(lines[265], r#"text 264 5 "\x7F""#);
    assert_eq!(lines[266], r#"text 265 6 "😀\\""#);
}

#[test]
fn comments_blank_lines_and_a_dash_dash_inside_a_string_read_as_they_should() {
    let source = bytes_file()
        + "\n-- the pairs\ntext 256 300 \"a--b\"   -- a comment\n\ntext 257 300 \"ab\"-- another\n";
    let vocabulary = file::read(&source).unwrap();
    let text = |token| vocabulary.entry(TokenId::new(token)).cloned();
    assert_eq!(text(256), Some(Entry::Text { bytes: b"a--b".to_vec(), rank: Rank::new(300) }));
    assert_eq!(text(257), Some(Entry::Text { bytes: b"ab".to_vec(), rank: Rank::new(300) }));
    let source = "vocabulary characters never -- llama2.c\n".to_owned()
        + &(0..=255).map(|byte| format!("byte {byte} 0x{byte:02x}--x\n")).collect::<String>();
    assert_eq!(file::read(&source).unwrap().fallback(0xAB), Some(TokenId::new(0xAB)));
}

#[test]
fn a_file_without_its_vocabulary_line_is_refused() {
    assert_eq!(error(""), FileError::new(FileErrorKind::MissingHeader, Span::empty(0)));
    let source = "-- nothing but a comment\n";
    assert_eq!(error(source), FileError::new(FileErrorKind::MissingHeader, Span::empty(25)));
    let source = "text 0 0 \"a\"\nvocabulary bytes never\n";
    assert_eq!(error(source), FileError::new(FileErrorKind::MissingHeader, Span::new(0, 4)));
    after_bytes("vocabulary bytes never", FileErrorKind::RepeatedHeader, "vocabulary");
}

#[test]
fn the_layout_of_entries_is_the_library_s() {
    let source = "  vocabulary bytes never\n";
    let kind = FileErrorKind::Layout(EntriesErrorKind::NothingToContinue);
    assert_eq!(error(source), FileError::new(kind, last(source, "vocabulary bytes never")));
    let source = bytes_file() + "text 256 0 \"ab\"\n    \"cd\"\n";
    assert_eq!(
        error(&source),
        FileError::new(FileErrorKind::ContinuedEntry, last(&source, "\"cd\""))
    );
}

#[test]
fn the_start_and_the_shortcut_are_named_as_their_options_are() {
    let source = "vocabulary words never\n";
    let refused = error(source);
    assert_eq!(refused.span, last(source, "words"));
    assert_eq!(
        refused.kind.to_string(),
        "unknown start \"words\": expected bytes, known-bytes or characters"
    );
    let source = "vocabulary bytes always\n";
    let refused = error(source);
    assert_eq!(refused.span, last(source, "always"));
    assert_eq!(
        refused.kind.to_string(),
        "unknown shortcut \"always\": expected never or whole-piece"
    );
}

#[test]
fn a_line_of_an_unknown_kind_is_refused() {
    after_bytes("token 256 \"ab\"", FileErrorKind::UnknownKind("token".to_owned()), "token");
}

#[test]
fn a_line_that_ends_before_a_field_says_which() {
    let missing = |field| FileErrorKind::MissingField(field);
    let source = "vocabulary -- the start is missing\n";
    assert_eq!(error(source), FileError::new(missing(Field::Start), Span::empty(10)));
    let source = "vocabulary bytes\n";
    assert_eq!(error(source), FileError::new(missing(Field::Shortcut), Span::empty(16)));
    for (line, field) in [
        ("byte", Field::Token),
        ("byte 256", Field::Byte),
        ("text 256", Field::Rank),
        ("text 256 0   -- no bytes", Field::Bytes),
        ("special 256", Field::Bytes),
    ] {
        let source = bytes_file() + line + "\n";
        let end = bytes_file().len() + line.split("--").next().unwrap().trim_end().len();
        assert_eq!(
            error(&source),
            FileError::new(missing(field), Span::empty(end as u32)),
            "{line}"
        );
    }
}

#[test]
fn text_after_the_last_field_is_refused() {
    after_bytes("text 256 0 \"ab\" \"cd\" -- two strings", FileErrorKind::ExtraText, "\"cd\"");
    after_bytes("vocabulary bytes never twice", FileErrorKind::RepeatedHeader, "vocabulary");
    let source = "vocabulary bytes never listed twice\n";
    assert_eq!(error(source), FileError::new(FileErrorKind::ExtraText, last(source, "twice")));
}

#[test]
fn numbers_are_decimal_and_fit_thirty_two_bits() {
    after_bytes("text 256 one \"ab\"", FileErrorKind::NotANumber(Field::Rank), "one");
    after_bytes("text -1 0 \"ab\"", FileErrorKind::NotANumber(Field::Token), "-1");
    let too_large = |field| FileErrorKind::NumberTooLarge { field, maximum: u64::from(u32::MAX) };
    after_bytes("text 256 4294967296 \"ab\"", too_large(Field::Rank), "4294967296");
    after_bytes(
        "text 99999999999999999999999 0 \"ab\"",
        too_large(Field::Token),
        "99999999999999999999999",
    );
    let rank = bytes_file() + "text 256 4294967295 \"ab\"\n";
    assert_eq!(
        file::read(&rank).unwrap().entry(TokenId::new(256)),
        Some(&Entry::Text { bytes: b"ab".to_vec(), rank: Rank::new(u32::MAX) })
    );
}

#[test]
fn tokens_are_numbered_in_order_from_zero() {
    after_bytes(
        "text 300 0 \"ab\"",
        FileErrorKind::OutOfOrder { expected: 256, found: 300 },
        "300",
    );
    after_bytes(
        "text 4294967295 0 \"ab\"",
        FileErrorKind::OutOfOrder { expected: 256, found: u64::from(u32::MAX) },
        "4294967295",
    );
    let source = "vocabulary bytes never\ntext 1 0 \"a\"\n";
    let kind = FileErrorKind::OutOfOrder { expected: 0, found: 1 };
    assert_eq!(error(source), FileError::new(kind, Span::new(28, 29)));
}

#[test]
fn a_byte_is_0x_and_two_hexadecimal_digits() {
    for byte in ["41", "0x4", "0x041", "0xG1", "0X41", "x41"] {
        after_bytes(&format!("byte 256 {byte}"), FileErrorKind::NotAByte, byte);
    }
}

#[test]
fn strings_are_quoted_and_escaped_and_end_on_their_line() {
    after_bytes("text 256 0 ab", FileErrorKind::NotAString, "ab");
    after_bytes("text 256 0 \"ab", FileErrorKind::UnterminatedString, "\"ab");
    after_bytes("text 256 0 \"ab\\\"", FileErrorKind::UnterminatedString, "\"ab\\\"");
    after_bytes("text 256 0 \"ab\\", FileErrorKind::UnterminatedString, "\"ab\\");
    after_bytes("text 256 0 \"a\\qb\"", FileErrorKind::UnknownEscape('q'), "\\q");
    after_bytes("text 256 0 \"a\\éb\"", FileErrorKind::UnknownEscape('é'), "\\é");
    after_bytes("text 256 0 \"a\\x4\"", FileErrorKind::NotAHexEscape, "\\x4");
    after_bytes("text 256 0 \"a\\xZZ\"", FileErrorKind::NotAHexEscape, "\\x");
    let source = bytes_file() + "text 256 0 \"\\\\\\\"\\n\\t\\r\\x00\\xfF é\"\n";
    let expected: Vec<u8> =
        [b'\\', b'"', b'\n', b'\t', b'\r', 0, 0xFF].into_iter().chain(" é".bytes()).collect();
    assert_eq!(
        file::read(&source).unwrap().entry(TokenId::new(256)).map(Entry::bytes),
        Some(expected.as_slice())
    );
}

#[test]
fn a_fault_of_the_vocabulary_is_reported_at_the_line_of_its_token() {
    let repeated =
        VocabularyError::RepeatedText { token: TokenId::new(256), first: TokenId::new(65) };
    after_bytes(
        "text 256 0 \"A\"  -- the byte 0x41 again",
        FileErrorKind::Vocabulary(repeated),
        "text 256 0 \"A\"",
    );
    let empty = VocabularyError::EmptyText { token: TokenId::new(256) };
    after_bytes("text 256 0 \"\"", FileErrorKind::Vocabulary(empty), "text 256 0 \"\"");
    // A fault of the vocabulary as a whole is the vocabulary line's.
    let source = bytes_file();
    let source = &source[..source.rfind("text 255").unwrap()];
    let missing = FileErrorKind::Vocabulary(VocabularyError::MissingByte { byte: 255 });
    assert_eq!(error(source), FileError::new(missing, Span::new(0, 22)));
    let source = "vocabulary characters never  -- and no fallbacks\n";
    let missing = FileErrorKind::Vocabulary(VocabularyError::MissingFallback { byte: 0 });
    assert_eq!(error(source), FileError::new(missing, Span::new(0, 27)));
}

#[test]
fn the_example_vocabulary_encodes_its_text_to_its_tokens_and_back() {
    let vocabulary = file::read(include_str!("../examples/hello.vocabulary")).unwrap();
    let text = include_bytes!("../examples/hello.text");
    let tokens: Vec<TokenId> = include_str!("../examples/hello.tokens")
        .split_whitespace()
        .map(|number| TokenId::new(number.parse().unwrap()))
        .collect();
    assert_eq!(specification::encode(&vocabulary, text), tokens);
    assert_eq!(specification::decode(&vocabulary, &tokens).as_deref(), Ok(&text[..]));
}

#[test]
fn an_error_is_rendered_with_its_place_and_its_line() {
    let source = bytes_file() + "text 300 0 \"ab\"\n";
    let rendered = error(&source).render(&source);
    assert!(
        rendered.starts_with(
            "258:6: token 300 where the tokens above make this token 256: tokens are numbered in \
             order from 0\n"
        ),
        "{rendered}"
    );
    assert!(rendered.contains("text 300 0 \"ab\""), "{rendered}");
}

/// The bytes file with listed pairs, and "ab" and "abc" after the bytes.
fn listed_file() -> String {
    bytes_file().replace("vocabulary bytes never\n", "vocabulary bytes never listed\n")
        + "text 256 0 \"ab\"\ntext 257 1 \"abc\"\n"
}

#[test]
fn a_vocabulary_of_listed_pairs_is_written_with_its_merges_and_reads_back() {
    let trained = train_on_bytes(PARAGRAPHS.as_bytes(), 400, Shortcut::Never);
    let vocabulary = &trained.vocabulary;
    let merges: Vec<(TokenId, TokenId)> = trained
        .merges
        .iter()
        .map(|merge| {
            (vocabulary.text(&merge.left).unwrap(), vocabulary.text(&merge.right).unwrap())
        })
        .collect();
    let listed = Vocabulary::with_merges(
        vocabulary.entries().to_vec(),
        Start::Bytes,
        Shortcut::Never,
        &merges,
    )
    .unwrap();
    let written = file::text(&listed);
    assert!(written.starts_with("vocabulary bytes never listed\n"));
    let merge_lines: Vec<String> =
        written.lines().filter(|line| line.starts_with("merge ")).map(str::to_owned).collect();
    let expected: Vec<String> =
        merges.iter().map(|(left, right)| format!("merge {left} {right}")).collect();
    assert_eq!(merge_lines, expected);
    let read = file::read(&written).unwrap();
    assert_eq!(read.pairs_from(), Pairs::Listed);
    assert_eq!(read, listed);
    // A file of splits says nothing of pairs, and reads back as splits.
    assert!(file::text(vocabulary).starts_with("vocabulary bytes never\n"));
}

#[test]
fn a_vocabulary_that_starts_as_the_bytes_it_knows_reads_back() {
    let vocabulary = known_bytes_vocabulary();
    let written = file::text(&vocabulary);
    assert!(written.starts_with("vocabulary known-bytes never listed\n"), "{written}");
    assert_eq!(file::read(&written), Ok(vocabulary));
    // Without a text for every byte, a vocabulary cannot start as bytes.
    let as_bytes = written.replacen("known-bytes", "bytes", 1);
    let refused = error(&as_bytes);
    assert_eq!(refused.kind, FileErrorKind::Vocabulary(VocabularyError::MissingByte { byte: 4 }));
}

#[test]
fn merges_are_read_in_order_and_need_listed_pairs() {
    let source = listed_file() + "merge 97 98  -- a b\nmerge 256 99\n";
    let vocabulary = file::read(&source).unwrap();
    assert_eq!(vocabulary.pair_count(), 2);
    assert_eq!(specification::encode(&vocabulary, b"abc"), [TokenId::new(257)]);
    let splits = bytes_file() + "text 256 0 \"ab\"\n";
    after_bytes_of(&splits, "merge 97 98", FileErrorKind::MergeWithoutList, "merge");
    assert_eq!(
        FileErrorKind::MergeWithoutList.to_string(),
        "a merge line in a vocabulary whose pairs are not listed: the header ends in `listed` \
         where a file lists its merges"
    );
    let source = "merge 97 98\nvocabulary bytes never listed\n";
    assert_eq!(error(source), FileError::new(FileErrorKind::MissingHeader, last(source, "merge")));
    let source = "vocabulary bytes never sometimes\n";
    let refused = error(source);
    assert_eq!(refused.span, last(source, "sometimes"));
    assert_eq!(refused.kind.to_string(), "unknown pairs \"sometimes\": expected splits or listed");
}

/// The error of `source` with `line` after it, which `needle` in `line` is
/// to be blamed for.
fn after_bytes_of(source: &str, line: &str, kind: FileErrorKind, needle: &str) {
    let source = source.to_owned() + line + "\n";
    assert_eq!(error(&source), FileError::new(kind, last(&source, needle)), "{line}");
}

#[test]
fn a_merge_line_takes_two_token_numbers() {
    let missing = |field| FileErrorKind::MissingField(field);
    for (line, field) in [("merge", Field::Left), ("merge 97 -- only one", Field::Right)] {
        let source = listed_file() + line + "\n";
        let end = listed_file().len() + line.split("--").next().unwrap().trim_end().len();
        assert_eq!(
            error(&source),
            FileError::new(missing(field), Span::empty(end as u32)),
            "{line}"
        );
    }
    after_bytes_of(&listed_file(), "merge a 98", FileErrorKind::NotANumber(Field::Left), "a");
    after_bytes_of(&listed_file(), "merge 97 b", FileErrorKind::NotANumber(Field::Right), "b");
    after_bytes_of(&listed_file(), "merge 97 98 99", FileErrorKind::ExtraText, "99");
    assert_eq!(Field::Left.to_string(), "the left token");
    assert_eq!(Field::Right.to_string(), "the right token");
}

#[test]
fn a_fault_of_a_merge_is_reported_at_the_line_of_the_merge() {
    let source = listed_file() + "merge 97 98\nmerge 98 97  -- \"ba\" is no text\nmerge 256 99\n";
    let fault = VocabularyError::MergeMakesNoText { merge: 1 };
    assert_eq!(
        error(&source),
        FileError::new(FileErrorKind::Vocabulary(fault), last(&source, "merge 98 97"))
    );
    let source = listed_file() + "merge 97 98\nmerge 97 98\n";
    let fault = VocabularyError::MadeTwice { merge: 1, token: TokenId::new(256), first: 0 };
    let span = last(&source, "merge 97 98");
    assert_eq!(error(&source), FileError::new(FileErrorKind::Vocabulary(fault), span));
}
