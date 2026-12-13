//! `lambda tokens`: bytes encoded and decoded natively and as terms, the
//! vocabulary as a term, and the refusals of what it reads.

use lambda_cli::ExitStatus;
use lambda_library::components::text::token::{
    Entry, Rank, Shortcut, Start, file, specification, vocabulary_term,
};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::typed::{Byte, List, Token, Typed};
use lambda_library::{Library, StandardLibrary, TokenId, Vocabulary};
use lambda_reduce::{Fuel, MachineMetrics};
use lambda_syntax::blc;
use proptest::prelude::*;

use crate::support::{
    Scratch, lambda, lambda_reading, machine_lines, output, usage_error, without_peak_heap,
};

/// The vocabulary of the examples in the help, `hello.vocabulary`: the 256
/// bytes as tokens 0 to 255, and then the texts he, ll and hell.
fn hello() -> Vocabulary {
    let mut entries: Vec<Entry> = (0..=u8::MAX)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(byte.into()) })
        .collect();
    for (rank, text) in [(256, "he"), (257, "ll"), (258, "hell")] {
        entries.push(Entry::Text { bytes: text.as_bytes().to_vec(), rank: Rank::new(rank) });
    }
    Vocabulary::new(entries, Start::Bytes, Shortcut::Never).unwrap()
}

/// A vocabulary that starts from characters, with a special token, the
/// bytes to fall back on, and a few texts of one and more characters.
fn characters() -> Vocabulary {
    let mut entries = vec![Entry::Special(b"<unk>".to_vec())];
    entries.extend((0..=u8::MAX).map(Entry::Byte));
    for (text, rank) in ["a", "b", "é", " ", "ab", " a", "aba", " é"].into_iter().zip(0..) {
        entries.push(Entry::Text { bytes: text.as_bytes().to_vec(), rank: Rank::new(rank) });
    }
    Vocabulary::new(entries, Start::Characters, Shortcut::Never).unwrap()
}

/// Bytes that start from every kind of character the vocabulary of
/// characters knows, and some it does not, and bytes that are no UTF-8.
const AWKWARD: &[u8] = b"ab aba \xC3\xA9 \xC3\xA9a\xF0\x9F\x98\x80\xFF\xC3 abab";

/// `tokens` as the command writes them.
fn line(tokens: &[TokenId]) -> String {
    let numbers: Vec<String> = tokens.iter().map(ToString::to_string).collect();
    format!("{}\n", numbers.join(" "))
}

/// The library with the term of `vocabulary` in it, and what the machine
/// spends on encoding `bytes` and on decoding their tokens, as the library
/// itself runs them.
fn machine_metrics(vocabulary: &Vocabulary, bytes: &[u8]) -> [MachineMetrics; 2] {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vocabulary = std::rc::Rc::new(vocabulary.clone());
    let tokenizer = vocabulary_term(&vocabulary, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
    let tokens = specification::encode(&vocabulary, bytes);
    let store = library.store_mut();
    let encode = components.text.token.encode().apply(&tokenizer, store);
    let encoding = encode.apply_to(bytes.to_vec(), store).term().term();
    let decode = components.text.token.decode().apply(&tokenizer, store);
    let decoding = decode.apply_to(tokens, store).term().term();
    [encoding, decoding].map(|term| library.normalize(term, Fuel::DEFAULT).unwrap().metrics)
}

/// The text of `term` in binary lambda calculus, as `--to blc` writes it.
fn blc_line(library: &Library, term: lambda_term::TermId) -> String {
    format!("{}\n", blc::encode(library.store(), term).to_text())
}

/// The path of an example of the library's for tokens.
fn example(name: &str) -> String {
    format!("{}/../library/src/components/text/token/examples/{name}", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn the_examples_of_the_help_encode_and_decode_as_they_say() {
    let written = std::fs::read_to_string(example("hello.vocabulary")).unwrap();
    assert_eq!(file::read(&written), Ok(hello()));
    let vocabulary = example("hello.vocabulary");
    let encoded = lambda_reading(&["tokens", "encode", &vocabulary], b"hello").succeeded();
    assert_eq!(encoded, "258 111\n");
    let decoded = lambda_reading(&["tokens", "decode", &vocabulary], b"258 111\n");
    assert_eq!(decoded.status, ExitStatus::Success, "{}", decoded.error);
    assert_eq!(decoded.output, b"hello");
}

#[test]
fn encoding_writes_the_specification_s_tokens_and_decoding_gives_the_bytes_back() {
    let scratch = Scratch::new("tokens_round_trip");
    for (name, vocabulary) in [("characters.txt", characters()), ("hello.txt", hello())] {
        let path = scratch.write(name, file::text(&vocabulary).as_bytes());
        let input = scratch.write("input", AWKWARD);
        let tokens = specification::encode(&vocabulary, AWKWARD);
        let encoded = output(&["tokens", "encode", &path, &input]);
        assert_eq!(encoded, line(&tokens), "{name}");
        let ids = scratch.write("ids", encoded.as_bytes());
        let decoded = lambda(&["tokens", "decode", &path, &ids]);
        assert_eq!(decoded.status, ExitStatus::Success, "{}", decoded.error);
        assert_eq!(decoded.output, AWKWARD, "{name}");
        // The vocabulary may come from standard input instead.
        let encoded = lambda_reading(&["tokens", "encode", "-", &input], path.as_bytes());
        assert_eq!(encoded.status, ExitStatus::Refused, "the path is no vocabulary");
        let text = file::text(&vocabulary);
        let encoded = lambda_reading(&["tokens", "encode", "-", &input], text.as_bytes());
        assert_eq!(encoded.succeeded(), line(&tokens));
    }
}

#[test]
fn nothing_encodes_to_no_tokens_and_back() {
    let scratch = Scratch::new("tokens_empty");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    assert_eq!(output(&["tokens", "encode", &path]), "\n");
    let decoded = lambda_reading(&["tokens", "decode", &path], b" \n");
    assert_eq!((decoded.status, decoded.output), (ExitStatus::Success, Vec::new()));
}

#[test]
fn only_one_run_is_carried_out_when_asked() {
    let scratch = Scratch::new("tokens_only");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    let expected = line(&specification::encode(&characters(), AWKWARD));
    for only in ["native", "term"] {
        let arguments = ["tokens", "encode", &path, "--only", only];
        assert_eq!(lambda_reading(&arguments, AWKWARD).succeeded(), expected, "{only}");
        let arguments = ["tokens", "decode", &path, "--only", only];
        let decoded = lambda_reading(&arguments, expected.as_bytes());
        assert_eq!((decoded.status, decoded.output), (ExitStatus::Success, AWKWARD.to_vec()));
    }
    // The native run builds no term, so it has no limit on nodes to reach.
    let arguments = ["tokens", "encode", &path, "--only", "native", "--nodes", "1"];
    assert_eq!(lambda_reading(&arguments, AWKWARD).succeeded(), expected);
    let message = usage_error(&["tokens", "encode", &path, "--only", "both"]);
    assert!(message.contains("[possible values: native, term]"), "{message}");
}

#[test]
fn a_check_reports_the_counts_and_what_the_terms_took() {
    let scratch = Scratch::new("tokens_check");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    let report = lambda_reading(&["tokens", "check", &path], AWKWARD).succeeded();
    let tokens = specification::encode(&characters(), AWKWARD);
    let [encoding, decoding] = machine_metrics(&characters(), AWKWARD);
    let expected = format!(
        "bytes   {}\ntokens  {}\n\n\
         encode as a term\n  fuel               10000000\n  outcome            finished\n{}\n\
         decode as a term\n  fuel               10000000\n  outcome            finished\n{}",
        AWKWARD.len(),
        tokens.len(),
        machine_lines(encoding),
        machine_lines(decoding),
    );
    assert_eq!(without_peak_heap(&report), expected);
    let json = lambda_reading(&["tokens", "check", &path, "--json"], AWKWARD).succeeded();
    let run = |name: &str, beta_steps: u64| {
        format!(
            "  \"{name}\": {{\n    \"fuel\": 10000000,\n    \"outcome\": \"finished\",\n    \
             \"metrics\": {{\n      \"beta_steps\": {beta_steps},\n"
        )
    };
    let start = format!(
        "{{\n  \"bytes\": {},\n  \"tokens\": {},\n{}",
        AWKWARD.len(),
        tokens.len(),
        run("encode", encoding.beta_steps)
    );
    assert!(json.starts_with(&start), "{json}");
    assert!(json.contains(&run("decode", decoding.beta_steps)), "{json}");
}

#[test]
fn the_term_of_the_vocabulary_is_the_library_s() {
    let scratch = Scratch::new("tokens_term");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    let written = output(&["tokens", "term", &path, "--to", "blc"]);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let vocabulary = std::rc::Rc::new(characters());
    let tokenizer = vocabulary_term(&vocabulary, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
    assert_eq!(written, blc_line(&library, tokenizer.term().term()));
    // Definitions of the library occur in it, such as the booleans, and
    // linked they are bound once around it. Its tries go on for ever, so it
    // has no normal form to compare the two by: the applied terms below
    // have.
    let linked = output(&["tokens", "term", &path, "--to", "blc", "--linked"]);
    assert_ne!(linked, written);
    let arguments = ["reduce", "--from", "blc", "--to", "blc", "--fuel", "100000"];
    let unfolding = lambda_reading(&arguments, written.as_bytes());
    assert_eq!(unfolding.status, ExitStatus::Unfinished);
}

#[test]
fn an_applied_term_reduces_to_the_tokens_or_to_the_bytes() {
    let scratch = Scratch::new("tokens_applied");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    let input = scratch.write("input", AWKWARD);
    let tokens = specification::encode(&characters(), AWKWARD);
    let ids = scratch.write("ids", line(&tokens).as_bytes());
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let expected_tokens = Typed::<List<Token>>::encode(&tokens, library.store_mut()).term();
    let expected_bytes = Typed::<List<Byte>>::encode(&AWKWARD.to_vec(), library.store_mut()).term();
    let reduce = |term: &str| {
        lambda_reading(&["reduce", "--from", "blc", "--to", "blc"], term.as_bytes()).succeeded()
    };
    for linked in [false, true] {
        let mut arguments = vec!["tokens", "term", &path, "--to", "blc", "--encode", &input];
        if linked {
            arguments.push("--linked");
        }
        let encoding = output(&arguments);
        assert_eq!(reduce(&encoding), blc_line(&library, expected_tokens), "linked: {linked}");
        let mut arguments = vec!["tokens", "term", &path, "--to", "blc", "--decode", &ids];
        if linked {
            arguments.push("--linked");
        }
        let decoding = output(&arguments);
        assert_eq!(reduce(&decoding), blc_line(&library, expected_bytes), "linked: {linked}");
    }
    let message = usage_error(&["tokens", "term", &path, "--encode", &input, "--decode", &ids]);
    assert!(message.contains("cannot be used with"), "{message}");
}

#[test]
fn a_run_as_a_term_that_reaches_its_limit_leaves_the_native_result() {
    let scratch = Scratch::new("tokens_fuel");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    let tokens = line(&specification::encode(&characters(), AWKWARD));
    let encoded = lambda_reading(&["tokens", "encode", &path, "--fuel", "10"], AWKWARD);
    assert_eq!(encoded.status, ExitStatus::Unfinished);
    assert_eq!(encoded.text(), tokens);
    assert_eq!(
        encoded.error,
        "note: as a term, the encoding did not end within 10 beta-steps; --fuel sets the limit\n"
    );
    let decoded = lambda_reading(&["tokens", "decode", &path, "--fuel", "10"], tokens.as_bytes());
    assert_eq!((decoded.status, decoded.output), (ExitStatus::Unfinished, AWKWARD.to_vec()));
    assert!(decoded.error.contains("the decoding did not end within 10"), "{}", decoded.error);
    let arguments = ["tokens", "encode", &path, "--fuel", "10", "--only", "term"];
    let alone = lambda_reading(&arguments, AWKWARD);
    assert_eq!((alone.status, alone.text()), (ExitStatus::Unfinished, ""));
    let checked = lambda_reading(&["tokens", "check", &path, "--fuel", "10"], AWKWARD);
    assert_eq!(checked.status, ExitStatus::Unfinished);
    assert!(checked.text().contains("encode as a term\n  fuel     10\n  outcome  out-of-fuel\n"));
    assert!(checked.text().ends_with("decode as a term\n  fuel     10\n  outcome  out-of-fuel\n"));
    assert_eq!(checked.error.lines().count(), 2, "{}", checked.error);
    let unlimited = lambda_reading(&["tokens", "check", &path, "--fuel", "unlimited"], AWKWARD);
    assert!(unlimited.text().contains("  fuel               unlimited\n"), "{}", unlimited.text());
}

#[test]
fn a_vocabulary_whose_term_is_over_the_limit_is_refused() {
    let scratch = Scratch::new("tokens_nodes");
    let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
    let refused = lambda_reading(&["tokens", "encode", &path, "--nodes", "100"], b"ab");
    let message = refused.failed(ExitStatus::Refused);
    assert!(message.starts_with("error: the term of the vocabulary takes up to "), "{message}");
    assert!(message.ends_with(" nodes, more than the limit of 100; --nodes sets the limit\n"));
    for subcommand in ["decode", "check", "term"] {
        let finished = lambda_reading(&["tokens", subcommand, &path, "--nodes", "100"], b"");
        assert_eq!(finished.status, ExitStatus::Refused, "{subcommand}");
    }
}

#[test]
fn a_vocabulary_that_is_none_is_refused_at_its_place() {
    let scratch = Scratch::new("tokens_bad_vocabulary");
    let path = scratch.write("vocabulary.txt", b"vocabulary bytes sometimes\n");
    let message = lambda_reading(&["tokens", "encode", &path], b"ab").failed(ExitStatus::Refused);
    assert_eq!(
        message,
        format!(
            "error: {path}:1:18: unknown shortcut \"sometimes\": expected never or whole-piece\n\
             vocabulary bytes sometimes\n                 ^^^^^^^^^\n"
        )
    );
    let path = scratch.write("binary.txt", b"voc\xFFabulary");
    let message = lambda_reading(&["tokens", "encode", &path], b"ab").failed(ExitStatus::Refused);
    assert_eq!(message, format!("error: {path}: the vocabulary is not UTF-8 text at byte 3\n"));
    let missing = scratch.path("missing.txt");
    let finished = lambda_reading(&["tokens", "encode", &missing], b"ab");
    assert_eq!(finished.status, ExitStatus::InputOutput);
    let message = usage_error(&["tokens", "encode", "-", "-"]);
    assert!(message.contains("cannot both come from standard input"), "{message}");
}

#[test]
fn tokens_that_are_none_of_the_vocabulary_are_refused_at_their_place() {
    let scratch = Scratch::new("tokens_bad_ids");
    let path = scratch.write("vocabulary.txt", file::text(&hello()).as_bytes());
    let refused = |input: &[u8]| {
        lambda_reading(&["tokens", "decode", &path], input).failed(ExitStatus::Refused)
    };
    assert_eq!(
        refused(b"104 101\n  259"),
        "error: <standard input>:2:3: the vocabulary has no token 259: it has 259 tokens, \
         numbered from 0\n  259\n  ^^^\n"
    );
    assert_eq!(
        refused(b"104 h"),
        "error: <standard input>:1:5: not a number of a token: they are written in decimal \
         digits, separated by white space\n104 h\n    ^\n"
    );
    assert!(refused(b"99999999999").contains("1:1: a number past 4294967295"));
    assert_eq!(
        refused(b"104 \xFF"),
        "error: <standard input>: the list of tokens is not UTF-8 text at byte 4\n"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn any_bytes_encode_alike_natively_and_as_a_term_and_decode_back(
        input in proptest::collection::vec(any::<u8>(), 0..24)
    ) {
        let scratch = Scratch::new("tokens_any_bytes");
        let path = scratch.write("vocabulary.txt", file::text(&characters()).as_bytes());
        let encoded = lambda_reading(&["tokens", "encode", &path], &input).succeeded();
        let decoded = lambda_reading(&["tokens", "decode", &path], encoded.as_bytes());
        prop_assert_eq!(decoded.status, ExitStatus::Success);
        prop_assert_eq!(decoded.output, input);
    }
}
