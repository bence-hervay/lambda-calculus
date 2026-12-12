//! `lambda convert`.

use lambda_cli::ExitStatus;

use crate::support::{Scratch, lambda, lambda_reading, output, refusal, usage_error};

/// Church two in every text format.
const TWO: [(&str, &str); 4] = [
    ("named", "λa b. a (a b)"),
    ("de-bruijn-0", "λ λ 1 (1 0)"),
    ("de-bruijn-1", "λ λ 2 (2 1)"),
    ("blc", "0000011100111010"),
];

/// Church two in binary lambda calculus, packed: 0000 0111 0011 1010.
const TWO_BYTES: [u8; 2] = [0x07, 0x3a];

#[test]
#[cfg(target_os = "linux")]
fn output_that_does_not_reach_its_file_is_an_output_failure() {
    // The device takes the file but none of its bytes.
    let message = lambda(&["convert", "-o", "/dev/full", "λx. x"]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with("error: cannot write /dev/full: "), "{message}");
}

#[test]
fn every_text_format_converts_to_every_other() {
    for (from, text) in TWO {
        for (to, expected) in TWO {
            let converted = output(&["convert", "--from", from, "--to", to, text]);
            assert_eq!(converted, format!("{expected}\n"), "{from} to {to}");
        }
    }
}

#[test]
fn packed_bits_convert_to_and_from_every_text_format() {
    for (format, text) in TWO {
        let packed = lambda(&["convert", "--from", format, "--to", "blc-bytes", text]);
        assert_eq!(packed.status, ExitStatus::Success);
        assert_eq!(packed.output, TWO_BYTES, "{format}: the bytes, and no line feed after them");
        let unpacked =
            lambda_reading(&["convert", "--from", "blc-bytes", "--to", format], &TWO_BYTES);
        assert_eq!(unpacked.succeeded(), format!("{text}\n"), "{format}");
    }
}

#[test]
fn the_formats_default_to_named_text() {
    assert_eq!(output(&["convert", "λf. λx. f (f x)"]), "λa b. a (a b)\n");
    assert_eq!(output(&["convert", "\\f x. f (f x)"]), "λa b. a (a b)\n");
}

#[test]
fn the_lambda_can_be_written_as_a_backslash() {
    assert_eq!(output(&["convert", "--lambda", "backslash", "λf x. f x"]), "\\a b. a b\n");
    assert_eq!(output(&["convert", "--lambda", "greek", "\\f x. f x"]), "λa b. a b\n");
    let de_bruijn = ["convert", "--to", "de-bruijn-1", "--lambda", "backslash", "λf x. f x"];
    assert_eq!(output(&de_bruijn), "\\ \\ 2 1\n");
    assert_eq!(
        usage_error(&["convert", "--to", "blc", "--lambda", "greek", "λx. x"]),
        "error: --lambda chooses the symbol of a text format, and blc writes none\n"
    );
    let unknown = usage_error(&["convert", "--lambda", "λ", "λx. x"]);
    assert!(unknown.contains("[possible values: greek, backslash]"), "{unknown}");
}

#[test]
fn named_free_variables_keep_their_names() {
    assert_eq!(output(&["convert", "--free", "x,y", "λz. x y z"]), "λa. x y a\n");
    assert_eq!(output(&["convert", "--free", "x", "--free", "y", "λz. y x z"]), "λa. y x a\n");
    let indices = ["convert", "--free", "x,y", "--to", "de-bruijn-0", "λz. x y z"];
    assert_eq!(output(&indices), "λ 2 1 0\n");
    assert_eq!(
        refusal(&["convert", "--free", "x", "λz. x y z"]),
        "error: <argument>:1:7: unbound variable `y`\nλz. x y z\n      ^\n"
    );
}

#[test]
fn nameless_free_variables_are_counted() {
    let open = ["convert", "--from", "de-bruijn-0", "--free-depth", "2", "λ 2 1 0"];
    assert_eq!(output(&open), "λc. a b c\n", "free variables are named before the binders");
    let bits = ["convert", "--from", "de-bruijn-0", "--free-depth", "2", "--to", "blc", "λ 2 1 0"];
    assert_eq!(output(&bits), "000101111011010\n");
    let back =
        ["convert", "--from", "blc", "--free-depth", "2", "--to", "de-bruijn-1", "000101111011010"];
    assert_eq!(output(&back), "λ 3 2 1\n");
    assert_eq!(
        refusal(&["convert", "--from", "de-bruijn-0", "--free-depth", "1", "λ 2 1 0"]),
        "error: <argument>:1:3: index 2 (zero-based) reaches past the 2 binder(s) in scope\n\
         λ 2 1 0\n  ^\n"
    );
}

#[test]
fn the_library_lends_its_names_to_named_text() {
    let sum = ["convert", "--library", "church_add church_one church_one"];
    assert_eq!(output(&sum), "(λa b c d. a c (b c d)) (λa b. a b) (λa b. a b)\n");
    // A variable hides a definition of the same name.
    assert_eq!(output(&["convert", "--library", "λchurch_add. church_add"]), "λa. a\n");
    assert_eq!(
        refusal(&["convert", "church_one"]),
        "error: <argument>:1:1: unbound variable `church_one`\nchurch_one\n^^^^^^^^^^\n"
    );
    assert_eq!(
        refusal(&["convert", "--library", "church_uno"]),
        "error: <argument>:1:1: unbound variable `church_uno`\nchurch_uno\n^^^^^^^^^^\n"
    );
}

#[test]
fn a_malformed_term_is_shown_where_it_goes_wrong_in_every_format() {
    let cases: [(&[&str], &str); 9] = [
        (&["λx. (x"], "<argument>:1:5: this `(` is never closed\nλx. (x\n    ^\n"),
        (&["λx. x y"], "<argument>:1:7: unbound variable `y`\nλx. x y\n      ^\n"),
        (
            &["--from", "de-bruijn-0", "λ 1"],
            "<argument>:1:3: index 1 (zero-based) reaches past the 1 binder(s) in scope\nλ 1\n  ^\n",
        ),
        (
            &["--from", "de-bruijn-1", "λ 0"],
            "<argument>:1:3: indices start at one in this notation\nλ 0\n  ^\n",
        ),
        (
            &["--from", "blc", "00102"],
            "<argument>:1:5: expected `0` or `1`, found '2'\n00102\n    ^\n",
        ),
        (&["--from", "blc", "001"], "<argument>:1:4: the term is incomplete at bit 3\n001\n   ^\n"),
        (
            &["--from", "blc", "00100"],
            "<argument>:1:5: bits remain after the term at bit 4\n00100\n    ^\n",
        ),
        (
            &["--from", "blc", "00 11110"],
            "<argument>:1:4: index 3 (zero-based) reaches past the 1 binder(s) in scope at bit 2\n\
             00 11110\n   ^\n",
        ),
        (
            &["--from", "blc", "0010\n01 x"],
            "<argument>:2:4: expected `0` or `1`, found 'x'\n01 x\n   ^\n",
        ),
    ];
    for (arguments, expected) in cases {
        let arguments: Vec<&str> =
            ["convert"].into_iter().chain(arguments.iter().copied()).collect();
        assert_eq!(refusal(&arguments), format!("error: {expected}"), "{arguments:?}");
    }
}

#[test]
fn an_empty_term_is_refused_in_every_format() {
    for (format, problem) in [
        ("named", "expected a term"),
        ("de-bruijn-0", "expected a term"),
        ("de-bruijn-1", "expected a term"),
        ("blc", "the term is incomplete at bit 0"),
    ] {
        assert_eq!(
            refusal(&["convert", "--from", format, ""]),
            format!("error: <argument>:1:1: {problem}\n\n^\n"),
            "{format}"
        );
        let from_input = lambda_reading(&["convert", "--from", format], b"");
        assert_eq!(
            from_input.failed(ExitStatus::Refused),
            format!("error: <standard input>:1:1: {problem}\n\n^\n"),
            "{format}"
        );
    }
    let no_bytes = lambda_reading(&["convert", "--from", "blc-bytes"], b"");
    assert_eq!(
        no_bytes.failed(ExitStatus::Refused),
        "error: <standard input>: the term is incomplete at bit 0\n"
    );
}

#[test]
fn packed_bits_may_end_in_padding_and_in_nothing_else() {
    // λx. x is 0010; the rest of its byte is zero bits.
    assert_eq!(lambda_reading(&["convert", "--from", "blc-bytes"], &[0x20]).succeeded(), "λa. a\n");
    for bytes in [&[0x24][..], &[0x20, 0x00]] {
        let trailing = lambda_reading(&["convert", "--from", "blc-bytes"], bytes);
        assert_eq!(
            trailing.failed(ExitStatus::Refused),
            "error: <standard input>: bits remain after the term at bit 4\n",
            "{bytes:?}"
        );
    }
    // Bits written as text are not padded.
    assert!(refusal(&["convert", "--from", "blc", "00100000"]).contains("bits remain"));
}

#[test]
fn text_is_written_up_to_the_limit_and_not_one_byte_past_it() {
    // λa. a is six bytes: the lambda takes two.
    assert_eq!(output(&["convert", "--text-limit", "6", "λx. x"]), "λa. a\n");
    assert_eq!(
        refusal(&["convert", "--text-limit", "5", "λx. x"]),
        "error: the text of the term is 6 bytes long, more than the limit of 5; \
         --text-limit sets the limit\n"
    );
    assert_eq!(output(&["convert", "--text-limit", "unlimited", "λx. x"]), "λa. a\n");
    let indices = ["convert", "--to", "de-bruijn-0", "--text-limit", "3", "λx. x"];
    assert_eq!(
        refusal(&indices),
        "error: the text of the term is 4 bytes long, more than the limit of 3; \
         --text-limit sets the limit\n"
    );
    assert_eq!(output(&["convert", "--to", "de-bruijn-0", "--text-limit", "4", "λx. x"]), "λ 0\n");
}

#[test]
fn bits_are_written_up_to_the_limit_and_not_one_bit_past_it() {
    assert_eq!(output(&["convert", "--to", "blc", "--bit-limit", "4", "λx. x"]), "0010\n");
    assert_eq!(
        refusal(&["convert", "--to", "blc", "--bit-limit", "3", "λx. x"]),
        "error: the encoding of the term is 4 bits long, more than the limit of 3; \
         --bit-limit sets the limit\n"
    );
    let packed = lambda(&["convert", "--to", "blc-bytes", "--bit-limit", "3", "λx. x"]);
    assert!(packed.failed(ExitStatus::Refused).contains("more than the limit of 3"));
    // The limit of the other kind of output does not apply.
    assert_eq!(output(&["convert", "--to", "blc", "--text-limit", "1", "λx. x"]), "0010\n");
}

#[test]
fn a_limit_is_a_whole_number_or_unlimited() {
    for limit in ["many", "-1", "1.5", "", "18446744073709551616"] {
        let argument = format!("--text-limit={limit}");
        let message = usage_error(&["convert", &argument, "λx. x"]);
        assert!(message.contains("is not a limit"), "{limit}: {message}");
        assert!(message.contains("`unlimited`"), "{limit}: {message}");
    }
}

#[test]
fn an_unknown_format_is_answered_with_the_formats_there_are() {
    for option in ["--from", "--to"] {
        assert_eq!(
            usage_error(&["convert", option, "klingon", "λx. x"]),
            format!(
                "error: invalid value 'klingon' for '{option} <FORMAT>'\n  \
                 [possible values: named, de-bruijn-0, de-bruijn-1, blc, blc-bytes]\n\n\
                 For more information, try '--help'.\n"
            )
        );
    }
    // De Bruijn text comes in two conventions, and the user says which.
    assert!(usage_error(&["convert", "--from", "de-bruijn", "λ 0"]).contains("possible values"));
}

#[test]
fn the_result_goes_to_a_file_when_one_is_named() {
    let scratch = Scratch::new("convert-to-a-file");
    let text = scratch.path("two.txt");
    assert_eq!(output(&["convert", "--output", &text, "λf x. f (f x)"]), "");
    assert_eq!(scratch.read("two.txt"), "λa b. a (a b)\n".as_bytes());
    let bytes = scratch.path("two.blc");
    assert_eq!(output(&["convert", "--to", "blc-bytes", "-o", &bytes, "λf x. f (f x)"]), "");
    assert_eq!(scratch.read("two.blc"), TWO_BYTES);
    // `-` is standard output.
    assert_eq!(output(&["convert", "-o", "-", "λx. x"]), "λa. a\n");
}

#[test]
fn a_file_that_cannot_be_written_is_an_output_failure() {
    let scratch = Scratch::new("convert-unwritable");
    let path = scratch.path("no-such-directory/two.txt");
    let message = lambda(&["convert", "-o", &path, "λx. x"]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with(&format!("error: cannot write {path}: ")), "{message}");
}

#[test]
fn a_term_over_its_limit_leaves_an_existing_file_alone() {
    let scratch = Scratch::new("convert-refused");
    let path = scratch.write("kept.txt", b"kept");
    let refused = lambda(&["convert", "-o", &path, "--text-limit", "2", "λx. x"]);
    assert!(refused.failed(ExitStatus::Refused).contains("--text-limit"));
    assert_eq!(scratch.read("kept.txt"), b"kept");
}

#[test]
fn options_that_contradict_each_other_are_usage_errors() {
    assert_eq!(
        usage_error(&["convert", "--from", "blc", "--library", "0010"]),
        "error: --library lends its names to named text, and the term is read as blc\n"
    );
    assert_eq!(
        usage_error(&["convert", "--free-depth", "1", "x"]),
        "error: --free-depth counts the free variables of a format without names; \
         named text needs their names: `--free x,y`\n"
    );
    assert_eq!(
        usage_error(&["convert", "--from", "blc-bytes", "0010"]),
        "error: a term in blc-bytes is bytes, which an argument cannot hold: \
         give it with --file or on standard input\n"
    );
    assert_eq!(
        usage_error(&["convert", "--free", "x,x", "x"]),
        "error: --free: the name `x` is given twice\n"
    );
    assert_eq!(
        usage_error(&["convert", "--free", "1x", "x"]),
        "error: --free: \"1x\" is not a variable name; names are given as `--free x,y`\n"
    );
    assert_eq!(
        usage_error(&["convert", "--from", "de-bruijn-0", "--free-depth", "4294967295", "0"]),
        "error: --free-depth: 4294967295 is more free variables than a term can have \
         (2147483647)\n"
    );
    let both = usage_error(&["convert", "--free", "x", "--free-depth", "1", "x"]);
    assert!(both.contains("'--free <NAMES>' cannot be used with '--free-depth <COUNT>'"), "{both}");
    let extra = usage_error(&["convert", "λx. x", "λy. y"]);
    assert!(extra.contains("unexpected argument 'λy. y'"), "{extra}");
    assert!(usage_error(&["convert", "--no-such-option"]).contains("unexpected argument"));
}
