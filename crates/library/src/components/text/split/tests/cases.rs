//! Cases worked out by hand from the patterns, each also checked against
//! the matcher.

use super::matcher::{gpt2, llama3};
use super::pieces;
use crate::components::text::split::SplitStep;

/// Text and the pieces GPT-2's pattern cuts it into.
const GPT2_CASES: &[(&str, &[&str])] = &[
    ("", &[]),
    ("Hello, world!", &["Hello", ",", " world", "!"]),
    // Contractions, in lower case only, wherever an apostrophe stands.
    ("it's", &["it", "'s"]),
    ("we'll they've I'd you're", &["we", "'ll", " they", "'ve", " I", "'d", " you", "'re"]),
    ("'sam", &["'s", "am"]),
    ("IT'S", &["IT", "'", "S"]),
    ("''s", &["''", "s"]),
    (" 's", &[" '", "s"]),
    ("'", &["'"]),
    ("don't", &["don", "'t"]),
    // An optional space, the space alone, before a run of one class.
    (" 123 abc !!", &[" 123", " abc", " !!"]),
    ("3.14", &["3", ".", "14"]),
    ("x+=1", &["x", "+=", "1"]),
    ("\u{a0}x", &["\u{a0}", "x"]),
    ("\tfoo", &["\t", "foo"]),
    // White space: to the end of the text, or all but its last character.
    ("foo   ", &["foo", "   "]),
    ("  foo", &[" ", " foo"]),
    ("a   b", &["a", "  ", " b"]),
    ("a \tb", &["a", " ", "\t", "b"]),
    ("x\n\ny", &["x", "\n", "\n", "y"]),
    ("line\r\n", &["line", "\r\n"]),
    (" ", &[" "]),
    ("\u{3000}\u{3000}中文", &["\u{3000}", "\u{3000}", "中文"]),
    // Marks are no letters: decomposed text breaks at them.
    ("e\u{301}t\u{e9}", &["e", "\u{301}", "t\u{e9}"]),
    ("😀😀 ok", &["😀😀", " ok"]),
    ("٣٤ ½", &["٣٤", " ½"]),
];

#[test]
fn gpt2_cuts_the_cases_as_worked_out_and_as_the_matcher_does() {
    let pattern = gpt2();
    for &(text, expected) in GPT2_CASES {
        assert_eq!(pieces(&[SplitStep::Gpt2], text), expected, "{text:?}");
        assert_eq!(pattern.pieces(text), expected, "the matcher on {text:?}");
    }
}

/// Text and the pieces the pattern of Llama 3 cuts it into. The cases of
/// contractions and line breaks were also cut by the reference's
/// `tokenizers` 0.23.3, with a `Split` of the pattern, and agree.
const LLAMA3_CASES: &[(&str, &[&str])] = &[
    ("", &[]),
    ("Hello, world!", &["Hello", ",", " world", "!"]),
    // Contractions in either case.
    ("it's", &["it", "'s"]),
    ("IT'S", &["IT", "'S"]),
    ("'REally", &["'RE", "ally"]),
    ("x'VEy", &["x", "'VE", "y"]),
    ("it'LL", &["it", "'LL"]),
    ("'m's", &["'m", "'s"]),
    ("''s", &["''", "s"]),
    // Without case `ſ`, the long s, is `s`: `'ſ` is a contraction.
    ("'ſam", &["'ſ", "am"]),
    ("'ſx", &["'ſ", "x"]),
    // A letter that folds to two letters is not taken apart.
    ("'ﬆa", &["'ﬆa"]),
    ("'İx", &["'İx"]),
    // Letters after one character that is no letter, number or line break.
    ("'hello", &["'hello"]),
    ("\tfoo", &["\tfoo"]),
    ("\u{a0}word", &["\u{a0}word"]),
    ("\u{3000}x", &["\u{3000}x"]),
    ("a\u{85}b", &["a", "\u{85}b"]),
    ("\nfoo", &["\n", "foo"]),
    ("3rd", &["3", "rd"]),
    // Numbers in threes.
    (" 2024", &[" ", "202", "4"]),
    ("12345", &["123", "45"]),
    ("٣٤½", &["٣٤½"]),
    // Other characters after an optional space, with the line breaks after them.
    ("..'s", &["..'", "s"]),
    (" .,\n", &[" .,\n"]),
    (".\n\nabc", &[".\n\n", "abc"]),
    ("a\t.b", &["a", "\t", ".b"]),
    // White space up to its last line break.
    (" \n\t x", &[" \n", "\t", " x"]),
    ("x  \r\n  y", &["x", "  \r\n", " ", " y"]),
    ("a\r\n\r\nb", &["a", "\r\n\r\n", "b"]),
    ("\n\n x", &["\n\n", " x"]),
    (" \r", &[" \r"]),
    // Other white space: to the end, or all but its last character.
    (" \u{2028} x", &[" \u{2028}", " x"]),
    ("foo   ", &["foo", "   "]),
    ("a   b", &["a", "  ", " b"]),
];

#[test]
fn llama3_cuts_the_cases_as_worked_out_and_as_the_matcher_does() {
    let pattern = llama3();
    for &(text, expected) in LLAMA3_CASES {
        assert_eq!(pieces(&[SplitStep::Llama3], text), expected, "{text:?}");
        assert_eq!(pattern.pieces(text), expected, "the matcher on {text:?}");
    }
}

#[test]
fn the_long_s_makes_a_contraction_without_case_and_not_with_it() {
    // `ſ` folds to `s` in Unicode: the pattern of Llama 3 matches without
    // case, and that of GPT-2 does not.
    assert_eq!(pieces(&[SplitStep::Llama3], "it'ſ"), ["it", "'ſ"]);
    assert_eq!(pieces(&[SplitStep::Gpt2], "it'ſ"), ["it", "'", "ſ"]);
}

#[test]
fn digits_cuts_off_every_number_and_leaves_the_rest_whole() {
    let cases: &[(&str, &[&str])] = &[
        ("", &[]),
        ("abc", &["abc"]),
        ("2025", &["2", "0", "2", "5"]),
        ("a1b22", &["a", "1", "b", "2", "2"]),
        (" ½ ", &[" ", "½", " "]),
        ("x\u{11de0}y", &["x", "\u{11de0}", "y"]),
        ("Ⅻ٣", &["Ⅻ", "٣"]),
    ];
    for &(text, expected) in cases {
        assert_eq!(pieces(&[SplitStep::Digits], text), expected, "{text:?}");
    }
}

#[test]
fn smollm2_cuts_off_digits_and_then_cuts_by_the_pattern() {
    let steps = [SplitStep::Digits, SplitStep::Gpt2];
    let cases: &[(&str, &[&str])] = &[
        (" 123", &[" ", "1", "2", "3"]),
        ("In 1999, 3.5%", &["In", " ", "1", "9", "9", "9", ",", " ", "3", ".", "5", "%"]),
        ("x\u{11de0}y", &["x", "\u{11de0}", "y"]),
        ("it's 2", &["it", "'s", " ", "2"]),
        ("a  1", &["a", "  ", "1"]),
    ];
    for &(text, expected) in cases {
        assert_eq!(pieces(&steps, text), expected, "{text:?}");
    }
}

#[test]
fn steps_have_names_for_the_command_line() {
    assert_eq!(SplitStep::ALL, [SplitStep::Digits, SplitStep::Gpt2, SplitStep::Llama3]);
    assert_eq!("gpt2".parse(), Ok(SplitStep::Gpt2));
    assert_eq!("llama3".parse(), Ok(SplitStep::Llama3));
    assert_eq!(SplitStep::Digits.to_string(), "digits");
    assert!("llama2".parse::<SplitStep>().is_err());
}
