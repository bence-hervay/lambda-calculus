//! A backtracking matcher for the constructs the patterns use, which is
//! what a regular-expression engine with leftmost-first alternation and
//! greedy repetition means by a match, written plainly.

use crate::components::text::split::CharacterClass;

/// A pattern, built from the constructs the patterns of the split use.
pub(super) enum Pattern {
    /// One character.
    Literal(char),
    /// Any one character that passes the test.
    Class(fn(char) -> bool),
    /// Any one of the characters.
    AnyOf(&'static [char]),
    /// The patterns one after another.
    Sequence(Vec<Pattern>),
    /// The first of the patterns that leads to a match.
    Alternation(Vec<Pattern>),
    /// The pattern or nothing, the pattern tried first.
    Optional(Box<Pattern>),
    /// The pattern once or more, as many times as possible tried first.
    OneOrMore(Box<Pattern>),
    /// Nothing, where the next character, if any, fails the test.
    NotFollowedBy(fn(char) -> bool),
}

impl Pattern {
    /// Offers `then` every end of a match of the pattern that starts at
    /// `position`, in the order an engine tries them, until `then`
    /// accepts one; whether it did.
    fn ends(&self, text: &[char], position: usize, then: &mut dyn FnMut(usize) -> bool) -> bool {
        match self {
            Self::Literal(expected) => text.get(position) == Some(expected) && then(position + 1),
            Self::Class(test) => {
                text.get(position).is_some_and(|&character| test(character)) && then(position + 1)
            }
            Self::AnyOf(characters) => {
                text.get(position).is_some_and(|character| characters.contains(character))
                    && then(position + 1)
            }
            Self::Sequence(parts) => sequence(parts, text, position, then),
            Self::Alternation(options) => {
                options.iter().any(|option| option.ends(text, position, &mut *then))
            }
            Self::Optional(inner) => inner.ends(text, position, &mut *then) || then(position),
            Self::OneOrMore(inner) => repeated(inner, text, position, then),
            Self::NotFollowedBy(test) => {
                !text.get(position).is_some_and(|&character| test(character)) && then(position)
            }
        }
    }

    /// The end of the match that starts at `position`, if any.
    fn match_end(&self, text: &[char], position: usize) -> Option<usize> {
        let mut found = None;
        self.ends(text, position, &mut |end| {
            found = Some(end);
            true
        });
        found
    }

    /// The pieces of `text` as an engine cuts it, one match after the
    /// other, each starting where the one before ended.
    ///
    /// # Panics
    ///
    /// Panics where nothing matches, or only the empty text: the patterns
    /// of the split match at every position.
    pub(super) fn pieces(&self, text: &str) -> Vec<String> {
        let characters: Vec<char> = text.chars().collect();
        let mut pieces = Vec::new();
        let mut position = 0;
        while position < characters.len() {
            let end = self.match_end(&characters, position).expect("the pattern matches");
            assert!(end > position, "the pattern matches something");
            pieces.push(characters[position..end].iter().collect());
            position = end;
        }
        pieces
    }
}

/// Offers `then` every end of `parts` matched one after another.
fn sequence(
    parts: &[Pattern],
    text: &[char],
    position: usize,
    then: &mut dyn FnMut(usize) -> bool,
) -> bool {
    match parts.split_first() {
        None => then(position),
        Some((first, rest)) => {
            first.ends(text, position, &mut |after| sequence(rest, text, after, &mut *then))
        }
    }
}

/// Offers `then` every end of `inner` matched once or more, the most
/// repetitions first.
fn repeated(
    inner: &Pattern,
    text: &[char],
    position: usize,
    then: &mut dyn FnMut(usize) -> bool,
) -> bool {
    inner.ends(text, position, &mut |after| {
        (after > position && repeated(inner, text, after, &mut *then)) || then(after)
    })
}

fn letter(character: char) -> bool {
    CharacterClass::of(character) == CharacterClass::Letter
}

fn number(character: char) -> bool {
    CharacterClass::of(character) == CharacterClass::Number
}

fn white_space(character: char) -> bool {
    CharacterClass::of(character) == CharacterClass::WhiteSpace
}

fn not_white_space(character: char) -> bool {
    !white_space(character)
}

fn other(character: char) -> bool {
    CharacterClass::of(character) == CharacterClass::Other
}

fn newline(character: char) -> bool {
    matches!(character, '\r' | '\n')
}

/// `[^\r\n\p{L}\p{N}]`
fn before_letters(character: char) -> bool {
    !newline(character) && !letter(character) && !number(character)
}

/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
pub(super) fn gpt2() -> Pattern {
    use Pattern::{Alternation, Class, Literal, NotFollowedBy, OneOrMore, Optional, Sequence};
    let contraction = |ending: &str| {
        Sequence(std::iter::once(Literal('\'')).chain(ending.chars().map(Literal)).collect())
    };
    let spaced_run = |test: fn(char) -> bool| {
        Sequence(vec![Optional(Box::new(Literal(' '))), OneOrMore(Box::new(Class(test)))])
    };
    Alternation(vec![
        contraction("s"),
        contraction("t"),
        contraction("re"),
        contraction("ve"),
        contraction("m"),
        contraction("ll"),
        contraction("d"),
        spaced_run(letter),
        spaced_run(number),
        spaced_run(other),
        Sequence(vec![OneOrMore(Box::new(Class(white_space))), NotFollowedBy(not_white_space)]),
        OneOrMore(Box::new(Class(white_space))),
    ])
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// Without case, a letter of a contraction is itself in either case, and
/// `s` is also `ſ`, which Unicode folds to it.
pub(super) fn llama3() -> Pattern {
    use Pattern::{
        Alternation, AnyOf, Class, Literal, NotFollowedBy, OneOrMore, Optional, Sequence,
    };
    let caseless = |letter: char| -> Pattern {
        AnyOf(match letter {
            's' => &['s', 'S', 'ſ'],
            't' => &['t', 'T'],
            'r' => &['r', 'R'],
            'e' => &['e', 'E'],
            'v' => &['v', 'V'],
            'm' => &['m', 'M'],
            'l' => &['l', 'L'],
            'd' => &['d', 'D'],
            _ => unreachable!("a letter of a contraction"),
        })
    };
    let contraction = |ending: &str| {
        Sequence(std::iter::once(Literal('\'')).chain(ending.chars().map(caseless)).collect())
    };
    let optional = |pattern: Pattern| Optional(Box::new(pattern));
    let some = |pattern: Pattern| OneOrMore(Box::new(pattern));
    Alternation(vec![
        contraction("s"),
        contraction("t"),
        contraction("re"),
        contraction("ve"),
        contraction("m"),
        contraction("ll"),
        contraction("d"),
        Sequence(vec![optional(Class(before_letters)), some(Class(letter))]),
        Sequence(vec![
            Class(number),
            optional(Sequence(vec![Class(number), optional(Class(number))])),
        ]),
        Sequence(vec![optional(Literal(' ')), some(Class(other)), optional(some(Class(newline)))]),
        Sequence(vec![optional(some(Class(white_space))), some(Class(newline))]),
        Sequence(vec![some(Class(white_space)), NotFollowedBy(not_white_space)]),
        some(Class(white_space)),
    ])
}

#[test]
fn the_matcher_backtracks_into_a_repetition_for_a_lookahead() {
    let pattern = gpt2();
    assert_eq!(pattern.pieces("a   b"), ["a", "  ", " b"]);
    assert_eq!(pattern.pieces("a \t"), ["a", " \t"]);
    assert_eq!(pattern.pieces("it's"), ["it", "'s"]);
}

#[test]
fn the_matcher_tries_alternatives_in_order_and_repeats_greedily() {
    use Pattern::{Alternation, Literal, OneOrMore, Optional, Sequence};
    let pattern = Alternation(vec![
        Sequence(vec![Literal('a'), Literal('b')]),
        Sequence(vec![Optional(Box::new(Literal('a'))), OneOrMore(Box::new(Literal('a')))]),
        Literal('b'),
    ]);
    assert_eq!(pattern.pieces("abaaab"), ["ab", "aaa", "b"]);
    // The optional takes a lone `a` first, the repetition then finds
    // nothing, and the optional gives the `a` up to the repetition.
    assert_eq!(pattern.pieces("a"), ["a"]);
}
