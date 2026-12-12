//! What a name is.
//!
//! The lexer reads names with these functions and with nothing else, so a
//! text is a name here exactly when the parsers read it as one variable.

/// Names start with a letter or an underscore. `λ` is a letter to Unicode but
/// is reserved for the lambda symbol.
pub(super) fn is_name_start(character: char) -> bool {
    (character.is_alphabetic() || character == '_') && character != 'λ'
}

/// Names continue with letters, digits, underscores and primes.
fn is_name_continue(character: char) -> bool {
    (character.is_alphanumeric() || character == '_' || character == '\'') && character != 'λ'
}

/// The length in bytes of the longest run of name characters at the start of
/// `text`: a name if it starts like one, otherwise the digits and letters of
/// a number, well-formed or not.
pub(super) fn word_length(text: &str) -> usize {
    text.char_indices()
        .find(|&(_, character)| !is_name_continue(character))
        .map_or(text.len(), |(offset, _)| offset)
}

/// The length in bytes of the name `text` starts with; zero if it does not
/// start with a name.
pub(crate) fn name_length(text: &str) -> usize {
    if text.chars().next().is_some_and(is_name_start) { word_length(text) } else { 0 }
}

/// Whether `text` is a name: what the named notation reads as exactly one
/// variable, and so what a binder, a free variable or a definition can be
/// called.
///
/// A name starts with a letter or an underscore and continues with letters,
/// digits, underscores and primes. Letters are those of any alphabet, except
/// that `λ` is the lambda symbol and never part of a name.
///
/// ```
/// use lambda_syntax::named::is_name;
///
/// assert!(is_name("x"));
/// assert!(is_name("is_zero'"));
/// assert!(is_name("größe"));
/// assert!(!is_name("2x"));
/// assert!(!is_name("x y"));
/// assert!(!is_name("λ"));
/// assert!(!is_name(""));
/// ```
#[must_use]
pub fn is_name(text: &str) -> bool {
    !text.is_empty() && name_length(text) == text.len()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::super::{Lexer, TokenKind};
    use super::*;

    /// Whether the lexer reads `text` as one identifier and nothing else:
    /// the definition `is_name` has to agree with.
    fn lexes_as_one_identifier(text: &str) -> bool {
        let Ok(mut lexer) = Lexer::new(text) else {
            return false;
        };
        let first = lexer.next();
        let second = lexer.next();
        matches!(
            (first, second),
            (Ok(Some(token)), Ok(None)) if token.kind == TokenKind::Identifier(text)
        )
    }

    #[test]
    fn names_are_what_the_lexer_reads_as_one_identifier() {
        let names = ["x", "is_zero", "_", "_1", "x'", "x''", "größe", "変数", "a1b2", "Church"];
        for name in names {
            assert!(is_name(name), "{name:?}");
            assert!(lexes_as_one_identifier(name), "{name:?}");
            assert_eq!(name_length(name), name.len(), "{name:?}");
        }
        let others = [
            "", "1x", "12", "'x", "x y", "x.y", "x-y", "λ", "λx", "xλ", "x=", "(x)", " x", "x ",
            "x\n", "a→b", "--", "x--y", "\\x",
        ];
        for other in others {
            assert!(!is_name(other), "{other:?}");
            assert!(!lexes_as_one_identifier(other), "{other:?}");
        }
    }

    #[test]
    fn the_name_at_the_start_of_a_text_ends_where_the_lexer_ends_it() {
        assert_eq!(name_length("not = λp. p"), 3);
        assert_eq!(name_length("x'=y"), 2);
        assert_eq!(name_length("größe λ"), "größe".len());
        assert_eq!(name_length("xλy"), 1);
        assert_eq!(name_length("a-b"), 1);
        assert_eq!(name_length("a--b"), 1);
        assert_eq!(name_length("12ab"), 0, "a number is not a name, though it is a word");
        assert_eq!(word_length("12ab"), 4);
        assert_eq!(name_length(" x"), 0);
        assert_eq!(name_length("λx"), 0);
        assert_eq!(name_length(""), 0);
    }

    proptest! {
        #[test]
        fn the_predicate_agrees_with_the_lexer_on_any_text(text in r"[λ\\.()a-cA-Zäñ0-2 \n'_=-]{0,6}") {
            prop_assert_eq!(is_name(&text), lexes_as_one_identifier(&text), "{:?}", text);
        }

        #[test]
        fn the_predicate_agrees_with_the_lexer_on_any_unicode(text in r"\PC{0,4}") {
            prop_assert_eq!(is_name(&text), lexes_as_one_identifier(&text), "{:?}", text);
        }

        #[test]
        fn the_name_a_text_starts_with_is_the_first_token_of_the_lexer(text in r"[λ\\.()a-c0-2 '_-]{0,8}") {
            let mut lexer = Lexer::new(&text).unwrap();
            let length = name_length(&text);
            if length > 0 {
                let token = lexer.next().unwrap().expect("a name is a token");
                prop_assert_eq!(token.kind, TokenKind::Identifier(&text[..length]));
            } else if let Ok(Some(token)) = lexer.next() {
                let leads = token.span.start == 0;
                prop_assert!(!(leads && matches!(token.kind, TokenKind::Identifier(_))));
            }
        }
    }
}
