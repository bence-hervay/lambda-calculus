//! The words of a line: bare words and quoted texts, each with its span.

use std::borrow::Cow;

use lambda_syntax::Span;

use super::error::{StoryboardError, StoryboardErrorKind};

/// One word of a line of a storyboard.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Word<'source> {
    /// The word, or the text between the quotes with its escapes undone.
    pub(crate) text: Cow<'source, str>,
    /// Where it stands, quotes included.
    pub(crate) span: Span,
    /// Whether it was quoted: a quoted text is never a keyword.
    pub(crate) quoted: bool,
}

/// The lines of `text`, which starts at byte `offset` of its source, each
/// with the offset it starts at.
pub(crate) fn lines(text: &str, offset: u32) -> impl Iterator<Item = (&str, u32)> {
    let mut start = 0usize;
    text.split('\n').map(move |line| {
        let at = offset.saturating_add(u32::try_from(start).unwrap_or(u32::MAX));
        start += line.len() + 1;
        (line.strip_suffix('\r').unwrap_or(line), at)
    })
}

/// The words of `line`, which starts at byte `offset` of its source; a
/// word that starts with `--` begins a comment that runs to the end of the
/// line.
///
/// A quoted text runs from `"` to the next `"` not after a backslash; in
/// it, `\"` stands for a quote and `\\` for a backslash.
pub(crate) fn words(line: &str, offset: u32) -> Result<Vec<Word<'_>>, StoryboardError> {
    let span = |start: usize, end: usize| {
        let at = |index: usize| offset.saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
        Span::new(at(start), at(end))
    };
    let mut words = Vec::new();
    let bytes = line.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index].is_ascii_whitespace() {
            index += 1;
            continue;
        }
        if line[index..].starts_with("--") {
            break;
        }
        if bytes[index] == b'"' {
            let start = index;
            index += 1;
            let mut text = String::new();
            let mut closed = false;
            while index < bytes.len() {
                match bytes[index] {
                    b'"' => {
                        closed = true;
                        index += 1;
                        break;
                    }
                    b'\\' if matches!(bytes.get(index + 1), Some(b'"' | b'\\')) => {
                        text.push(char::from(bytes[index + 1]));
                        index += 2;
                    }
                    _ => {
                        let character =
                            line[index..].chars().next().expect("index is on a character");
                        text.push(character);
                        index += character.len_utf8();
                    }
                }
            }
            if !closed {
                return Err(StoryboardError::new(
                    StoryboardErrorKind::UnterminatedText,
                    span(start, line.len()),
                ));
            }
            words.push(Word { text: Cow::Owned(text), span: span(start, index), quoted: true });
            continue;
        }
        let start = index;
        while index < bytes.len() && !bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        words.push(Word {
            text: Cow::Borrowed(&line[start..index]),
            span: span(start, index),
            quoted: false,
        });
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(line: &str) -> Vec<String> {
        words(line, 0).unwrap().into_iter().map(|word| word.text.into_owned()).collect()
    }

    #[test]
    fn words_are_split_at_white_space_and_comments_end_the_line() {
        assert_eq!(texts("  steps each 0.5s   -- one a half second"), ["steps", "each", "0.5s"]);
        assert_eq!(texts("-- nothing"), Vec::<String>::new());
    }

    #[test]
    fn a_quoted_text_is_one_word_with_its_escapes_undone() {
        let found = words(r#"caption "a \"λ\" here" top"#, 10).unwrap();
        assert_eq!(found[1].text, r#"a "λ" here"#);
        assert!(found[1].quoted);
        assert_eq!(found[1].span, Span::new(18, 33));
        assert_eq!(found[2].text, "top");
    }

    #[test]
    fn a_quoted_text_may_hold_what_would_be_a_comment() {
        assert_eq!(texts(r#"term "λx. x -- not a comment""#), ["term", "λx. x -- not a comment"]);
    }

    #[test]
    fn an_unclosed_quote_is_an_error_at_the_quote() {
        let error = words(r#"caption "never closed"#, 4).unwrap_err();
        assert_eq!(error.kind, StoryboardErrorKind::UnterminatedText);
        assert_eq!(error.span, Span::new(12, 25));
    }

    #[test]
    fn lines_know_their_offsets_and_drop_carriage_returns() {
        let found: Vec<_> = lines("a\r\nbc\nd", 5).collect();
        assert_eq!(found, [("a", 5), ("bc", 8), ("d", 11)]);
    }
}
