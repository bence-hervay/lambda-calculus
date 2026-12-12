//! Numbers of tokens as text: decimal, separated by white space, as
//! `lambda tokens encode` writes them and `lambda tokens decode` reads them.

use std::fmt;
use std::io::{self, Write};

use lambda_library::{TokenId, Vocabulary};
use lambda_syntax::Span;

/// A list of tokens that was refused, and where.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IdError {
    /// What is wrong.
    pub kind: IdErrorKind,
    /// Where in the text.
    pub span: Span,
}

/// The ways a list of tokens can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum IdErrorKind {
    /// A word that is not a number in decimal digits.
    NotANumber,
    /// A number past the largest number of a token.
    TooLarge,
    /// A number that is no token of the vocabulary.
    NoToken {
        /// The number.
        token: TokenId,
        /// How many tokens the vocabulary has.
        tokens: usize,
    },
    /// A text whose places do not fit a [`Span`]. The span is the start of
    /// the text.
    SourceTooLarge,
}

impl IdError {
    /// The error together with the line it is in: its location, the
    /// message, and the excerpt.
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
    }
}

impl fmt::Display for IdErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotANumber => formatter.write_str(
                "not a number of a token: they are written in decimal digits, separated by \
                 white space",
            ),
            Self::TooLarge => {
                write!(formatter, "a number past {}, the largest of a token", u32::MAX)
            }
            Self::NoToken { token, tokens } => write!(
                formatter,
                "the vocabulary has no token {token}: it has {tokens} tokens, numbered from 0"
            ),
            Self::SourceTooLarge => {
                write!(formatter, "a list of tokens longer than {} bytes", u32::MAX)
            }
        }
    }
}

/// The tokens written in `text`, which must all be tokens of `vocabulary`.
///
/// # Errors
///
/// Fails at the first word that is no number, a number too large, or a
/// number that is no token of `vocabulary`.
pub fn read(text: &str, vocabulary: &Vocabulary) -> Result<Vec<TokenId>, IdError> {
    read_within(text, vocabulary, u32::MAX as usize)
}

/// [`read`], on a text of at most `longest` bytes, so that the limit can
/// be tested on a short text.
fn read_within(
    text: &str,
    vocabulary: &Vocabulary,
    longest: usize,
) -> Result<Vec<TokenId>, IdError> {
    if text.len() > longest {
        return Err(IdError { kind: IdErrorKind::SourceTooLarge, span: Span::empty(0) });
    }
    let mut tokens = Vec::new();
    let mut rest = text;
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            return Ok(tokens);
        }
        let length = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        let (word, after) = trimmed.split_at(length);
        // Every offset is within the text, which fits a span.
        let start = u32::try_from(text.len() - trimmed.len()).unwrap_or(u32::MAX);
        let span =
            Span::new(start, start.saturating_add(u32::try_from(length).unwrap_or(u32::MAX)));
        let refused = |kind| IdError { kind, span };
        if !word.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(refused(IdErrorKind::NotANumber));
        }
        let token = TokenId::new(word.parse::<u32>().map_err(|_| refused(IdErrorKind::TooLarge))?);
        if vocabulary.entry(token).is_none() {
            let tokens = vocabulary.token_count();
            return Err(refused(IdErrorKind::NoToken { token, tokens }));
        }
        tokens.push(token);
        rest = after;
    }
}

/// Writes `tokens` on one line, in decimal, separated by spaces.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write(tokens: &[TokenId], writer: &mut dyn Write) -> io::Result<()> {
    let mut separator = "";
    for token in tokens {
        write!(writer, "{separator}{token}")?;
        separator = " ";
    }
    writeln!(writer)
}

#[cfg(test)]
mod tests {
    use lambda_library::components::text::token::{Entry, Shortcut, Start};

    use super::*;

    /// The vocabulary of the 256 bytes, as texts.
    fn bytes() -> Vocabulary {
        let entries = (0..=u8::MAX)
            .map(|byte| Entry::Text {
                bytes: vec![byte],
                rank: lambda_library::components::text::token::Rank::new(byte.into()),
            })
            .collect();
        Vocabulary::new(entries, Start::Bytes, Shortcut::Never).unwrap()
    }

    fn refused(text: &str) -> IdError {
        read(text, &bytes()).unwrap_err()
    }

    #[test]
    fn tokens_are_read_as_they_are_written() {
        let tokens: Vec<TokenId> = [0, 97, 255, 10].into_iter().map(TokenId::new).collect();
        let mut written = Vec::new();
        write(&tokens, &mut written).unwrap();
        assert_eq!(written, b"0 97 255 10\n");
        let text = String::from_utf8(written).unwrap();
        assert_eq!(read(&text, &bytes()), Ok(tokens));
        assert_eq!(read(" \n\t1\r\n\n2   3\u{2003}4", &bytes()).map(|tokens| tokens.len()), Ok(4));
        assert_eq!(read("", &bytes()), Ok(Vec::new()));
        let mut written = Vec::new();
        write(&[], &mut written).unwrap();
        assert_eq!(written, b"\n");
    }

    #[test]
    fn a_word_that_is_no_number_is_refused_at_its_place() {
        for (text, word) in
            [("1 x 2", "x"), ("1\n+2", "+2"), ("-1", "-1"), ("1 2,3", "2,3"), ("٣", "٣")]
        {
            let start = u32::try_from(text.find(word).unwrap()).unwrap();
            let end = start + u32::try_from(word.len()).unwrap();
            let expected = IdError { kind: IdErrorKind::NotANumber, span: Span::new(start, end) };
            assert_eq!(refused(text), expected, "{text}");
        }
    }

    #[test]
    fn a_number_past_the_tokens_is_refused_at_its_place() {
        let error = refused("1 4294967296");
        assert_eq!(error, IdError { kind: IdErrorKind::TooLarge, span: Span::new(2, 12) });
        let error = refused("1\n  256");
        let kind = IdErrorKind::NoToken { token: TokenId::new(256), tokens: 256 };
        assert_eq!(error, IdError { kind, span: Span::new(4, 7) });
        assert_eq!(
            error.render("1\n  256"),
            "2:3: the vocabulary has no token 256: it has 256 tokens, numbered from 0\n  256\n  ^^^"
        );
        let error = refused("4294967295");
        assert!(matches!(error.kind, IdErrorKind::NoToken { .. }), "{error:?}");
    }

    #[test]
    fn a_text_too_long_for_its_places_is_refused() {
        assert_eq!(
            read_within("1 2 3", &bytes(), 4),
            Err(IdError { kind: IdErrorKind::SourceTooLarge, span: Span::empty(0) })
        );
        assert_eq!(read_within("1 2", &bytes(), 3).map(|tokens| tokens.len()), Ok(2));
        assert_eq!(
            IdErrorKind::SourceTooLarge.to_string(),
            "a list of tokens longer than 4294967295 bytes"
        );
    }
}
