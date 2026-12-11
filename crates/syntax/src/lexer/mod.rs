//! Splits source text into tokens.

mod token;

pub(crate) use self::token::{Token, TokenKind};
use crate::error::{SyntaxError, SyntaxErrorKind};
use crate::source::Span;

/// A token stream with one token of lookahead.
///
/// Whitespace separates tokens and is otherwise ignored, as are comments,
/// which run from `--` to the end of the line.
pub(crate) struct Lexer<'source> {
    source: &'source str,
    offset: usize,
    peeked: Option<Option<Token<'source>>>,
}

impl<'source> Lexer<'source> {
    /// Starts lexing `source`.
    pub(crate) fn new(source: &'source str) -> Result<Self, SyntaxError> {
        if u32::try_from(source.len()).is_err() {
            return Err(SyntaxError::new(SyntaxErrorKind::SourceTooLarge, Span::empty(0)));
        }
        Ok(Self { source, offset: 0, peeked: None })
    }

    /// The empty span at the end of the source.
    pub(crate) fn end_span(&self) -> Span {
        Span::empty(self.position(self.source.len()))
    }

    /// The next token without consuming it, or `None` at the end.
    pub(crate) fn peek(&mut self) -> Result<Option<Token<'source>>, SyntaxError> {
        if let Some(peeked) = self.peeked {
            return Ok(peeked);
        }
        let token = self.scan()?;
        self.peeked = Some(token);
        Ok(token)
    }

    /// Consumes and returns the next token, or `None` at the end.
    pub(crate) fn next(&mut self) -> Result<Option<Token<'source>>, SyntaxError> {
        match self.peeked.take() {
            Some(peeked) => Ok(peeked),
            None => self.scan(),
        }
    }

    fn scan(&mut self) -> Result<Option<Token<'source>>, SyntaxError> {
        self.skip_trivia();
        let rest = &self.source[self.offset..];
        let Some(first) = rest.chars().next() else {
            return Ok(None);
        };
        let start = self.offset;
        let kind = match first {
            'λ' | '\\' => self.single(first, TokenKind::Lambda),
            '.' => self.single(first, TokenKind::Dot),
            '(' => self.single(first, TokenKind::LeftParenthesis),
            ')' => self.single(first, TokenKind::RightParenthesis),
            _ if first.is_ascii_digit() => {
                let word = self.word(rest);
                if !word.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(self.error(SyntaxErrorKind::MalformedNumber, start, word.len()));
                }
                TokenKind::Number(word)
            }
            _ if is_identifier_start(first) => TokenKind::Identifier(self.word(rest)),
            _ => {
                let kind = SyntaxErrorKind::UnexpectedCharacter(first);
                return Err(self.error(kind, start, first.len_utf8()));
            }
        };
        Ok(Some(Token { kind, span: Span::new(self.position(start), self.position(self.offset)) }))
    }

    /// Consumes a one-character token.
    fn single(&mut self, character: char, kind: TokenKind<'source>) -> TokenKind<'source> {
        self.offset += character.len_utf8();
        kind
    }

    /// Consumes the longest run of name characters at the start of `rest`.
    fn word(&mut self, rest: &'source str) -> &'source str {
        let length = rest
            .char_indices()
            .find(|&(_, character)| !is_identifier_continue(character))
            .map_or(rest.len(), |(offset, _)| offset);
        self.offset += length;
        &rest[..length]
    }

    fn skip_trivia(&mut self) {
        loop {
            let rest = &self.source[self.offset..];
            let trimmed = rest.trim_start();
            self.offset += rest.len() - trimmed.len();
            if !trimmed.starts_with("--") {
                return;
            }
            self.offset += trimmed.find('\n').unwrap_or(trimmed.len());
        }
    }

    fn error(&self, kind: SyntaxErrorKind, start: usize, length: usize) -> SyntaxError {
        SyntaxError::new(kind, Span::new(self.position(start), self.position(start + length)))
    }

    /// A byte offset as a span coordinate; the constructor checked that the
    /// whole source fits.
    fn position(&self, offset: usize) -> u32 {
        u32::try_from(offset).expect("source length was checked to fit in u32")
    }
}

/// Names start with a letter or an underscore. `λ` is a letter to Unicode but
/// is reserved for the lambda symbol.
fn is_identifier_start(character: char) -> bool {
    (character.is_alphabetic() || character == '_') && character != 'λ'
}

/// Names continue with letters, digits, underscores and primes.
fn is_identifier_continue(character: char) -> bool {
    (character.is_alphanumeric() || character == '_' || character == '\'') && character != 'λ'
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(source: &str) -> Result<Vec<TokenKind<'_>>, SyntaxError> {
        let mut lexer = Lexer::new(source)?;
        let mut kinds = Vec::new();
        while let Some(token) = lexer.next()? {
            kinds.push(token.kind);
        }
        Ok(kinds)
    }

    #[test]
    fn every_token_kind_is_recognised() {
        use TokenKind::{Dot, Identifier, Lambda, LeftParenthesis, Number, RightParenthesis};
        assert_eq!(
            kinds("λx.(\\y' . x_1 42)"),
            Ok(vec![
                Lambda,
                Identifier("x"),
                Dot,
                LeftParenthesis,
                Lambda,
                Identifier("y'"),
                Dot,
                Identifier("x_1"),
                Number("42"),
                RightParenthesis,
            ])
        );
    }

    #[test]
    fn the_lambda_symbol_never_joins_a_name() {
        use TokenKind::{Identifier, Lambda};
        assert_eq!(kinds("λλxλ"), Ok(vec![Lambda, Lambda, Identifier("x"), Lambda]));
        assert_eq!(kinds("xλy"), Ok(vec![Identifier("x"), Lambda, Identifier("y")]));
    }

    #[test]
    fn whitespace_and_comments_are_skipped() {
        use TokenKind::Identifier;
        assert_eq!(
            kinds("  a -- first\n\t-- only a comment\n b--no space needed\n"),
            Ok(vec![Identifier("a"), Identifier("b")])
        );
        assert_eq!(kinds(""), Ok(vec![]));
        assert_eq!(kinds("  \n -- nothing"), Ok(vec![]));
    }

    #[test]
    fn names_may_use_any_alphabet() {
        assert_eq!(kinds("größe"), Ok(vec![TokenKind::Identifier("größe")]));
        assert_eq!(kinds("変数"), Ok(vec![TokenKind::Identifier("変数")]));
    }

    #[test]
    fn spans_are_byte_ranges() {
        let mut lexer = Lexer::new("λx. yz").unwrap();
        let spans: Vec<Span> =
            std::iter::from_fn(|| lexer.next().unwrap()).map(|token| token.span).collect();
        assert_eq!(spans, [Span::new(0, 2), Span::new(2, 3), Span::new(3, 4), Span::new(5, 7)]);
        assert_eq!(lexer.end_span(), Span::empty(7));
    }

    #[test]
    fn peeking_does_not_consume() {
        let mut lexer = Lexer::new("a b").unwrap();
        let first = lexer.peek().unwrap();
        assert_eq!(lexer.peek().unwrap(), first);
        assert_eq!(lexer.next().unwrap(), first);
        assert_eq!(lexer.next().unwrap().map(|token| token.kind), Some(TokenKind::Identifier("b")));
        assert_eq!(lexer.peek().unwrap(), None);
        assert_eq!(lexer.next().unwrap(), None);
    }

    #[test]
    fn stray_characters_are_reported_with_their_span() {
        assert_eq!(
            kinds("x + y"),
            Err(SyntaxError::new(SyntaxErrorKind::UnexpectedCharacter('+'), Span::new(2, 3)))
        );
        assert_eq!(
            kinds("x → y"),
            Err(SyntaxError::new(SyntaxErrorKind::UnexpectedCharacter('→'), Span::new(2, 5)))
        );
        assert_eq!(
            kinds("a - b"),
            Err(SyntaxError::new(SyntaxErrorKind::UnexpectedCharacter('-'), Span::new(2, 3)))
        );
    }

    #[test]
    fn digits_followed_by_letters_are_malformed() {
        assert_eq!(
            kinds("f 12ab"),
            Err(SyntaxError::new(SyntaxErrorKind::MalformedNumber, Span::new(2, 6)))
        );
    }
}
