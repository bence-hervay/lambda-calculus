//! The tokens of the text of a program.

use lambda_syntax::Span;

use super::error::{ParseError, ParseErrorKind};

/// The most digits a number may be written with. Reading a number takes
/// time that grows faster than its digits; a program's constants are far
/// shorter.
pub const MAXIMUM_DIGITS: usize = 1000;

/// A word that is part of the language and names no variable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Keyword {
    Variables,
    Arrays,
    If,
    Else,
    While,
    Block,
    Leave,
    Skip,
    And,
    Or,
    Not,
    Odd,
    Even,
    Halve,
    Double,
}

impl Keyword {
    /// Every keyword.
    pub(super) const ALL: [Self; 15] = [
        Self::Variables,
        Self::Arrays,
        Self::If,
        Self::Else,
        Self::While,
        Self::Block,
        Self::Leave,
        Self::Skip,
        Self::And,
        Self::Or,
        Self::Not,
        Self::Odd,
        Self::Even,
        Self::Halve,
        Self::Double,
    ];

    /// The word.
    pub(super) const fn word(self) -> &'static str {
        match self {
            Self::Variables => "variables",
            Self::Arrays => "arrays",
            Self::If => "if",
            Self::Else => "else",
            Self::While => "while",
            Self::Block => "block",
            Self::Leave => "leave",
            Self::Skip => "skip",
            Self::And => "and",
            Self::Or => "or",
            Self::Not => "not",
            Self::Odd => "odd",
            Self::Even => "even",
            Self::Halve => "halve",
            Self::Double => "double",
        }
    }

    /// The keyword spelled `word`, if one is.
    pub(super) fn of(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|keyword| keyword.word() == word)
    }
}

/// What a token is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum TokenKind {
    /// A name that is no keyword.
    Name,
    /// A keyword.
    Keyword(Keyword),
    /// Decimal digits.
    Number,
    /// `:=`.
    Assign,
    /// `+`.
    Plus,
    /// `-` or `−`.
    Minus,
    /// `*`, `·` or `×`.
    Times,
    /// `/`.
    Divide,
    /// `%`.
    Remainder,
    /// `=`.
    Equal,
    /// `!=` or `≠`.
    NotEqual,
    /// `<`.
    Less,
    /// `<=` or `≤`.
    LessOrEqual,
    /// `>`.
    Greater,
    /// `>=` or `≥`.
    GreaterOrEqual,
    /// `(`.
    OpenParenthesis,
    /// `)`.
    CloseParenthesis,
    /// `[`.
    OpenBracket,
    /// `]`.
    CloseBracket,
    /// `{`.
    OpenBrace,
    /// `}`.
    CloseBrace,
    /// `,`.
    Comma,
    /// `;`.
    Semicolon,
    /// The end of the text.
    End,
}

/// A token and where it is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Token {
    pub(super) kind: TokenKind,
    pub(super) span: Span,
}

/// Whether `character` may start a name.
pub(super) fn starts_name(character: char) -> bool {
    character.is_alphabetic() || character == '_'
}

/// Whether `character` may go on with a name.
pub(super) fn continues_name(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// The tokens of `source`, ending with [`TokenKind::End`]. Blanks and
/// comments, from `#` to the end of the line, separate tokens and are
/// dropped.
pub(super) fn tokens(source: &str) -> Result<Vec<Token>, ParseError> {
    tokens_within(source, u32::MAX as usize)
}

/// [`tokens`] with the length it refuses as a parameter, so that the
/// refusal can be tested on a text shorter than 4 GiB.
pub(super) fn tokens_within(source: &str, longest: usize) -> Result<Vec<Token>, ParseError> {
    debug_assert!(longest <= u32::MAX as usize, "positions must fit 32 bits");
    if source.len() > longest {
        return Err(ParseError::new(ParseErrorKind::SourceTooLarge, Span::empty(0)));
    }
    let offset = |index: usize| u32::try_from(index).expect("the source is shorter than 4 GiB");
    let length = offset(source.len());
    let mut tokens = Vec::new();
    let mut characters = source.char_indices().peekable();
    while let Some((start, character)) = characters.next() {
        let single = |kind| (kind, start + character.len_utf8());
        let (kind, end) = match character {
            _ if character.is_whitespace() => continue,
            '#' => {
                while characters.next_if(|&(_, next)| next != '\n').is_some() {}
                continue;
            }
            _ if starts_name(character) => {
                let mut end = start + character.len_utf8();
                while let Some((at, next)) = characters.next_if(|&(_, next)| continues_name(next)) {
                    end = at + next.len_utf8();
                }
                let kind =
                    Keyword::of(&source[start..end]).map_or(TokenKind::Name, TokenKind::Keyword);
                (kind, end)
            }
            '0'..='9' => {
                let mut end = start + 1;
                while let Some((at, next)) = characters.next_if(|&(_, next)| continues_name(next)) {
                    end = at + next.len_utf8();
                }
                let span = Span::new(offset(start), offset(end));
                let text = &source[start..end];
                if !text.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(ParseError::new(ParseErrorKind::MalformedNumber, span));
                }
                if text.len() > MAXIMUM_DIGITS {
                    let kind = ParseErrorKind::NumberTooLong {
                        digits: text.len(),
                        maximum: MAXIMUM_DIGITS,
                    };
                    return Err(ParseError::new(kind, span));
                }
                (TokenKind::Number, end)
            }
            ':' if characters.next_if(|&(_, next)| next == '=').is_some() => {
                (TokenKind::Assign, start + 2)
            }
            '!' if characters.next_if(|&(_, next)| next == '=').is_some() => {
                (TokenKind::NotEqual, start + 2)
            }
            '<' if characters.next_if(|&(_, next)| next == '=').is_some() => {
                (TokenKind::LessOrEqual, start + 2)
            }
            '>' if characters.next_if(|&(_, next)| next == '=').is_some() => {
                (TokenKind::GreaterOrEqual, start + 2)
            }
            '+' => single(TokenKind::Plus),
            '-' | '−' => single(TokenKind::Minus),
            '*' | '·' | '×' => single(TokenKind::Times),
            '/' => single(TokenKind::Divide),
            '%' => single(TokenKind::Remainder),
            '=' => single(TokenKind::Equal),
            '≠' => single(TokenKind::NotEqual),
            '<' => single(TokenKind::Less),
            '≤' => single(TokenKind::LessOrEqual),
            '>' => single(TokenKind::Greater),
            '≥' => single(TokenKind::GreaterOrEqual),
            '(' => single(TokenKind::OpenParenthesis),
            ')' => single(TokenKind::CloseParenthesis),
            '[' => single(TokenKind::OpenBracket),
            ']' => single(TokenKind::CloseBracket),
            '{' => single(TokenKind::OpenBrace),
            '}' => single(TokenKind::CloseBrace),
            ',' => single(TokenKind::Comma),
            ';' => single(TokenKind::Semicolon),
            _ => {
                let span = Span::new(offset(start), offset(start + character.len_utf8()));
                return Err(ParseError::new(ParseErrorKind::UnexpectedCharacter(character), span));
            }
        };
        tokens.push(Token { kind, span: Span::new(offset(start), offset(end)) });
    }
    tokens.push(Token { kind: TokenKind::End, span: Span::empty(length) });
    Ok(tokens)
}
