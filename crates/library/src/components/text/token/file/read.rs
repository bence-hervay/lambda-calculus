//! Reading a vocabulary file.

use std::str::FromStr;

use lambda_syntax::Span;
use lambda_syntax::entries::{Fragment, entries};
use lambda_term::option::UnknownName;

use super::super::{Entry, Pairs, Rank, Shortcut, Start, TokenId, Vocabulary, VocabularyError};
use super::error::{Field, FileError, FileErrorKind};

/// The vocabulary that `source`, the text of a vocabulary file, describes.
///
/// ```
/// use lambda_library::components::text::token::{Entry, Rank, Start, TokenId, file};
///
/// let mut source = String::from("vocabulary bytes whole-piece\n");
/// for byte in 0..=255 {
///     source.push_str(&format!("text {byte} {byte} \"\\x{byte:02X}\"\n"));
/// }
/// source.push_str("text 256 256 \"ab\"  -- the first pair\n");
/// let vocabulary = file::read(&source)?;
/// assert_eq!(vocabulary.start(), Start::Bytes);
/// assert_eq!(
///     vocabulary.entry(TokenId::new(256)),
///     Some(&Entry::Text { bytes: b"ab".to_vec(), rank: Rank::new(256) })
/// );
/// assert_eq!(file::text(&vocabulary), file::text(&file::read(&file::text(&vocabulary))?));
/// # Ok::<(), file::FileError>(())
/// ```
///
/// # Errors
///
/// Fails on the first problem in the file, at its place: see
/// [`FileErrorKind`]. [`FileError::render`] shows it with its line.
pub fn read(source: &str) -> Result<Vocabulary, FileError> {
    let mut header: Option<Header> = None;
    let mut tokens = Vec::new();
    let mut lines = Vec::new();
    let mut merges = Vec::new();
    let mut merge_lines = Vec::new();
    for entry in entries(source)? {
        let body = entry.body();
        if !body.is_empty() {
            return Err(FileError::new(FileErrorKind::ContinuedEntry, body.span()));
        }
        let mut line = Line { head: entry.head(), rest: entry.head() };
        let kind = line.word().expect("an entry starts with a word");
        match kind.text {
            "vocabulary" => {
                if header.is_some() {
                    return Err(FileError::new(FileErrorKind::RepeatedHeader, kind.span()));
                }
                let start = line.named::<Start>(Field::Start)?;
                let shortcut = line.named::<Shortcut>(Field::Shortcut)?;
                let pairs = match line.word() {
                    None => Pairs::Splits,
                    Some(word) => word.text.parse().map_err(|unknown| {
                        FileError::new(FileErrorKind::UnknownName(unknown), word.span())
                    })?,
                };
                let span = line.end()?;
                header = Some(Header { start, shortcut, pairs, span });
            }
            "merge" => {
                let Some(header) = &header else {
                    return Err(FileError::new(FileErrorKind::MissingHeader, kind.span()));
                };
                if header.pairs != Pairs::Listed {
                    return Err(FileError::new(FileErrorKind::MergeWithoutList, kind.span()));
                }
                let (left, _) = line.number(Field::Left)?;
                let (right, _) = line.number(Field::Right)?;
                let token = |number: u64| {
                    TokenId::new(u32::try_from(number).expect("a number fits 32 bits"))
                };
                merges.push((token(left), token(right)));
                merge_lines.push(line.end()?);
            }
            "special" | "byte" | "text" => {
                if header.is_none() {
                    return Err(FileError::new(FileErrorKind::MissingHeader, kind.span()));
                }
                let (number, at) = line.number(Field::Token)?;
                let expected = tokens.len() as u64;
                if number != expected {
                    let order = FileErrorKind::OutOfOrder { expected, found: number };
                    return Err(FileError::new(order, at));
                }
                let token = match kind.text {
                    "special" => Entry::Special(line.string()?),
                    "byte" => Entry::Byte(line.byte()?),
                    _ => {
                        let (rank, _) = line.number(Field::Rank)?;
                        let rank = Rank::new(u32::try_from(rank).expect("a rank fits 32 bits"));
                        Entry::Text { bytes: line.string()?, rank }
                    }
                };
                lines.push(line.end()?);
                tokens.push(token);
            }
            other => {
                let unknown = FileErrorKind::UnknownKind(other.to_owned());
                return Err(FileError::new(unknown, kind.span()));
            }
        }
    }
    let Some(header) = header else {
        return Err(FileError::new(FileErrorKind::MissingHeader, Span::empty(end_of(source))));
    };
    let vocabulary = match header.pairs {
        Pairs::Splits => Vocabulary::new(tokens, header.start, header.shortcut),
        Pairs::Listed => Vocabulary::with_merges(tokens, header.start, header.shortcut, &merges),
    };
    vocabulary.map_err(|error| {
        let span = match line_at_fault(&error) {
            Some(Fault::Token(index)) => lines.get(index),
            Some(Fault::Merge(index)) => merge_lines.get(index),
            None => None,
        };
        FileError::new(FileErrorKind::Vocabulary(error), span.copied().unwrap_or(header.span))
    })
}

/// The `vocabulary` line.
struct Header {
    start: Start,
    shortcut: Shortcut,
    pairs: Pairs,
    /// The line, without white space and a comment at its end.
    span: Span,
}

/// A line being read field by field.
struct Line<'source> {
    /// The whole line.
    head: Fragment<'source>,
    /// What is left of it.
    rest: Fragment<'source>,
}

impl<'source> Line<'source> {
    /// The next word, up to white space or a comment, if there is one.
    fn word(&mut self) -> Option<Fragment<'source>> {
        let rest = self.rest.trimmed_start();
        let text = rest.text;
        let length = text.find(char::is_whitespace).unwrap_or(text.len());
        let length = text[..length].find("--").unwrap_or(length);
        if length == 0 {
            return None;
        }
        self.rest = rest.after(length);
        Some(rest.before(length))
    }

    /// The next word, which `field` needs.
    fn field(&mut self, field: Field) -> Result<Fragment<'source>, FileError> {
        let missing = self.rest.without_comment().trimmed_end().end();
        self.word().ok_or(FileError::new(FileErrorKind::MissingField(field), missing))
    }

    /// The next word, as the name of a start or a shortcut.
    fn named<T: FromStr<Err = UnknownName>>(&mut self, field: Field) -> Result<T, FileError> {
        let word = self.field(field)?;
        word.text
            .parse()
            .map_err(|unknown| FileError::new(FileErrorKind::UnknownName(unknown), word.span()))
    }

    /// The next word, as a decimal number of 32 bits, and where it stands.
    fn number(&mut self, field: Field) -> Result<(u64, Span), FileError> {
        let word = self.field(field)?;
        if !word.text.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(FileError::new(FileErrorKind::NotANumber(field), word.span()));
        }
        let maximum = u64::from(u32::MAX);
        let number = word.text.bytes().try_fold(0_u64, |number, digit| {
            Some(number * 10 + u64::from(digit - b'0')).filter(|&number| number <= maximum)
        });
        let kind = FileErrorKind::NumberTooLarge { field, maximum };
        number.map(|number| (number, word.span())).ok_or(FileError::new(kind, word.span()))
    }

    /// The next word, as a byte written `0xHH`.
    fn byte(&mut self) -> Result<u8, FileError> {
        let word = self.field(Field::Byte)?;
        word.text
            .strip_prefix("0x")
            .filter(|digits| digits.len() == 2 && digits.bytes().all(|d| d.is_ascii_hexdigit()))
            .and_then(|digits| u8::from_str_radix(digits, 16).ok())
            .ok_or(FileError::new(FileErrorKind::NotAByte, word.span()))
    }

    /// The next field, as a string in double quotes.
    fn string(&mut self) -> Result<Vec<u8>, FileError> {
        let rest = self.rest.trimmed_start();
        if !rest.text.starts_with('"') {
            let word = self.field(Field::Bytes)?;
            return Err(FileError::new(FileErrorKind::NotAString, word.span()));
        }
        let mut bytes = Vec::new();
        let mut characters = rest.text.char_indices().skip(1).peekable();
        let unterminated = FileError::new(FileErrorKind::UnterminatedString, rest.span());
        loop {
            let Some((at, character)) = characters.next() else {
                return Err(unterminated);
            };
            match character {
                '"' => {
                    self.rest = rest.after(at + 1);
                    return Ok(bytes);
                }
                '\\' => {
                    let Some((_, escaped)) = characters.next() else {
                        return Err(unterminated);
                    };
                    let simple = match escaped {
                        '\\' => Some(b'\\'),
                        '"' => Some(b'"'),
                        'n' => Some(b'\n'),
                        't' => Some(b'\t'),
                        'r' => Some(b'\r'),
                        _ => None,
                    };
                    if let Some(byte) = simple {
                        bytes.push(byte);
                    } else if escaped == 'x' {
                        let digits: String = (0..2)
                            .filter_map(|_| {
                                characters.next_if(|(_, digit)| digit.is_ascii_hexdigit())
                            })
                            .map(|(_, digit)| digit)
                            .collect();
                        let span = rest.after(at).before(2 + digits.len()).span();
                        let byte =
                            u8::from_str_radix(&digits, 16).ok().filter(|_| digits.len() == 2);
                        bytes.push(byte.ok_or(FileError::new(FileErrorKind::NotAHexEscape, span))?);
                    } else {
                        let span = rest.after(at).before(1 + escaped.len_utf8()).span();
                        return Err(FileError::new(FileErrorKind::UnknownEscape(escaped), span));
                    }
                }
                other => bytes.extend_from_slice(other.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
    }

    /// Checks that nothing but a comment follows the fields, and returns
    /// the line up to the end of its last field.
    fn end(&mut self) -> Result<Span, FileError> {
        let content = Span::new(self.head.offset, self.rest.offset);
        let rest = self.rest.trimmed_start();
        if rest.is_empty() || rest.text.starts_with("--") {
            return Ok(content);
        }
        Err(FileError::new(FileErrorKind::ExtraText, rest.without_comment().trimmed_end().span()))
    }
}

/// The position just after the end of `source`.
fn end_of(source: &str) -> u32 {
    u32::try_from(source.len()).expect("the layout refuses a source of 4 GiB or more")
}

/// The line a fault of the vocabulary is the fault of.
enum Fault {
    /// The line of the token at this position among the tokens.
    Token(usize),
    /// The line of the merge at this position among the merges.
    Merge(usize),
}

/// The line at fault, if the fault is one token's or one merge's.
fn line_at_fault(error: &VocabularyError) -> Option<Fault> {
    match *error {
        VocabularyError::EmptyText { token }
        | VocabularyError::RepeatedText { token, .. }
        | VocabularyError::RepeatedByte { token, .. } => Some(Fault::Token(token.index())),
        VocabularyError::MergeOfNoText { merge, .. }
        | VocabularyError::MergeMakesNoText { merge }
        | VocabularyError::MadeTwice { merge, .. }
        | VocabularyError::MergeOutOfOrder { merge, .. } => Some(Fault::Merge(merge)),
        VocabularyError::TooManyTokens { .. }
        | VocabularyError::MissingByte { .. }
        | VocabularyError::MissingFallback { .. } => None,
    }
}
