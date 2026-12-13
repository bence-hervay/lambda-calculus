//! The reader: one pass over the text with a stack of its own for the
//! arrays and objects still open.

use super::error::{Expected, JsonError, JsonErrorKind, Literal, NumberPart};
use super::limit::{NestingLimit, ParseOptions};
use super::number::Number;
use super::value::{Data, Member, Object, Value};

/// Reads `text` as JSON with the default limits
/// ([`ParseOptions::default`]).
///
/// # Errors
///
/// As [`parse_with`].
pub fn parse(text: &[u8]) -> Result<Value, JsonError> {
    parse_with(text, ParseOptions::default())
}

/// Reads `text` as JSON: one value, with white space around it and nothing
/// else.
///
/// # Errors
///
/// Fails, saying at which byte, if the text is longer than the limit,
/// starts with a byte order mark or is not UTF-8; if it is not JSON by
/// RFC 8259; if arrays and objects nest deeper than the limit; if a string
/// escapes half of a surrogate pair alone; or if an object has the same key
/// twice.
pub fn parse_with(text: &[u8], options: ParseOptions) -> Result<Value, JsonError> {
    let length = text.len() as u64;
    if length > options.length.get() {
        return Err(JsonError {
            offset: options.length.get(),
            kind: JsonErrorKind::TooLong { length, limit: options.length },
        });
    }
    if text.starts_with(&[0xef, 0xbb, 0xbf]) {
        return Err(JsonError { offset: 0, kind: JsonErrorKind::ByteOrderMark });
    }
    let text = std::str::from_utf8(text).map_err(|error| JsonError {
        offset: error.valid_up_to() as u64,
        kind: JsonErrorKind::InvalidUtf8,
    })?;
    Parser {
        text,
        bytes: text.as_bytes(),
        position: 0,
        nesting: options.nesting,
        stack: Vec::new(),
    }
    .run()
}

/// An array or object that is open.
enum Frame {
    Array {
        offset: u64,
        values: Vec<Value>,
    },
    Object {
        offset: u64,
        members: Vec<Member>,
        /// The key read whose value is still to come, and where it stands.
        key: Option<(String, u64)>,
    },
}

/// What the reader looks for next.
#[derive(Clone, Copy)]
enum State {
    /// A value; or, just after `[`, the `]` of an empty array.
    Value { closes: bool },
    /// A key; or, just after `{`, the `}` of an empty object.
    Key { closes: bool },
    /// The colon after a key.
    Colon,
    /// A comma or the end of the innermost open array or object.
    After,
}

struct Parser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    position: usize,
    nesting: NestingLimit,
    stack: Vec<Frame>,
}

impl Parser<'_> {
    fn run(mut self) -> Result<Value, JsonError> {
        let mut state = State::Value { closes: false };
        loop {
            self.skip_white_space();
            let at = self.position;
            let byte = self.bytes.get(at).copied();
            let value = match state {
                State::Value { closes } => match byte {
                    None => return Err(error_at(at, end(Expected::Value))),
                    Some(b']') if closes => {
                        self.position += 1;
                        self.close_array()
                    }
                    Some(b'[') => {
                        self.open(at, Frame::Array { offset: at as u64, values: Vec::new() })?;
                        state = State::Value { closes: true };
                        continue;
                    }
                    Some(b'{') => {
                        let frame =
                            Frame::Object { offset: at as u64, members: Vec::new(), key: None };
                        self.open(at, frame)?;
                        state = State::Key { closes: true };
                        continue;
                    }
                    Some(b'"') => Value { offset: at as u64, data: Data::String(self.string()?) },
                    Some(b't') => self.literal(Literal::True, Data::Bool(true))?,
                    Some(b'f') => self.literal(Literal::False, Data::Bool(false))?,
                    Some(b'n') => self.literal(Literal::Null, Data::Null)?,
                    Some(b'-' | b'0'..=b'9') => self.number()?,
                    Some(_) => return Err(self.unexpected(Expected::Value)),
                },
                State::Key { closes } => match byte {
                    None => return Err(error_at(at, end(Expected::Key))),
                    Some(b'}') if closes => {
                        self.position += 1;
                        self.close_object()?
                    }
                    Some(b'"') => {
                        let key = self.string()?;
                        let Some(Frame::Object { key: slot, .. }) = self.stack.last_mut() else {
                            unreachable!("a key is read inside an object")
                        };
                        *slot = Some((key, at as u64));
                        state = State::Colon;
                        continue;
                    }
                    Some(_) => return Err(self.unexpected(Expected::Key)),
                },
                State::Colon => match byte {
                    None => return Err(error_at(at, end(Expected::Colon))),
                    Some(b':') => {
                        self.position += 1;
                        state = State::Value { closes: false };
                        continue;
                    }
                    Some(_) => return Err(self.unexpected(Expected::Colon)),
                },
                State::After => {
                    let in_array = matches!(self.stack.last(), Some(Frame::Array { .. }));
                    let (closing, expected) = if in_array {
                        (b']', Expected::CommaOrArrayEnd)
                    } else {
                        (b'}', Expected::CommaOrObjectEnd)
                    };
                    match byte {
                        None => return Err(error_at(at, end(expected))),
                        Some(b',') => {
                            self.position += 1;
                            state = if in_array {
                                State::Value { closes: false }
                            } else {
                                State::Key { closes: false }
                            };
                            continue;
                        }
                        Some(found) if found == closing => {
                            self.position += 1;
                            if in_array { self.close_array() } else { self.close_object()? }
                        }
                        Some(_) => return Err(self.unexpected(expected)),
                    }
                }
            };
            match self.complete(value) {
                Some(whole) => return self.finish(whole),
                None => state = State::After,
            }
        }
    }

    /// The character at the reader's position, which is a character's
    /// first byte: the reader steps over bytes of ASCII and whole strings
    /// only.
    fn found(&self) -> char {
        self.text
            .get(self.position..)
            .and_then(|rest| rest.chars().next())
            .unwrap_or(char::REPLACEMENT_CHARACTER)
    }

    /// The error of finding the character at the position instead of
    /// `expected`.
    fn unexpected(&self, expected: Expected) -> JsonError {
        error_at(self.position, JsonErrorKind::Unexpected { found: self.found(), expected })
    }

    fn skip_white_space(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.position) {
            self.position += 1;
        }
    }

    /// Opens `frame` at byte `at`, one level deeper.
    fn open(&mut self, at: usize, frame: Frame) -> Result<(), JsonError> {
        if self.stack.len() >= self.nesting.get() as usize {
            return Err(error_at(at, JsonErrorKind::TooDeep { limit: self.nesting }));
        }
        self.stack.push(frame);
        self.position += 1;
        Ok(())
    }

    /// Adds a finished value to the innermost open array or object, or
    /// returns it if nothing is open: it is the whole text's value.
    fn complete(&mut self, value: Value) -> Option<Value> {
        match self.stack.last_mut() {
            None => Some(value),
            Some(Frame::Array { values, .. }) => {
                values.push(value);
                None
            }
            Some(Frame::Object { members, key, .. }) => {
                let (key, key_offset) =
                    key.take().unwrap_or_else(|| unreachable!("a member's value follows its key"));
                members.push(Member { key, key_offset, value });
                None
            }
        }
    }

    /// Checks that nothing but white space follows the value.
    fn finish(mut self, whole: Value) -> Result<Value, JsonError> {
        self.skip_white_space();
        if self.position < self.bytes.len() {
            return Err(self.unexpected(Expected::End));
        }
        Ok(whole)
    }

    fn close_array(&mut self) -> Value {
        let Some(Frame::Array { offset, values }) = self.stack.pop() else {
            unreachable!("a bracket closes an array")
        };
        Value { offset, data: Data::Array(values) }
    }

    /// Closes the innermost object, checking that its keys are distinct.
    fn close_object(&mut self) -> Result<Value, JsonError> {
        let Some(Frame::Object { offset, members, .. }) = self.stack.pop() else {
            unreachable!("a brace closes an object")
        };
        if let Some((key, key_offset)) = first_repeated_key(&members) {
            return Err(JsonError {
                offset: key_offset,
                kind: JsonErrorKind::DuplicateKey { key },
            });
        }
        Ok(Value { offset, data: Data::Object(Object::from_distinct(members)) })
    }

    /// Reads `literal` at the position.
    fn literal(&mut self, literal: Literal, data: Data) -> Result<Value, JsonError> {
        let at = self.position;
        let word = literal.text().as_bytes();
        for (index, &expected) in word.iter().enumerate() {
            match self.bytes.get(at + index) {
                Some(&byte) if byte == expected => {}
                Some(_) => {
                    self.position = at + index;
                    return Err(self.unexpected(Expected::Literal(literal)));
                }
                None => {
                    return Err(error_at(at + index, end(Expected::Literal(literal))));
                }
            }
        }
        self.position = at + word.len();
        Ok(Value { offset: at as u64, data })
    }

    /// Reads a number at the position:
    /// `-? (0 | [1-9][0-9]*) (\.[0-9]+)? ([eE][+-]?[0-9]+)?`.
    fn number(&mut self) -> Result<Value, JsonError> {
        let at = self.position;
        if self.bytes.get(self.position) == Some(&b'-') {
            self.position += 1;
        }
        match self.bytes.get(self.position) {
            Some(b'0') => {
                if let Some(b'0'..=b'9') = self.bytes.get(self.position + 1) {
                    return Err(error_at(self.position, JsonErrorKind::LeadingZero));
                }
                self.position += 1;
            }
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(self.missing(NumberPart::Integer)),
        }
        if self.bytes.get(self.position) == Some(&b'.') {
            self.position += 1;
            if self.digits() == 0 {
                return Err(self.missing(NumberPart::Fraction));
            }
        }
        if let Some(b'e' | b'E') = self.bytes.get(self.position) {
            self.position += 1;
            if let Some(b'+' | b'-') = self.bytes.get(self.position) {
                self.position += 1;
            }
            if self.digits() == 0 {
                return Err(self.missing(NumberPart::Exponent));
            }
        }
        let number = Number::from_checked_text(&self.text[at..self.position]);
        Ok(Value { offset: at as u64, data: Data::Number(number) })
    }

    /// Steps over decimal digits, returning how many.
    fn digits(&mut self) -> usize {
        let start = self.position;
        while let Some(b'0'..=b'9') = self.bytes.get(self.position) {
            self.position += 1;
        }
        self.position - start
    }

    fn missing(&self, part: NumberPart) -> JsonError {
        error_at(self.position, JsonErrorKind::MissingDigits { part })
    }

    /// Reads a string whose opening quote is at the position, resolving
    /// its escapes.
    fn string(&mut self) -> Result<String, JsonError> {
        self.position += 1;
        let mut string = String::new();
        let mut run = self.position;
        loop {
            let at = self.position;
            match self.bytes.get(at).copied() {
                None => return Err(error_at(at, end(Expected::StringEnd))),
                Some(b'"') => {
                    string.push_str(&self.text[run..at]);
                    self.position += 1;
                    return Ok(string);
                }
                Some(b'\\') => {
                    string.push_str(&self.text[run..at]);
                    string.push(self.escape()?);
                    run = self.position;
                }
                Some(code @ 0..0x20) => {
                    return Err(error_at(at, JsonErrorKind::ControlCharacter { code }));
                }
                Some(_) => self.position += 1,
            }
        }
    }

    /// Reads an escape whose backslash is at the position.
    fn escape(&mut self) -> Result<char, JsonError> {
        let backslash = self.position;
        self.position += 1;
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return Err(error_at(self.position, end(Expected::StringEnd)));
        };
        let character = match byte {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                self.position += 1;
                return self.unicode_escape(backslash);
            }
            _ => {
                let found = self.found();
                return Err(error_at(backslash, JsonErrorKind::InvalidEscape { found }));
            }
        };
        self.position += 1;
        Ok(character)
    }

    /// Reads the four digits of a `\u` escape that starts at `backslash`,
    /// and the second escape of a surrogate pair.
    fn unicode_escape(&mut self, backslash: usize) -> Result<char, JsonError> {
        let unit = self.hex_unit(backslash)?;
        let code = match unit {
            0xd800..=0xdbff => {
                let second = self.position;
                if self.bytes.get(second..second + 2) != Some(b"\\u") {
                    return Err(error_at(backslash, JsonErrorKind::LoneSurrogate { unit }));
                }
                self.position += 2;
                let low = self.hex_unit(second)?;
                if !(0xdc00..=0xdfff).contains(&low) {
                    return Err(error_at(backslash, JsonErrorKind::LoneSurrogate { unit }));
                }
                0x10000 + ((u32::from(unit) - 0xd800) << 10) + (u32::from(low) - 0xdc00)
            }
            0xdc00..=0xdfff => {
                return Err(error_at(backslash, JsonErrorKind::LoneSurrogate { unit }));
            }
            _ => u32::from(unit),
        };
        Ok(char::from_u32(code).unwrap_or_else(|| unreachable!("not a surrogate")))
    }

    /// Reads four hexadecimal digits at the position, of an escape that
    /// starts at `backslash`.
    fn hex_unit(&mut self, backslash: usize) -> Result<u16, JsonError> {
        let digits = self.bytes.get(self.position..self.position + 4);
        let unit = digits.and_then(|digits| {
            digits.iter().try_fold(0_u16, |unit, &digit| {
                let value = char::from(digit).to_digit(16)?;
                Some(unit << 4 | value as u16)
            })
        });
        let Some(unit) = unit else {
            return Err(error_at(backslash, JsonErrorKind::InvalidUnicodeEscape));
        };
        self.position += 4;
        Ok(unit)
    }
}

/// An error at byte `at`.
const fn error_at(at: usize, kind: JsonErrorKind) -> JsonError {
    JsonError { offset: at as u64, kind }
}

/// The error of the text ending where `expected` must come.
const fn end(expected: Expected) -> JsonErrorKind {
    JsonErrorKind::UnexpectedEnd { expected }
}

/// The key that repeats first in `members`, and the offset of its second
/// occurrence, if any key does.
fn first_repeated_key(members: &[Member]) -> Option<(String, u64)> {
    if members.len() < 2 {
        return None;
    }
    let mut order: Vec<usize> = (0..members.len()).collect();
    // A stable sort keeps equal keys in the order of the text.
    order.sort_by(|&left, &right| members[left].key.cmp(&members[right].key));
    order
        .windows(2)
        .filter(|pair| members[pair[0]].key == members[pair[1]].key)
        .map(|pair| pair[1])
        .min_by_key(|&index| members[index].key_offset)
        .map(|index| (members[index].key.clone(), members[index].key_offset))
}
