//! Reading JSON.

use std::fmt;

use super::Json;

/// How deep arrays and objects may be nested. The reader calls itself once
/// per level, so the limit is what keeps a document of nothing but opening
/// brackets from exhausting the stack.
pub const NESTING_LIMIT: usize = 64;

/// Text that is not a JSON document, and where it stops being one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct JsonError {
    /// The line of the offending character, counted from one.
    pub line: usize,
    /// Its column in characters, counted from one. One past the end of the
    /// last line if the text ends too soon.
    pub column: usize,
    /// What is wrong there.
    pub kind: JsonErrorKind,
}

/// What is wrong with a JSON document.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum JsonErrorKind {
    /// The text ends in the middle of a value.
    UnexpectedEnd {
        /// What was to come.
        expected: &'static str,
    },
    /// A character that cannot stand where it does.
    Unexpected {
        /// The character.
        found: char,
        /// What could have stood there.
        expected: &'static str,
    },
    /// A number that JSON does not allow, such as `01` or `1.`.
    InvalidNumber,
    /// A backslash in a string followed by something that is no escape, or
    /// a `\u` escape that is not a character.
    InvalidEscape,
    /// A character below U+0020 in a string, where JSON wants an escape.
    ControlCharacter,
    /// An object with the same name twice.
    DuplicateName(String),
    /// Arrays and objects nested deeper than the reader follows.
    TooDeep {
        /// How deep it does follow: [`NESTING_LIMIT`].
        limit: usize,
    },
    /// Something after the end of the document.
    TrailingCharacters,
}

impl fmt::Display for JsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "line {}, column {}: ", self.line, self.column)?;
        match &self.kind {
            JsonErrorKind::UnexpectedEnd { expected } => {
                write!(formatter, "the text ends where {expected} was expected")
            }
            JsonErrorKind::Unexpected { found, expected } => {
                write!(formatter, "found `{}` where {expected} was expected", found.escape_debug())
            }
            JsonErrorKind::InvalidNumber => formatter.write_str("this is not a JSON number"),
            JsonErrorKind::InvalidEscape => {
                formatter.write_str("this backslash does not begin an escape")
            }
            JsonErrorKind::ControlCharacter => {
                formatter.write_str("a control character in a string has to be escaped")
            }
            JsonErrorKind::DuplicateName(name) => {
                write!(formatter, "the object already has a member called `{name}`")
            }
            JsonErrorKind::TooDeep { limit } => {
                write!(formatter, "arrays and objects are nested more than {limit} deep")
            }
            JsonErrorKind::TrailingCharacters => {
                formatter.write_str("the document has ended, and this comes after it")
            }
        }
    }
}

impl std::error::Error for JsonError {}

/// Reads one JSON document.
///
/// # Errors
///
/// Fails, with the place, on text that is not one JSON value with nothing
/// but white space around it, on an object that names a member twice, and
/// on nesting deeper than [`NESTING_LIMIT`].
pub fn parse(text: &str) -> Result<Json, JsonError> {
    let mut reader = Reader { characters: text.chars().collect(), position: 0 };
    reader.skip_white_space();
    let value = reader.value(0)?;
    reader.skip_white_space();
    match reader.peek() {
        None => Ok(value),
        Some(_) => Err(reader.error(JsonErrorKind::TrailingCharacters)),
    }
}

struct Reader {
    characters: Vec<char>,
    position: usize,
}

impl Reader {
    fn peek(&self) -> Option<char> {
        self.characters.get(self.position).copied()
    }

    /// An error at the current position.
    fn error(&self, kind: JsonErrorKind) -> JsonError {
        self.error_at(self.position, kind)
    }

    fn error_at(&self, position: usize, kind: JsonErrorKind) -> JsonError {
        let before = &self.characters[..position.min(self.characters.len())];
        let line = 1 + before.iter().filter(|&&character| character == '\n').count();
        let column = 1 + before.iter().rev().take_while(|&&character| character != '\n').count();
        JsonError { line, column, kind }
    }

    /// An error for what stands at the current position in place of
    /// `expected`.
    fn unexpected(&self, expected: &'static str) -> JsonError {
        self.error(match self.peek() {
            Some(found) => JsonErrorKind::Unexpected { found, expected },
            None => JsonErrorKind::UnexpectedEnd { expected },
        })
    }

    fn skip_white_space(&mut self) {
        while matches!(self.peek(), Some(' ' | '\n' | '\r' | '\t')) {
            self.position += 1;
        }
    }

    /// Takes `character` if it is next.
    fn take(&mut self, character: char) -> bool {
        let found = self.peek() == Some(character);
        self.position += usize::from(found);
        found
    }

    fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
        match self.peek() {
            Some('{') => self.object(depth),
            Some('[') => self.array(depth),
            Some('"') => self.string().map(Json::String),
            Some('-' | '0'..='9') => self.number().map(Json::Number),
            Some('t') => self.word("true", Json::Boolean(true)),
            Some('f') => self.word("false", Json::Boolean(false)),
            Some('n') => self.word("null", Json::Null),
            _ => Err(self.unexpected("a value")),
        }
    }

    fn word(&mut self, word: &'static str, value: Json) -> Result<Json, JsonError> {
        for expected in word.chars() {
            if !self.take(expected) {
                return Err(self.unexpected("a value"));
            }
        }
        Ok(value)
    }

    /// Steps over the bracket that opens an array or an object.
    fn open(&mut self, depth: usize) -> Result<(), JsonError> {
        if depth >= NESTING_LIMIT {
            return Err(self.error(JsonErrorKind::TooDeep { limit: NESTING_LIMIT }));
        }
        self.position += 1;
        self.skip_white_space();
        Ok(())
    }

    fn array(&mut self, depth: usize) -> Result<Json, JsonError> {
        self.open(depth)?;
        let mut items = Vec::new();
        if self.take(']') {
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.skip_white_space();
            if self.take(']') {
                return Ok(Json::Array(items));
            }
            if !self.take(',') {
                return Err(self.unexpected("`,` or `]`"));
            }
            self.skip_white_space();
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, JsonError> {
        self.open(depth)?;
        let mut members: Vec<(String, Json)> = Vec::new();
        if self.take('}') {
            return Ok(Json::Object(members));
        }
        loop {
            if self.peek() != Some('"') {
                return Err(self.unexpected("the name of a member"));
            }
            let named_at = self.position;
            let name = self.string()?;
            if members.iter().any(|(member, _)| *member == name) {
                return Err(self.error_at(named_at, JsonErrorKind::DuplicateName(name)));
            }
            self.skip_white_space();
            if !self.take(':') {
                return Err(self.unexpected("`:`"));
            }
            self.skip_white_space();
            members.push((name, self.value(depth + 1)?));
            self.skip_white_space();
            if self.take('}') {
                return Ok(Json::Object(members));
            }
            if !self.take(',') {
                return Err(self.unexpected("`,` or `}`"));
            }
            self.skip_white_space();
        }
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.position += 1;
        let mut text = String::new();
        loop {
            let Some(character) = self.peek() else {
                return Err(self.unexpected("the end of a string"));
            };
            match character {
                '"' => {
                    self.position += 1;
                    return Ok(text);
                }
                '\\' => text.push(self.escape()?),
                control if control < ' ' => {
                    return Err(self.error(JsonErrorKind::ControlCharacter));
                }
                other => {
                    text.push(other);
                    self.position += 1;
                }
            }
        }
    }

    /// Reads an escape, from its backslash on.
    fn escape(&mut self) -> Result<char, JsonError> {
        let backslash = self.position;
        let invalid = |reader: &Self| reader.error_at(backslash, JsonErrorKind::InvalidEscape);
        self.position += 1;
        let Some(letter) = self.peek() else {
            return Err(self.unexpected("the rest of an escape"));
        };
        self.position += 1;
        Ok(match letter {
            '"' => '"',
            '\\' => '\\',
            '/' => '/',
            'b' => '\u{8}',
            'f' => '\u{c}',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => {
                let first = self.four_hexadecimal_digits().ok_or_else(|| invalid(self))?;
                let code = match first {
                    // The first half of a pair: the second has to follow.
                    0xD800..=0xDBFF => {
                        if !(self.take('\\') && self.take('u')) {
                            return Err(invalid(self));
                        }
                        let second = self.four_hexadecimal_digits().ok_or_else(|| invalid(self))?;
                        if !(0xDC00..=0xDFFF).contains(&second) {
                            return Err(invalid(self));
                        }
                        0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
                    }
                    other => other,
                };
                char::from_u32(code).ok_or_else(|| invalid(self))?
            }
            _ => return Err(invalid(self)),
        })
    }

    fn four_hexadecimal_digits(&mut self) -> Option<u32> {
        let mut code = 0;
        for _ in 0..4 {
            code = code * 16 + self.peek()?.to_digit(16)?;
            self.position += 1;
        }
        Some(code)
    }

    /// Reads a number: an optional minus, an integer without a leading
    /// zero, an optional fraction and an optional exponent.
    fn number(&mut self) -> Result<String, JsonError> {
        let start = self.position;
        let invalid = |reader: &Self| reader.error_at(start, JsonErrorKind::InvalidNumber);
        self.take('-');
        let integer = self.digits();
        let leading_zero = integer > 1 && self.characters[self.position - integer] == '0';
        if integer == 0 || leading_zero {
            return Err(invalid(self));
        }
        if self.take('.') && self.digits() == 0 {
            return Err(invalid(self));
        }
        if self.take('e') || self.take('E') {
            let _ = self.take('+') || self.take('-');
            if self.digits() == 0 {
                return Err(invalid(self));
            }
        }
        Ok(self.characters[start..self.position].iter().collect())
    }

    /// Steps over decimal digits and says how many there were.
    fn digits(&mut self) -> usize {
        let start = self.position;
        while matches!(self.peek(), Some('0'..='9')) {
            self.position += 1;
        }
        self.position - start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(text: &str) -> Json {
        Json::Number(text.to_owned())
    }

    fn string(text: &str) -> Json {
        Json::String(text.to_owned())
    }

    fn failure(text: &str) -> (usize, usize, JsonErrorKind) {
        let JsonError { line, column, kind } = parse(text).unwrap_err();
        (line, column, kind)
    }

    #[test]
    fn every_kind_of_value_is_read() {
        assert_eq!(parse("null"), Ok(Json::Null));
        assert_eq!(parse(" true "), Ok(Json::Boolean(true)));
        assert_eq!(parse("false\n"), Ok(Json::Boolean(false)));
        assert_eq!(parse("\"λ\""), Ok(string("λ")));
        assert_eq!(parse("[]"), Ok(Json::Array(Vec::new())));
        assert_eq!(parse("{ }"), Ok(Json::Object(Vec::new())));
        assert_eq!(
            parse("{\"a\": [1, {\"b\": null}],\r\n\t\"c\": \"d\"}"),
            Ok(Json::Object(vec![
                (
                    "a".to_owned(),
                    Json::Array(vec![
                        number("1"),
                        Json::Object(vec![("b".to_owned(), Json::Null)])
                    ])
                ),
                ("c".to_owned(), string("d")),
            ]))
        );
    }

    #[test]
    fn a_number_comes_back_as_it_was_written() {
        for text in ["0", "-0", "7", "18446744073709551615", "0.000000042", "-1.5e+10", "2E-3"] {
            assert_eq!(parse(text), Ok(number(text)), "{text}");
        }
    }

    #[test]
    fn what_json_does_not_call_a_number_is_refused_where_it_begins() {
        for text in ["01", "-", "1.", ".5", "1e", "1e+", "-x", "00"] {
            let (line, column, kind) = failure(&format!("[\n  {text}]"));
            let expected = if text == ".5" {
                JsonErrorKind::Unexpected { found: '.', expected: "a value" }
            } else {
                JsonErrorKind::InvalidNumber
            };
            assert_eq!((line, column, kind), (2, 3, expected), "{text}");
        }
        assert_eq!(failure("1 2"), (1, 3, JsonErrorKind::TrailingCharacters));
        assert_eq!(
            failure("+1"),
            (1, 1, JsonErrorKind::Unexpected { found: '+', expected: "a value" })
        );
    }

    #[test]
    fn escapes_are_resolved() {
        assert_eq!(
            parse(r#""a \"quoted\" \\ word\/ \b\f\n\r\t \u00e9 \u03BB \ud83d\ude00""#),
            Ok(string("a \"quoted\" \\ word/ \u{8}\u{c}\n\r\t é λ \u{1f600}"))
        );
    }

    #[test]
    fn what_is_no_escape_is_refused_at_its_backslash() {
        for text in [
            r#""\x""#,
            r#""\u12""#,
            r#""\u12g4""#,
            r#""\ud83d""#,
            r#""\ud83d\u0041""#,
            r#""\udc00""#,
        ] {
            assert_eq!(failure(text), (1, 2, JsonErrorKind::InvalidEscape), "{text}");
        }
        assert_eq!(
            failure("\"\\"),
            (1, 3, JsonErrorKind::UnexpectedEnd { expected: "the rest of an escape" })
        );
        assert_eq!(failure("\"a\tb\""), (1, 3, JsonErrorKind::ControlCharacter));
        assert_eq!(failure("\"a\nb\""), (1, 3, JsonErrorKind::ControlCharacter));
    }

    #[test]
    fn a_document_that_ends_too_soon_says_what_was_to_come() {
        let end = |expected| JsonErrorKind::UnexpectedEnd { expected };
        assert_eq!(failure(""), (1, 1, end("a value")));
        assert_eq!(failure("  \n "), (2, 2, end("a value")));
        assert_eq!(failure("[1,"), (1, 4, end("a value")));
        assert_eq!(failure("[1"), (1, 3, end("`,` or `]`")));
        assert_eq!(failure("{\"a\""), (1, 5, end("`:`")));
        assert_eq!(failure("{\"a\": 1"), (1, 8, end("`,` or `}`")));
        assert_eq!(failure("{"), (1, 2, end("the name of a member")));
        assert_eq!(failure("\"abc"), (1, 5, end("the end of a string")));
        assert_eq!(failure("tru"), (1, 4, end("a value")));
    }

    #[test]
    fn a_character_out_of_place_is_named_with_its_place() {
        let unexpected = |found, expected| JsonErrorKind::Unexpected { found, expected };
        assert_eq!(failure("[1 2]"), (1, 4, unexpected('2', "`,` or `]`")));
        assert_eq!(failure("[1,]"), (1, 4, unexpected(']', "a value")));
        assert_eq!(failure("{a: 1}"), (1, 2, unexpected('a', "the name of a member")));
        assert_eq!(failure("{\"a\" 1}"), (1, 6, unexpected('1', "`:`")));
        assert_eq!(failure("{\"a\": 1,}"), (1, 9, unexpected('}', "the name of a member")));
        assert_eq!(failure("{\"a\": 1 \"b\": 2}"), (1, 9, unexpected('"', "`,` or `}`")));
        assert_eq!(failure("nul!"), (1, 4, unexpected('!', "a value")));
        assert_eq!(failure("[1]\n]"), (2, 1, JsonErrorKind::TrailingCharacters));
        assert_eq!(failure("'a'"), (1, 1, unexpected('\'', "a value")));
    }

    #[test]
    fn a_name_twice_in_one_object_is_refused_at_the_second() {
        assert_eq!(
            failure("{\"a\": 1,\n \"a\": 2}"),
            (2, 2, JsonErrorKind::DuplicateName("a".to_owned()))
        );
        // The same name in different objects is two names.
        assert!(parse("[{\"a\": 1}, {\"a\": 2}]").is_ok());
    }

    #[test]
    fn nesting_is_followed_to_the_limit_and_refused_one_past_it() {
        let nested = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        assert!(parse(&nested(NESTING_LIMIT)).is_ok());
        assert_eq!(
            failure(&nested(NESTING_LIMIT + 1)),
            (1, NESTING_LIMIT + 1, JsonErrorKind::TooDeep { limit: NESTING_LIMIT })
        );
        // Nothing but opening brackets, a million of them: refused at the
        // limit, long before the stack could run out.
        let (line, column, kind) = failure(&"[{\"a\":".repeat(1_000_000));
        assert_eq!((line, kind), (1, JsonErrorKind::TooDeep { limit: NESTING_LIMIT }));
        assert_eq!(column, NESTING_LIMIT / 2 * 6 + 1);
    }

    #[test]
    fn errors_read_as_sentences_with_the_place_first() {
        let message = |text: &str| parse(text).unwrap_err().to_string();
        assert_eq!(message("[1,"), "line 1, column 4: the text ends where a value was expected");
        assert_eq!(
            message("[\n1 \t2]"),
            "line 2, column 4: found `2` where `,` or `]` was expected"
        );
        assert_eq!(
            message("[\"\n\"]"),
            "line 1, column 3: a control character in a string has to be escaped"
        );
        assert_eq!(message("[\n\n01]"), "line 3, column 1: this is not a JSON number");
        assert_eq!(message("\"\\q\""), "line 1, column 2: this backslash does not begin an escape");
        assert_eq!(
            message("{\"x\": 1, \"x\": 2}"),
            "line 1, column 10: the object already has a member called `x`"
        );
        assert_eq!(
            message(&"[".repeat(65)),
            "line 1, column 65: arrays and objects are nested more than 64 deep"
        );
        assert_eq!(
            message("{} {}"),
            "line 1, column 4: the document has ended, and this comes after it"
        );
        assert_eq!(message("\u{0}"), "line 1, column 1: found `\\0` where a value was expected");
    }
}
