//! JSON, written by hand and as a stream.
//!
//! The reports of the command are small, flat documents, and the one large
//! thing in them is the text of a term, which must not be built in memory
//! first. So this is a writer, not a document model: values are written as
//! they become known, and a string can be [streamed](JsonWriter::string_from)
//! through an adapter that escapes it on the way.
//!
//! The output is indented by two spaces and ends with a line feed. Numbers
//! are unsigned integers written in full; a consumer that reads them as
//! floating point loses precision above 2^53, which only saturated counts
//! reach.

use std::io::{self, Write};

/// What is being written at one level of nesting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Container {
    Object,
    Array,
}

/// One level of nesting that has been opened and not yet closed.
#[derive(Clone, Copy, Debug)]
struct Level {
    container: Container,
    /// Whether a member or element has been written at this level.
    occupied: bool,
}

/// Writes one JSON document to a writer, piece by piece.
///
/// The caller opens and closes objects and arrays and writes keys and
/// values in between; the writer supplies commas, line breaks and
/// indentation. Calls that do not form a document (a value without a key
/// inside an object, an unbalanced close) are mistakes of the caller and
/// panic.
pub struct JsonWriter<Writer: Write> {
    writer: Writer,
    levels: Vec<Level>,
    /// Whether a key has been written and its value has not.
    after_key: bool,
}

impl<Writer: Write> JsonWriter<Writer> {
    /// A writer for one document.
    pub const fn new(writer: Writer) -> Self {
        Self { writer, levels: Vec::new(), after_key: false }
    }

    /// Opens an object.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does, like every method here.
    pub fn begin_object(&mut self) -> io::Result<()> {
        self.begin(Container::Object, b"{")
    }

    /// Closes the innermost object.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn end_object(&mut self) -> io::Result<()> {
        self.end(Container::Object, b"}")
    }

    /// Opens an array.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn begin_array(&mut self) -> io::Result<()> {
        self.begin(Container::Array, b"[")
    }

    /// Closes the innermost array.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn end_array(&mut self) -> io::Result<()> {
        self.end(Container::Array, b"]")
    }

    /// Writes the key of the next member of the innermost object.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn key(&mut self, key: &str) -> io::Result<()> {
        let level = self.levels.last_mut().expect("a key is written inside an object");
        assert_eq!(level.container, Container::Object, "a key is written inside an object");
        assert!(!self.after_key, "a key is followed by its value");
        let separator: &[u8] = if level.occupied { b",\n" } else { b"\n" };
        level.occupied = true;
        self.writer.write_all(separator)?;
        self.indent()?;
        write_string(&mut self.writer, key)?;
        self.writer.write_all(b": ")?;
        self.after_key = true;
        Ok(())
    }

    /// Writes a number.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn number(&mut self, number: u64) -> io::Result<()> {
        self.before_value()?;
        write!(self.writer, "{number}")?;
        self.after_value()
    }

    /// Writes a string.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn string(&mut self, text: &str) -> io::Result<()> {
        self.before_value()?;
        write_string(&mut self.writer, text)?;
        self.after_value()
    }

    /// Writes a string whose text `write` produces, without holding the
    /// text in memory: whatever `write` writes is escaped on its way out.
    /// What it writes must be UTF-8 as a whole; it may be cut anywhere.
    ///
    /// # Errors
    ///
    /// Fails if `write` or the underlying writer does.
    pub fn string_from(
        &mut self,
        write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        self.before_value()?;
        self.writer.write_all(b"\"")?;
        write(&mut Escaping { writer: &mut self.writer })?;
        self.writer.write_all(b"\"")?;
        self.after_value()
    }

    /// Writes `true` or `false`.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn boolean(&mut self, truth: bool) -> io::Result<()> {
        self.before_value()?;
        self.writer.write_all(if truth { b"true" } else { b"false" })?;
        self.after_value()
    }

    /// Writes `null`.
    ///
    /// # Errors
    ///
    /// Fails if the underlying writer does.
    pub fn null(&mut self) -> io::Result<()> {
        self.before_value()?;
        self.writer.write_all(b"null")?;
        self.after_value()
    }

    fn begin(&mut self, container: Container, bracket: &[u8]) -> io::Result<()> {
        self.before_value()?;
        self.writer.write_all(bracket)?;
        self.levels.push(Level { container, occupied: false });
        Ok(())
    }

    fn end(&mut self, container: Container, bracket: &[u8]) -> io::Result<()> {
        assert!(!self.after_key, "a key is followed by its value");
        let level = self.levels.pop().expect("a container is closed after it was opened");
        assert_eq!(level.container, container, "a container is closed as what it was opened as");
        if level.occupied {
            self.writer.write_all(b"\n")?;
            self.indent()?;
        }
        self.writer.write_all(bracket)?;
        self.after_value()
    }

    /// Writes what separates a value from what stands before it.
    fn before_value(&mut self) -> io::Result<()> {
        if self.after_key {
            self.after_key = false;
            return Ok(());
        }
        let Some(level) = self.levels.last_mut() else {
            return Ok(());
        };
        assert_eq!(level.container, Container::Array, "a value in an object follows a key");
        let separator: &[u8] = if level.occupied { b",\n" } else { b"\n" };
        level.occupied = true;
        self.writer.write_all(separator)?;
        self.indent()
    }

    /// Ends the document with a line feed once its outermost value is
    /// complete.
    fn after_value(&mut self) -> io::Result<()> {
        if self.levels.is_empty() { self.writer.write_all(b"\n") } else { Ok(()) }
    }

    fn indent(&mut self) -> io::Result<()> {
        for _ in 0..self.levels.len() {
            self.writer.write_all(b"  ")?;
        }
        Ok(())
    }
}

/// Writes `text` as a JSON string, quotes included.
fn write_string(writer: &mut impl Write, text: &str) -> io::Result<()> {
    writer.write_all(b"\"")?;
    Escaping { writer: &mut *writer }.write_all(text.as_bytes())?;
    writer.write_all(b"\"")
}

/// A writer that escapes what passes through it as the inside of a JSON
/// string.
///
/// Only the quotation mark, the backslash and the control characters need
/// escaping, and all of them are single bytes that occur nowhere inside a
/// longer UTF-8 sequence, so the bytes can be handled one at a time and a
/// character cut in two by a chunk boundary passes through intact.
struct Escaping<'writer, Writer: Write> {
    writer: &'writer mut Writer,
}

impl<Writer: Write> Write for Escaping<'_, Writer> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut plain_from = 0;
        for (position, &byte) in bytes.iter().enumerate() {
            let escape: Option<&[u8]> = match byte {
                b'"' => Some(b"\\\""),
                b'\\' => Some(b"\\\\"),
                b'\n' => Some(b"\\n"),
                b'\r' => Some(b"\\r"),
                b'\t' => Some(b"\\t"),
                _ => None,
            };
            if escape.is_none() && byte >= 0x20 {
                continue;
            }
            self.writer.write_all(&bytes[plain_from..position])?;
            match escape {
                Some(escape) => self.writer.write_all(escape)?,
                None => write!(self.writer, "\\u{byte:04x}")?,
            }
            plain_from = position + 1;
        }
        self.writer.write_all(&bytes[plain_from..])?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(write: impl FnOnce(&mut JsonWriter<&mut Vec<u8>>) -> io::Result<()>) -> String {
        let mut bytes = Vec::new();
        write(&mut JsonWriter::new(&mut bytes)).expect("writing to memory succeeds");
        String::from_utf8(bytes).expect("JSON is UTF-8")
    }

    #[test]
    fn an_object_is_written_one_member_to_a_line() {
        let written = document(|json| {
            json.begin_object()?;
            json.key("engine")?;
            json.string("machine")?;
            json.key("beta_steps")?;
            json.number(4)?;
            json.key("finished")?;
            json.boolean(true)?;
            json.key("strategy")?;
            json.null()?;
            json.end_object()
        });
        assert_eq!(
            written,
            "{\n  \"engine\": \"machine\",\n  \"beta_steps\": 4,\n  \"finished\": true,\n  \
             \"strategy\": null\n}\n"
        );
    }

    #[test]
    fn containers_nest_and_empty_ones_stay_on_one_line() {
        let written = document(|json| {
            json.begin_object()?;
            json.key("trace")?;
            json.begin_array()?;
            json.begin_object()?;
            json.key("step")?;
            json.number(0)?;
            json.end_object()?;
            json.number(7)?;
            json.end_array()?;
            json.key("none")?;
            json.begin_array()?;
            json.end_array()?;
            json.key("nothing")?;
            json.begin_object()?;
            json.end_object()?;
            json.end_object()
        });
        assert_eq!(
            written,
            "{\n  \"trace\": [\n    {\n      \"step\": 0\n    },\n    7\n  ],\n  \"none\": [],\n  \
             \"nothing\": {}\n}\n"
        );
    }

    #[test]
    fn a_lone_value_is_a_document() {
        assert_eq!(document(|json| json.number(u64::MAX)), "18446744073709551615\n");
        assert_eq!(document(|json| json.string("λ")), "\"λ\"\n");
    }

    #[test]
    fn strings_are_escaped() {
        let written = document(|json| json.string("a \"b\" \\ c\n\td\r\u{1}\u{1f} λx. x"));
        assert_eq!(written, "\"a \\\"b\\\" \\\\ c\\n\\td\\r\\u0001\\u001f λx. x\"\n");
    }

    #[test]
    fn a_streamed_string_is_escaped_however_it_is_cut() {
        let text = "λa. \"a\"\n";
        let whole = document(|json| json.string(text));
        for cut in 0..=text.len() {
            let streamed = document(|json| {
                json.string_from(|writer| {
                    writer.write_all(&text.as_bytes()[..cut])?;
                    writer.write_all(&text.as_bytes()[cut..])
                })
            });
            assert_eq!(streamed, whole, "cut at byte {cut}");
        }
    }

    #[test]
    #[should_panic(expected = "a value in an object follows a key")]
    fn a_value_without_a_key_in_an_object_is_a_mistake() {
        let mut bytes = Vec::new();
        let mut json = JsonWriter::new(&mut bytes);
        json.begin_object().unwrap();
        let _ = json.number(1);
    }
}
