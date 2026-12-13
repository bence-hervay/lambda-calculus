//! A value written back as compact JSON, which the reader reads back as
//! the same value.

use std::fmt;

use super::value::{Data, Value};

/// What is left to write.
enum Task<'a> {
    Value(&'a Value),
    Key(&'a str),
    Text(&'static str),
}

impl Value {
    /// Writes the value as compact JSON: no white space, strings escaped
    /// only where JSON requires it (quote, backslash, control characters),
    /// numbers as the text had them.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write(&self, writer: &mut impl fmt::Write) -> fmt::Result {
        let mut pending = vec![Task::Value(self)];
        while let Some(task) = pending.pop() {
            match task {
                Task::Text(text) => writer.write_str(text)?,
                Task::Key(key) => {
                    write_string(writer, key)?;
                    writer.write_char(':')?;
                }
                Task::Value(value) => match &value.data {
                    Data::Null => writer.write_str("null")?,
                    Data::Bool(true) => writer.write_str("true")?,
                    Data::Bool(false) => writer.write_str("false")?,
                    Data::Number(number) => writer.write_str(number.text())?,
                    Data::String(string) => write_string(writer, string)?,
                    Data::Array(values) => {
                        writer.write_char('[')?;
                        pending.push(Task::Text("]"));
                        for (index, value) in values.iter().enumerate().rev() {
                            pending.push(Task::Value(value));
                            if index > 0 {
                                pending.push(Task::Text(","));
                            }
                        }
                    }
                    Data::Object(object) => {
                        writer.write_char('{')?;
                        pending.push(Task::Text("}"));
                        for (index, member) in object.members().iter().enumerate().rev() {
                            pending.push(Task::Value(&member.value));
                            pending.push(Task::Key(&member.key));
                            if index > 0 {
                                pending.push(Task::Text(","));
                            }
                        }
                    }
                },
            }
        }
        Ok(())
    }
}

/// Writes `string` in quotes with JSON's escapes.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write_string(writer: &mut impl fmt::Write, string: &str) -> fmt::Result {
    writer.write_char('"')?;
    let mut start = 0;
    for (at, character) in string.char_indices() {
        let escape = match character {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            '\u{8}' => "\\b",
            '\u{c}' => "\\f",
            control if u32::from(control) < 0x20 => "",
            _ => continue,
        };
        writer.write_str(&string[start..at])?;
        if escape.is_empty() {
            write!(writer, "\\u{:04x}", u32::from(character))?;
        } else {
            writer.write_str(escape)?;
        }
        start = at + character.len_utf8();
    }
    writer.write_str(&string[start..])?;
    writer.write_char('"')
}
