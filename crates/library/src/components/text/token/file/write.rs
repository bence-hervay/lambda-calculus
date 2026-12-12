//! Writing a vocabulary file.

use std::fmt::{self, Write};

use super::super::{Entry, Vocabulary};

/// Writes `vocabulary` onto `writer` as a vocabulary file, which
/// [`read`](super::read) reads back as the same vocabulary.
///
/// # Errors
///
/// Fails only if the writer does.
pub fn write(vocabulary: &Vocabulary, writer: &mut impl Write) -> fmt::Result {
    writeln!(writer, "vocabulary {} {}", vocabulary.start(), vocabulary.shortcut())?;
    for (number, entry) in vocabulary.entries().iter().enumerate() {
        match entry {
            Entry::Special(bytes) => {
                write!(writer, "special {number} ")?;
                write_string(bytes, writer)?;
            }
            Entry::Byte(byte) => write!(writer, "byte {number} 0x{byte:02X}")?,
            Entry::Text { bytes, rank } => {
                write!(writer, "text {number} {} ", rank.get())?;
                write_string(bytes, writer)?;
            }
        }
        writer.write_char('\n')?;
    }
    Ok(())
}

/// The vocabulary file of `vocabulary`, as [`write`](fn@write) writes it.
#[must_use]
pub fn text(vocabulary: &Vocabulary) -> String {
    let mut text = String::new();
    write(vocabulary, &mut text).expect("writing to a string cannot fail");
    text
}

/// `bytes` as a string in double quotes: the characters they encode in
/// UTF-8 as themselves, but for the quote, the backslash and control
/// characters, which are escaped, and every other byte as `\xHH`.
fn write_string(bytes: &[u8], writer: &mut impl Write) -> fmt::Result {
    writer.write_char('"')?;
    for chunk in bytes.utf8_chunks() {
        for character in chunk.valid().chars() {
            match character {
                '\\' => writer.write_str("\\\\")?,
                '"' => writer.write_str("\\\"")?,
                '\n' => writer.write_str("\\n")?,
                '\t' => writer.write_str("\\t")?,
                '\r' => writer.write_str("\\r")?,
                control if control.is_control() => {
                    for &byte in control.encode_utf8(&mut [0; 4]).as_bytes() {
                        write!(writer, "\\x{byte:02X}")?;
                    }
                }
                other => writer.write_char(other)?,
            }
        }
        for &byte in chunk.invalid() {
            write!(writer, "\\x{byte:02X}")?;
        }
    }
    writer.write_char('"')
}
