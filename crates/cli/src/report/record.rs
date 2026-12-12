//! Several facts about one thing.

use std::io::{self, Write};

use super::json::JsonWriter;
use super::label;
use super::value::Value;

/// Facts about one thing, each under a key, in the order they were added.
///
/// As text a record is one line per fact with the values in one column; as
/// JSON it is an object.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Record {
    fields: Vec<(String, Value)>,
}

impl Record {
    /// A record without facts.
    #[must_use]
    pub const fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Adds a fact. The key is written in lower case with underscores.
    pub fn push(&mut self, key: impl Into<String>, value: Value) {
        self.fields.push((key.into(), value));
    }

    /// The record with one more fact; see [`push`](Self::push).
    #[must_use]
    pub fn with(mut self, key: impl Into<String>, value: Value) -> Self {
        self.push(key, value);
        self
    }

    /// The facts, in the order they were added.
    #[must_use]
    pub fn fields(&self) -> &[(String, Value)] {
        &self.fields
    }

    /// Writes the record as text: one line per fact, each starting with
    /// `indent`, the values aligned two spaces after the longest key.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write_text(&self, writer: &mut dyn Write, indent: &str) -> io::Result<()> {
        let labels: Vec<String> = self.fields.iter().map(|(key, _)| label(key)).collect();
        let width = labels.iter().map(|label| label.chars().count()).max().unwrap_or(0);
        for (label, (_, value)) in labels.iter().zip(&self.fields) {
            writeln!(writer, "{indent}{label:<width$}  {value}")?;
        }
        Ok(())
    }

    /// Writes the record as a JSON object.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write_json<Writer: Write>(&self, json: &mut JsonWriter<Writer>) -> io::Result<()> {
        json.begin_object()?;
        self.write_members(json)?;
        json.end_object()
    }

    /// Writes the facts as members of the JSON object that is open, so
    /// that a command can put more next to them.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write_members<Writer: Write>(&self, json: &mut JsonWriter<Writer>) -> io::Result<()> {
        for (key, value) in &self.fields {
            json.key(key)?;
            value.write_json(json)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Record {
        Record::new()
            .with("tree_nodes", Value::Count(7))
            .with("named_bytes", Value::AtLeast(100))
            .with("normal", Value::Truth(true))
    }

    #[test]
    fn text_aligns_the_values_after_the_longest_key() {
        let mut text = Vec::new();
        record().write_text(&mut text, "").unwrap();
        assert_eq!(
            String::from_utf8(text).unwrap(),
            "tree nodes   7\nnamed bytes  at least 100\nnormal       yes\n"
        );
    }

    #[test]
    fn text_can_be_indented() {
        let mut text = Vec::new();
        Record::new().with("a", Value::Count(1)).write_text(&mut text, "  ").unwrap();
        assert_eq!(String::from_utf8(text).unwrap(), "  a  1\n");
    }

    #[test]
    fn json_keeps_the_keys_and_the_order() {
        let mut bytes = Vec::new();
        record().write_json(&mut JsonWriter::new(&mut bytes)).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "{\n  \"tree_nodes\": 7,\n  \"named_bytes\": {\n    \"at_least\": 100\n  },\n  \
             \"normal\": true\n}\n"
        );
    }

    #[test]
    fn an_empty_record_writes_nothing_as_text_and_an_empty_object_as_json() {
        let mut text = Vec::new();
        Record::new().write_text(&mut text, "").unwrap();
        assert!(text.is_empty());
        let mut bytes = Vec::new();
        Record::new().write_json(&mut JsonWriter::new(&mut bytes)).unwrap();
        assert_eq!(bytes, b"{}\n");
    }
}
