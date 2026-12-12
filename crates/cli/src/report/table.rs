//! The same facts about several things.

use std::io::{self, Write};

use super::json::JsonWriter;
use super::label;
use super::value::Value;

/// Rows of facts under shared keys.
///
/// As text a table is a line of headings and one line per row, the columns
/// two spaces apart, numbers flush right and everything else flush left;
/// as JSON it is an array of objects.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Table {
    keys: Vec<&'static str>,
    rows: Vec<Vec<Value>>,
}

impl Table {
    /// A table without rows whose columns are `keys`, each written in
    /// lower case with underscores.
    #[must_use]
    pub fn new(keys: impl IntoIterator<Item = &'static str>) -> Self {
        Self { keys: keys.into_iter().collect(), rows: Vec::new() }
    }

    /// Adds a row.
    ///
    /// # Panics
    ///
    /// Panics if the row does not have one value for every column.
    pub fn push(&mut self, row: impl IntoIterator<Item = Value>) {
        let row: Vec<Value> = row.into_iter().collect();
        assert_eq!(row.len(), self.keys.len(), "a row has one value for every column");
        self.rows.push(row);
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Writes the table as text. No line ends in spaces.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write_text(&self, writer: &mut dyn Write) -> io::Result<()> {
        let headings: Vec<String> = self.keys.iter().map(|key| label(key)).collect();
        let cells: Vec<Vec<String>> =
            self.rows.iter().map(|row| row.iter().map(Value::to_string).collect()).collect();
        let columns = self.keys.len();
        let widths: Vec<usize> = (0..columns)
            .map(|column| {
                cells
                    .iter()
                    .map(|row| row[column].chars().count())
                    .chain([headings[column].chars().count()])
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        // A column of numbers is flush right; one without any value at all
        // has nothing to say and stays flush left.
        let flush_right: Vec<bool> = (0..columns)
            .map(|column| {
                let mut values = self.rows.iter().map(|row| &row[column]);
                let mut present = values.clone().filter(|value| **value != Value::Absent);
                present.next().is_some()
                    && values.all(|value| value.is_numeric() || *value == Value::Absent)
            })
            .collect();
        let mut line = String::new();
        for row in std::iter::once(&headings).chain(&cells) {
            line.clear();
            for (column, cell) in row.iter().enumerate() {
                if column > 0 {
                    line.push_str("  ");
                }
                let width = widths[column];
                if flush_right[column] {
                    line.push_str(&format!("{cell:>width$}"));
                } else {
                    line.push_str(&format!("{cell:<width$}"));
                }
            }
            writeln!(writer, "{}", line.trim_end())?;
        }
        Ok(())
    }

    /// Writes the table as a JSON array with one object per row.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write_json<Writer: Write>(&self, json: &mut JsonWriter<Writer>) -> io::Result<()> {
        json.begin_array()?;
        for row in &self.rows {
            json.begin_object()?;
            for (key, value) in self.keys.iter().zip(row) {
                json.key(key)?;
                value.write_json(json)?;
            }
            json.end_object()?;
        }
        json.end_array()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Table {
        let mut table = Table::new(["suite", "cases", "normal_form"]);
        table.push([Value::text("combinators"), Value::Count(36), Value::text("λa. a")]);
        table.push([Value::text("data"), Value::Count(1197), Value::Absent]);
        table
    }

    #[test]
    fn text_aligns_numbers_right_and_the_rest_left() {
        let mut text = Vec::new();
        table().write_text(&mut text).unwrap();
        assert_eq!(
            String::from_utf8(text).unwrap(),
            "suite        cases  normal form\n\
             combinators     36  λa. a\n\
             data          1197  -\n"
        );
        assert_eq!(table().len(), 2);
        assert!(!table().is_empty());
    }

    #[test]
    fn widths_count_characters_and_not_bytes() {
        let mut table = Table::new(["term", "nodes"]);
        table.push([Value::text("λλλ"), Value::Count(1)]);
        table.push([Value::text("abcd"), Value::Count(22)]);
        let mut text = Vec::new();
        table.write_text(&mut text).unwrap();
        assert_eq!(String::from_utf8(text).unwrap(), "term  nodes\nλλλ       1\nabcd     22\n");
    }

    #[test]
    fn a_table_without_rows_is_its_headings() {
        let table = Table::new(["suite", "cases"]);
        let mut text = Vec::new();
        table.write_text(&mut text).unwrap();
        assert_eq!(String::from_utf8(text).unwrap(), "suite  cases\n");
        assert!(table.is_empty());
        let mut bytes = Vec::new();
        table.write_json(&mut JsonWriter::new(&mut bytes)).unwrap();
        assert_eq!(bytes, b"[]\n");
    }

    #[test]
    fn json_is_one_object_per_row() {
        let mut bytes = Vec::new();
        table().write_json(&mut JsonWriter::new(&mut bytes)).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "[\n  {\n    \"suite\": \"combinators\",\n    \"cases\": 36,\n    \
             \"normal_form\": \"λa. a\"\n  },\n  {\n    \"suite\": \"data\",\n    \
             \"cases\": 1197,\n    \"normal_form\": null\n  }\n]\n"
        );
    }

    #[test]
    #[should_panic(expected = "a row has one value for every column")]
    fn a_row_of_the_wrong_length_is_a_mistake() {
        Table::new(["suite", "cases"]).push([Value::Count(1)]);
    }
}
