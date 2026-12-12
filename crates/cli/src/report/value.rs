//! One reported fact.

use std::fmt;
use std::io::{self, Write};

use super::json::JsonWriter;

/// A fact in a report.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Value {
    /// An exact count.
    Count(u64),
    /// A count that is only known to be at least this large: the counts of
    /// the lower crates saturate, and the length of a text past its limit
    /// may be a lower bound.
    AtLeast(u64),
    /// A name or a piece of text.
    Text(String),
    /// Yes or no.
    Truth(bool),
    /// Nothing to report here: the fact does not apply, or was not worked
    /// out.
    Absent,
}

impl Value {
    /// A count of the lower crates that saturates at `u64::MAX`: exact
    /// below that, and a lower bound at it.
    #[must_use]
    pub const fn saturating(count: u64) -> Self {
        match count {
            u64::MAX => Self::AtLeast(count),
            count => Self::Count(count),
        }
    }

    /// A count of things in memory.
    #[must_use]
    pub const fn size(count: usize) -> Self {
        // A `usize` is at most 64 bits wide on every platform Rust supports.
        Self::Count(count as u64)
    }

    /// A piece of text.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Whether text aligns the value to the right, as a number.
    pub(super) const fn is_numeric(&self) -> bool {
        matches!(self, Self::Count(_) | Self::AtLeast(_))
    }

    /// Writes the value as JSON: a number, a string, `true`, `false` or
    /// `null`, and a lower bound as the object `{"at_least": n}`, which
    /// cannot be mistaken for an exact count.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write_json<Writer: Write>(&self, json: &mut JsonWriter<Writer>) -> io::Result<()> {
        match self {
            Self::Count(count) => json.number(*count),
            Self::AtLeast(count) => {
                json.begin_object()?;
                json.key("at_least")?;
                json.number(*count)?;
                json.end_object()
            }
            Self::Text(text) => json.string(text),
            Self::Truth(truth) => json.boolean(*truth),
            Self::Absent => json.null(),
        }
    }
}

/// The value as text shows it: `7`, `at least 7`, the text itself, `yes` or
/// `no`, and `-` for nothing.
impl fmt::Display for Value {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Count(count) => formatter.pad(&count.to_string()),
            Self::AtLeast(count) => formatter.pad(&format!("at least {count}")),
            Self::Text(text) => formatter.pad(text),
            Self::Truth(true) => formatter.pad("yes"),
            Self::Truth(false) => formatter.pad("no"),
            Self::Absent => formatter.pad("-"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saturated_count_is_a_lower_bound() {
        assert_eq!(Value::saturating(7), Value::Count(7));
        assert_eq!(Value::saturating(u64::MAX), Value::AtLeast(u64::MAX));
        assert_eq!(Value::size(7), Value::Count(7));
    }

    #[test]
    fn values_print_as_text() {
        assert_eq!(Value::Count(7).to_string(), "7");
        assert_eq!(Value::AtLeast(7).to_string(), "at least 7");
        assert_eq!(Value::text("machine").to_string(), "machine");
        assert_eq!(Value::Truth(true).to_string(), "yes");
        assert_eq!(Value::Truth(false).to_string(), "no");
        assert_eq!(Value::Absent.to_string(), "-");
        assert_eq!(format!("[{:>4}]", Value::Count(7)), "[   7]");
    }

    #[test]
    fn values_print_as_json() {
        let json = |value: Value| {
            let mut bytes = Vec::new();
            value.write_json(&mut JsonWriter::new(&mut bytes)).unwrap();
            String::from_utf8(bytes).unwrap()
        };
        assert_eq!(json(Value::Count(7)), "7\n");
        assert_eq!(json(Value::AtLeast(7)), "{\n  \"at_least\": 7\n}\n");
        assert_eq!(json(Value::text("a \"b\"")), "\"a \\\"b\\\"\"\n");
        assert_eq!(json(Value::Truth(false)), "false\n");
        assert_eq!(json(Value::Absent), "null\n");
    }
}
