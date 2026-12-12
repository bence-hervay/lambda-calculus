//! Writing a [`Report`] out.
//!
//! | module       | format                                   | for                     |
//! |--------------|------------------------------------------|-------------------------|
//! | [`table`]    | aligned columns of plain text            | reading in a terminal   |
//! | [`markdown`] | the same tables in Markdown              | pasting into a document |
//! | [`json`]     | every number, every sample, every counter | other programs          |
//!
//! [`comparison`] writes two sets of reports side by side, and
//! [`mod@reference`] the machine beside Tromp's `nf`, in the same three
//! formats.
//!
//! Each format is a `write` onto any [`std::io::Write`]. The two for people
//! show the same columns: first what the workloads took (the fastest and
//! the median repetition, how far the repetitions were apart, and the rates
//! of the fastest), then what one run of each did in the engine's own
//! units. JSON has all of it.

mod columns;
pub mod comparison;
mod conditions;
pub mod json;
pub mod markdown;
mod number;
pub mod reference;
pub mod table;

use std::fmt;
use std::io::{self, Write};
use std::str::FromStr;

use crate::measure::Report;

/// A way of writing a report out.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Format {
    /// Aligned columns of plain text.
    #[default]
    Table,
    /// JSON: one object, with everything in it.
    Json,
    /// Markdown tables.
    Markdown,
}

impl Format {
    /// Every format.
    pub const ALL: [Self; 3] = [Self::Table, Self::Json, Self::Markdown];

    /// The name of the format, in lower case: what [`FromStr`] reads and
    /// `Display` writes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Table => "table",
            Self::Json => "json",
            Self::Markdown => "markdown",
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A name that is not the name of a [`Format`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownFormat {
    /// The name that was given.
    pub name: String,
}

impl fmt::Display for UnknownFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let known: Vec<&str> = Format::ALL.iter().map(|format| format.name()).collect();
        write!(
            formatter,
            "there is no format called `{}`; the formats are {}",
            self.name,
            known.join(", ")
        )
    }
}

impl std::error::Error for UnknownFormat {}

impl FromStr for Format {
    type Err = UnknownFormat;

    fn from_str(name: &str) -> Result<Self, UnknownFormat> {
        Self::ALL
            .into_iter()
            .find(|format| format.name() == name)
            .ok_or_else(|| UnknownFormat { name: name.to_owned() })
    }
}

/// Writes `report` in the given format.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write(report: &Report, format: Format, writer: &mut impl Write) -> io::Result<()> {
    match format {
        Format::Table => table::write(report, writer),
        Format::Json => json::write(report, writer),
        Format::Markdown => markdown::write(report, writer),
    }
}

/// `report` in the given format, as text.
#[must_use]
pub fn render(report: &Report, format: Format) -> String {
    let mut text = Vec::new();
    write(report, format, &mut text).expect("writing to memory does not fail");
    String::from_utf8(text).expect("every format writes UTF-8")
}

#[cfg(test)]
pub(crate) mod tests;
