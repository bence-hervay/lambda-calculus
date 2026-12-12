//! Reports as Markdown.

use std::io::{self, Write};

use super::columns::{Alignment, Column, LEGEND, TIMES, WORK};
use super::conditions;
use super::table::cells;
use crate::measure::{Entry, Report};

/// Writes `report` as Markdown: the conditions as a list, the two tables of
/// [`table`](super::table), how to read them, and the failures if there are
/// any.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write(report: &Report, writer: &mut impl Write) -> io::Result<()> {
    for line in conditions::lines(&report.conditions) {
        writeln!(writer, "- {}", escape(&line))?;
    }
    writeln!(writer)?;
    write_columns(&TIMES, &report.entries, writer)?;
    writeln!(writer)?;
    write_columns(&WORK, &report.entries, writer)?;
    writeln!(writer)?;
    for line in LEGEND {
        writeln!(writer, "- {}", escape(line))?;
    }
    let failures: Vec<&Entry> = report.failures().collect();
    if !failures.is_empty() {
        writeln!(writer)?;
        writeln!(writer, "**Failed: {} of {} workloads.**", failures.len(), report.entries.len())?;
        writeln!(writer)?;
        for entry in failures {
            if let Err(failure) = &entry.outcome {
                let failure = escape(&failure.to_string());
                writeln!(writer, "- `{}` (size {}): {failure}", entry.name, entry.size)?;
            }
        }
    }
    Ok(())
}

fn write_columns(columns: &[Column], entries: &[Entry], writer: &mut impl Write) -> io::Result<()> {
    let headings: Vec<(&str, Alignment)> =
        columns.iter().map(|column| (column.heading, column.alignment)).collect();
    let rows: Vec<Vec<String>> = entries.iter().map(|entry| cells(columns, entry)).collect();
    write_grid(&headings, &rows, writer)
}

/// Writes rows of cells as a Markdown table. A row with fewer cells than
/// there are headings is filled up with empty ones.
pub(super) fn write_grid(
    headings: &[(&str, Alignment)],
    rows: &[Vec<String>],
    writer: &mut impl Write,
) -> io::Result<()> {
    let titles: Vec<String> = headings.iter().map(|(heading, _)| escape(heading)).collect();
    writeln!(writer, "| {} |", titles.join(" | "))?;
    let rules: Vec<&str> = headings
        .iter()
        .map(|(_, alignment)| match alignment {
            Alignment::Left => ":---",
            Alignment::Right => "---:",
        })
        .collect();
    writeln!(writer, "| {} |", rules.join(" | "))?;
    for row in rows {
        // A failed row has fewer cells; a table row needs all of them.
        let mut cells: Vec<String> = row.iter().map(|cell| escape(cell)).collect();
        cells.resize(headings.len(), String::new());
        writeln!(writer, "| {} |", cells.join(" | "))?;
    }
    Ok(())
}

/// Text that Markdown shows as it is written, on one line: a table cell
/// ends at a bar and a list item at a line break.
pub(super) fn escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '|' => escaped.push_str("\\|"),
            '\n' | '\r' => escaped.push(' '),
            other => escaped.push(other),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_and_line_breaks_cannot_break_a_table() {
        assert_eq!(escape("a|b"), "a\\|b");
        assert_eq!(escape("one\ntwo\r\n"), "one two  ");
        assert_eq!(escape("λf x. f x"), "λf x. f x");
    }
}
