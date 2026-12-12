//! Reports as aligned columns of plain text.

use std::io::{self, Write};

use super::columns::{Alignment, Column, LEGEND, TIMES, WORK};
use super::conditions;
use crate::measure::{Entry, Report};

/// What a row says in place of its numbers when its workload failed.
pub(super) const FAILED: &str = "FAILED";

/// The cells of one row: the workload's numbers, or its name, its size and
/// [`FAILED`].
pub(super) fn cells(columns: &[Column], entry: &Entry) -> Vec<String> {
    match &entry.outcome {
        Ok(measurement) => columns.iter().map(|column| (column.cell)(entry, measurement)).collect(),
        Err(_) => vec![entry.name.clone(), entry.size.to_string(), FAILED.to_owned()],
    }
}

/// Writes `report` as two tables, what the workloads took and what they
/// did, with the conditions above them and how to read them below.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write(report: &Report, writer: &mut impl Write) -> io::Result<()> {
    for line in conditions::lines(&report.conditions) {
        writeln!(writer, "{line}")?;
    }
    writeln!(writer)?;
    write_columns(&TIMES, &report.entries, writer)?;
    writeln!(writer)?;
    write_columns(&WORK, &report.entries, writer)?;
    writeln!(writer)?;
    for line in LEGEND {
        writeln!(writer, "{line}")?;
    }
    let failures: Vec<&Entry> = report.failures().collect();
    if !failures.is_empty() {
        writeln!(writer)?;
        writeln!(writer, "Failed: {} of {} workloads.", failures.len(), report.entries.len())?;
        for entry in failures {
            if let Err(failure) = &entry.outcome {
                writeln!(writer, "  {} (size {}): {failure}", entry.name, entry.size)?;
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

/// Writes rows of cells under their headings, each column as wide as its
/// widest cell. A row may have fewer cells than there are headings: what it
/// ends with stands as it is, and does not widen its column.
pub(super) fn write_grid(
    headings: &[(&str, Alignment)],
    rows: &[Vec<String>],
    writer: &mut impl Write,
) -> io::Result<()> {
    // A failed row ends early, and what it ends with is not a number of the
    // column it happens to stand in.
    let ends_early =
        |row: &[String], position: usize| row.len() < headings.len() && position + 1 == row.len();
    let width = |position: usize| {
        let cells = rows.iter().filter(|row| !ends_early(row, position));
        let cells = cells.filter_map(|row| row.get(position));
        cells
            .map(|cell| cell.chars().count())
            .fold(headings[position].0.chars().count(), usize::max)
    };
    let widths: Vec<usize> = (0..headings.len()).map(width).collect();
    let line = |cells: &[String]| {
        let mut line = String::new();
        for (position, cell) in cells.iter().enumerate() {
            if position > 0 {
                line.push_str("  ");
            }
            let width = widths[position];
            match headings[position].1 {
                _ if ends_early(cells, position) => line.push_str(cell),
                Alignment::Left => line.push_str(&format!("{cell:<width$}")),
                Alignment::Right => line.push_str(&format!("{cell:>width$}")),
            }
        }
        line.trim_end().to_owned()
    };
    let titles: Vec<String> = headings.iter().map(|(heading, _)| (*heading).to_owned()).collect();
    writeln!(writer, "{}", line(&titles))?;
    let rules: Vec<String> = widths.iter().map(|&width| "-".repeat(width)).collect();
    writeln!(writer, "{}", line(&rules))?;
    for row in rows {
        writeln!(writer, "{}", line(row))?;
    }
    Ok(())
}
