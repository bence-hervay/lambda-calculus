//! Writing a [`ReferenceReport`] out: the machine beside Tromp's `nf`, in
//! the formats of a report.
//!
//! The formats for people have the conditions, one row per workload, the
//! workloads that need a word of explanation, and how to read it all. JSON
//! has the same, with every sample.

mod json;

use std::io::{self, Write};

use super::columns::Alignment;
use super::number::{grouped, milliseconds, percent};
use super::{Format, conditions, markdown, table};
use crate::measure::Times;
use crate::reference::{Beside, ReferenceEntry, ReferenceReport};

/// What stands in a cell that has no number.
const NOTHING: &str = "-";

/// The headings of the table of workloads.
const HEADINGS: [(&str, Alignment); 11] = [
    ("workload", Alignment::Left),
    ("size", Alignment::Right),
    ("terms", Alignment::Right),
    ("machine ms", Alignment::Right),
    ("quiet", Alignment::Right),
    ("spread", Alignment::Right),
    ("nf ms", Alignment::Right),
    ("nf own ms", Alignment::Right),
    ("nf steps", Alignment::Right),
    ("machine/nf", Alignment::Right),
    ("normal form", Alignment::Left),
];

/// The lines under the table that say how to read it.
const LEGEND: [&str; 6] = [
    "`machine ms` is the shortest time of the machine as the harness reports it: reducing the \
     terms and reading their normal forms back into the store, in this process. It is the \
     shortest of the quiet repetitions where `quiet` says there were any; `spread` is (max - \
     min) / min over the same repetitions.",
    "`nf ms` is the shortest wall time of Tromp's `nf` on the same terms, over as many runs as \
     the machine had repetitions: starting the process, reading the term as BLC, translating it \
     to combinators, reducing, eta-reducing and printing the normal form. `nf own ms` is the \
     time `nf` reports for itself, processor time from the start of the reduction to the end of \
     printing, in whole milliseconds. It prints one character at a time and flushes each, so a \
     large normal form costs it much of that time.",
    "`nf steps` counts the steps of its combinator machine, which are not beta-steps.",
    "`machine/nf` is `machine ms` over `nf own ms`: below 1, the machine is faster.",
    "`normal form` says whether both arrived at the same normal forms. `nf` eta-reduces what it \
     prints, so both are compared eta-reduced, as de Bruijn terms in one store.",
    "Both ran on the processors this command may use: pin it to one with `taskset`, and `nf` \
     runs there too. `nf` recurses over the term it prints, so it runs with the largest stack \
     the system allows.",
];

/// Writes `report` in the given format.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write(report: &ReferenceReport, format: Format, writer: &mut impl Write) -> io::Result<()> {
    match format {
        Format::Table => write_table(report, writer),
        Format::Markdown => write_markdown(report, writer),
        Format::Json => json::write(report, writer),
    }
}

/// `report` in the given format, as text.
#[must_use]
pub fn render(report: &ReferenceReport, format: Format) -> String {
    let mut text = Vec::new();
    write(report, format, &mut text).expect("writing to memory does not fail");
    String::from_utf8(text).expect("every format writes UTF-8")
}

fn write_table(report: &ReferenceReport, writer: &mut impl Write) -> io::Result<()> {
    writeln!(writer, "Reference: {}.", report.reference)?;
    for line in conditions::lines(&report.conditions) {
        writeln!(writer, "{line}")?;
    }
    writeln!(writer)?;
    let rows: Vec<Vec<String>> = report.entries.iter().map(cells).collect();
    table::write_grid(&HEADINGS, &rows, writer)?;
    let notes = notes(report);
    if !notes.is_empty() {
        writeln!(writer)?;
        for (name, note) in notes {
            writeln!(writer, "  {name}: {note}")?;
        }
    }
    writeln!(writer)?;
    for line in LEGEND {
        writeln!(writer, "{line}")?;
    }
    Ok(())
}

fn write_markdown(report: &ReferenceReport, writer: &mut impl Write) -> io::Result<()> {
    let escape = markdown::escape;
    writeln!(writer, "- Reference: {}.", escape(&report.reference))?;
    for line in conditions::lines(&report.conditions) {
        writeln!(writer, "- {}", escape(&line))?;
    }
    writeln!(writer)?;
    let rows: Vec<Vec<String>> = report.entries.iter().map(cells).collect();
    markdown::write_grid(&HEADINGS, &rows, writer)?;
    writeln!(writer)?;
    for (name, note) in notes(report) {
        writeln!(writer, "- `{name}`: {}", escape(&note))?;
    }
    for line in LEGEND {
        writeln!(writer, "- {}", escape(line))?;
    }
    Ok(())
}

/// The cells of one row.
fn cells(entry: &ReferenceEntry) -> Vec<String> {
    let mut cells = vec![entry.name.clone(), entry.size.to_string()];
    let beside: &Beside = match &entry.outcome {
        Ok(beside) => beside,
        Err(_) => {
            cells.resize(HEADINGS.len() - 1, NOTHING.to_owned());
            cells.push("not compared".to_owned());
            return cells;
        }
    };
    let quiet = if beside.machine_quiet { beside.machine.samples().len() } else { 0 };
    cells.extend([
        beside.terms.to_string(),
        milliseconds(beside.machine.minimum()),
        format!("{quiet}/{}", beside.repetitions),
        percent(beside.machine.spread()),
    ]);
    match &beside.reference {
        Ok(times) => {
            let own = times.own.as_ref().map(Times::minimum);
            let ratio = own
                .filter(|own| !own.is_zero())
                .map(|own| beside.machine.minimum().as_secs_f64() / own.as_secs_f64());
            cells.extend([
                milliseconds(times.wall.minimum()),
                own.map_or_else(|| NOTHING.to_owned(), milliseconds),
                times.steps.map_or_else(|| NOTHING.to_owned(), grouped),
                ratio.map_or_else(|| NOTHING.to_owned(), |ratio| format!("{ratio:.3}")),
                times.agreement.name().to_owned(),
            ]);
        }
        Err(_) => {
            cells.resize(HEADINGS.len() - 1, NOTHING.to_owned());
            cells.push("nf failed".to_owned());
        }
    }
    cells
}

/// The workloads whose row does not say everything: why one was not
/// compared, why `nf` failed, or which term the normal forms differ on.
fn notes(report: &ReferenceReport) -> Vec<(String, String)> {
    report
        .entries
        .iter()
        .filter_map(|entry| {
            let note = match &entry.outcome {
                Err(unmeasured) => unmeasured.to_string(),
                Ok(Beside { reference: Err(problem), .. }) => problem.to_string(),
                Ok(Beside { reference: Ok(times), .. }) if !times.agreement.is_same() => {
                    times.agreement.to_string()
                }
                Ok(_) => return None,
            };
            Some((entry.name.clone(), note))
        })
        .collect()
}

#[cfg(test)]
mod tests;
