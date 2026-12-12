//! Writing a [`Comparison`] out, in the formats of a report.
//!
//! The formats for people have the reports of each side, the conditions
//! the sides do not share, one row per workload, a summary, the workloads
//! that need a word of explanation, and how to read it all. JSON has the
//! same, with every number.

mod json;

use std::io::{self, Write};

use super::columns::Alignment;
use super::number::{grouped, millions, milliseconds, percent};
use super::{Format, markdown, table};
use crate::compare::{Comparison, Pooled, Row, Standing, Verdict};

/// What stands in a cell that has no number.
const NOTHING: &str = "-";

/// The headings of the table of workloads.
const HEADINGS: [(&str, Alignment); 12] = [
    ("workload", Alignment::Left),
    ("size", Alignment::Right),
    ("before ms", Alignment::Right),
    ("after ms", Alignment::Right),
    ("after/before", Alignment::Right),
    ("verdict", Alignment::Left),
    ("quiet before", Alignment::Right),
    ("quiet after", Alignment::Right),
    ("spread before", Alignment::Right),
    ("spread after", Alignment::Right),
    ("M beta/s before", Alignment::Right),
    ("M beta/s after", Alignment::Right),
];

/// The headings of the table of conditions.
const CONDITION_HEADINGS: [(&str, Alignment); 3] = [
    ("conditions that differ", Alignment::Left),
    ("before", Alignment::Left),
    ("after", Alignment::Left),
];

/// The lines under the table that say how to read it.
const LEGEND: [&str; 4] = [
    "A side is judged by its quiet repetitions, pooled over its reports: `before ms` and `after \
     ms` are the shortest of them, `spread` is (max - min) / min over them, and `quiet` is how \
     many they are out of all that were timed.",
    "`after/before` is the ratio of the two shortest times: below 1, the workload has become \
     faster.",
    "`faster` and `slower` mean that the quiet repetitions of the two sides do not overlap. \
     `inside the noise` means that they do: the ratio is then no finding, whichever way it \
     points.",
    "`disturbed` means that a side had no quiet repetition. Its times are of all its \
     repetitions, its ratio says nothing, and the workload is to be measured again.",
];

/// Writes `comparison` in the given format.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write(comparison: &Comparison, format: Format, writer: &mut impl Write) -> io::Result<()> {
    match format {
        Format::Table => write_table(comparison, writer),
        Format::Markdown => write_markdown(comparison, writer),
        Format::Json => json::write(comparison, writer),
    }
}

/// `comparison` in the given format, as text.
#[must_use]
pub fn render(comparison: &Comparison, format: Format) -> String {
    let mut text = Vec::new();
    write(comparison, format, &mut text).expect("writing to memory does not fail");
    String::from_utf8(text).expect("every format writes UTF-8")
}

fn write_table(comparison: &Comparison, writer: &mut impl Write) -> io::Result<()> {
    writeln!(writer, "Before: {}.", comparison.before.join(", "))?;
    writeln!(writer, "After: {}.", comparison.after.join(", "))?;
    writeln!(writer)?;
    let conditions = condition_rows(comparison);
    if conditions.is_empty() {
        writeln!(writer, "Conditions: the same in every report.")?;
    } else {
        table::write_grid(&CONDITION_HEADINGS, &conditions, writer)?;
    }
    writeln!(writer)?;
    let rows: Vec<Vec<String>> = comparison.rows.iter().map(cells).collect();
    table::write_grid(&HEADINGS, &rows, writer)?;
    writeln!(writer)?;
    for line in summary(comparison) {
        writeln!(writer, "{line}")?;
    }
    let notes = notes(comparison);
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

fn write_markdown(comparison: &Comparison, writer: &mut impl Write) -> io::Result<()> {
    let escape = markdown::escape;
    writeln!(writer, "- Before: {}.", escape(&comparison.before.join(", ")))?;
    writeln!(writer, "- After: {}.", escape(&comparison.after.join(", ")))?;
    let conditions = condition_rows(comparison);
    if conditions.is_empty() {
        writeln!(writer, "- Conditions: the same in every report.")?;
    } else {
        writeln!(writer)?;
        markdown::write_grid(&CONDITION_HEADINGS, &conditions, writer)?;
    }
    writeln!(writer)?;
    let rows: Vec<Vec<String>> = comparison.rows.iter().map(cells).collect();
    markdown::write_grid(&HEADINGS, &rows, writer)?;
    writeln!(writer)?;
    for line in summary(comparison) {
        writeln!(writer, "{}", escape(&line))?;
    }
    writeln!(writer)?;
    for (name, note) in notes(comparison) {
        writeln!(writer, "- `{name}`: {}", escape(&note))?;
    }
    for line in LEGEND {
        writeln!(writer, "- {}", escape(line))?;
    }
    Ok(())
}

/// One row of the table of conditions per condition that differs.
fn condition_rows(comparison: &Comparison) -> Vec<Vec<String>> {
    comparison
        .conditions
        .iter()
        .map(|difference| {
            vec![
                difference.name.clone(),
                difference.before.join(" | "),
                difference.after.join(" | "),
            ]
        })
        .collect()
}

/// The cells of one row of the table of workloads.
fn cells(row: &Row) -> Vec<String> {
    let measured = |standing: &Standing| match standing {
        Standing::Measured(pooled) => Some(pooled.clone()),
        Standing::Failed(_) | Standing::Unsteady(_) | Standing::Absent => None,
    };
    let (before, after) = (measured(&row.before), measured(&row.after));
    let cell = |side: &Option<Pooled>, text: fn(&Pooled) -> String| {
        side.as_ref().map_or_else(|| NOTHING.to_owned(), text)
    };
    let size = match (&before, &after) {
        (Some(before), Some(after)) if before.size != after.size => {
            format!("{} | {}", before.size, after.size)
        }
        (Some(side), _) | (None, Some(side)) => side.size.to_string(),
        (None, None) => NOTHING.to_owned(),
    };
    let time = |pooled: &Pooled| milliseconds(pooled.times.minimum());
    let quiet = |pooled: &Pooled| {
        let quiet = if pooled.quiet { pooled.times.samples().len() } else { 0 };
        format!("{quiet}/{}", pooled.repetitions)
    };
    let spread = |pooled: &Pooled| percent(pooled.times.spread());
    let rate = |pooled: &Pooled| {
        pooled.beta_steps_per_second().map_or_else(|| NOTHING.to_owned(), millions)
    };
    vec![
        row.name.clone(),
        size,
        cell(&before, time),
        cell(&after, time),
        row.ratio().map_or_else(|| NOTHING.to_owned(), |ratio| format!("{ratio:.3}")),
        row.verdict().name().to_owned(),
        cell(&before, quiet),
        cell(&after, quiet),
        cell(&before, spread),
        cell(&after, spread),
        cell(&before, rate),
        cell(&after, rate),
    ]
}

/// What the rows come to.
fn summary(comparison: &Comparison) -> Vec<String> {
    let counted: Vec<String> = Verdict::ALL
        .into_iter()
        .map(|verdict| (comparison.count(verdict), verdict))
        .filter(|(count, _)| *count > 0)
        .map(|(count, verdict)| format!("{count} {verdict}"))
        .collect();
    let workloads = comparison.rows.len();
    let noun = if workloads == 1 { "workload" } else { "workloads" };
    let mut lines = vec![if counted.is_empty() {
        format!("{workloads} {noun}.")
    } else {
        format!("{workloads} {noun}: {}.", counted.join(", "))
    }];
    let decided = comparison.mean_ratio(&[Verdict::Faster, Verdict::Slower]);
    let quiet = comparison.mean_ratio(&[Verdict::Faster, Verdict::Slower, Verdict::InsideTheNoise]);
    if let Some((mean, rows)) = quiet {
        let decided = decided.map_or_else(String::new, |(mean, rows)| {
            format!(", and {mean:.3} over the {rows} of them that are faster or slower")
        });
        lines.push(format!(
            "Geometric mean of after/before: {mean:.3} over the {rows} compared in quiet{decided}."
        ));
    }
    lines
}

/// What is to be said about single workloads: why a side has no time, and
/// which counts the change has moved.
fn notes(comparison: &Comparison) -> Vec<(String, String)> {
    let mut notes = Vec::new();
    for row in &comparison.rows {
        let mut note = |text: String| notes.push((row.name.clone(), text));
        for (side, standing) in [("before", &row.before), ("after", &row.after)] {
            match standing {
                Standing::Measured(_) => {}
                Standing::Failed(failure) => note(format!("failed {side}: {failure}")),
                Standing::Unsteady(reason) => {
                    note(format!("no single measurement {side}: {reason}"));
                }
                Standing::Absent => note(format!("not in the reports {side}")),
            }
        }
        if let (Standing::Measured(before), Standing::Measured(after)) = (&row.before, &row.after) {
            if before.size != after.size {
                note(format!("measured at size {} before and {} after", before.size, after.size));
            }
        }
        let count = |count: Option<u64>| count.map_or_else(|| "nothing".to_owned(), grouped);
        let moved: Vec<String> = row
            .moved_counts()
            .into_iter()
            .map(|(counter, before, after)| {
                format!("{counter} {} before and {} after", count(before), count(after))
            })
            .collect();
        if !moved.is_empty() {
            note(format!("counts moved: {}", moved.join(", ")));
        }
    }
    notes
}

#[cfg(test)]
mod tests;
