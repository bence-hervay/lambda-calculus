//! The list of workloads.

use std::io::{self, Write};

use crate::workload::Workload;

/// Writes one line per workload: its name, the engine, the size it is
/// measured at, its quick size, what the size counts, and what it does.
pub(super) fn write(workloads: &[Workload], writer: &mut impl Write) -> io::Result<()> {
    let headings = ["workload", "engine", "size", "quick", "the size is", "what it does"];
    let rows: Vec<[String; 6]> = workloads
        .iter()
        .map(|workload| {
            [
                workload.name.clone(),
                workload.engine.to_string(),
                workload.size.to_string(),
                workload.quick_size.to_string(),
                workload.size_unit.to_owned(),
                workload.summary.clone(),
            ]
        })
        .collect();
    let width = |position: usize| {
        let cells = rows.iter().map(|row| row[position].chars().count());
        cells.fold(headings[position].len(), usize::max)
    };
    let widths: [usize; 6] = std::array::from_fn(width);
    let mut line = |cells: [&str; 6]| {
        let mut text = String::new();
        for (position, cell) in cells.into_iter().enumerate() {
            let width = widths[position];
            // Sizes are numbers and line up on the right.
            if position == 2 || position == 3 {
                text.push_str(&format!("{cell:>width$}  "));
            } else {
                text.push_str(&format!("{cell:<width$}  "));
            }
        }
        writeln!(writer, "{}", text.trim_end())
    };
    line(headings)?;
    for row in &rows {
        line(row.each_ref().map(String::as_str))?;
    }
    Ok(())
}
