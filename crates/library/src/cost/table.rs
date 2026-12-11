//! The table of measured costs.

use std::fmt;

use lambda_reduce::Fuel;

use super::measure::{Budget, Cost, CostError, measure};
use super::workload::{Numerals, Operation};
use crate::components::Components;
use crate::library::Library;

/// One measured workload.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Row {
    /// The operation that was performed.
    pub operation: Operation,
    /// The number it was performed on.
    pub number: u64,
    /// The numerals the number was written in.
    pub numerals: Numerals,
    /// What it cost.
    pub cost: Cost,
}

/// Measured costs of the same operations on Church and on binary numerals.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CostTable {
    /// One row per operation, number and kind of numeral.
    pub rows: Vec<Row>,
}

impl Operation {
    /// The numbers the cost table measures the operation on, in the given
    /// numerals.
    ///
    /// The numbers shared by both kinds of numeral make the rows that can be
    /// compared; the binary numerals go on to numbers that are out of reach
    /// for unary ones. The numbers are all ones in binary (`2ᵏ - 1`), which
    /// is where carries make binary arithmetic work hardest, except for the
    /// predecessor, which works hardest on powers of two.
    #[must_use]
    pub const fn table_numbers(self, numerals: Numerals) -> &'static [u64] {
        match (self, numerals) {
            (Self::Successor | Self::Add, Numerals::Church) => &[15, 255, 4095],
            (Self::Successor | Self::Add, Numerals::Binary) => &[15, 255, 4095, u32::MAX as u64],
            (Self::Predecessor, Numerals::Church) => &[16, 256, 4096],
            (Self::Predecessor, Numerals::Binary) => &[16, 256, 4096, 1 << 32],
            (Self::Multiply | Self::Compare | Self::Equal, Numerals::Church) => &[15, 255],
            (Self::Multiply | Self::Compare | Self::Equal, Numerals::Binary) => {
                &[15, 255, 4095, u32::MAX as u64]
            }
            (Self::Factorial, Numerals::Church) => &[3, 5, 7],
            (Self::Factorial, Numerals::Binary) => &[3, 5, 7, 20],
            (Self::DotProduct, Numerals::Church) => &[15, 255],
            (Self::DotProduct, Numerals::Binary) => &[15, 255, 4095, (1 << 31) - 1],
        }
    }

    /// A number up to which a crossover search for the operation stays
    /// affordable: as far as Church numerals go within seconds. All ones in
    /// binary, so that the search ends on a number that is hard for the
    /// binary numerals.
    #[must_use]
    pub const fn crossover_limit(self) -> u64 {
        match self {
            Self::Successor | Self::Predecessor | Self::Add => 4095,
            Self::Multiply => 2047,
            Self::Compare | Self::Equal | Self::DotProduct => 255,
            Self::Factorial => 7,
        }
    }
}

impl CostTable {
    /// The budget of every measurement in the standard table.
    pub const BUDGET: Budget = Budget {
        machine: Fuel::steps(20_000_000),
        normal_order: Fuel::steps(20_000),
        normal_order_nodes: 200_000,
    };

    /// Measures every operation on its
    /// [table numbers](Operation::table_numbers) in both numerals.
    ///
    /// The measurements are deterministic: the table depends on the
    /// definitions of the components and on how the engines count, and on
    /// nothing else.
    ///
    /// # Errors
    ///
    /// Fails if a measurement does not fit [`CostTable::BUDGET`], which
    /// would mean that a component has become drastically more expensive.
    pub fn standard(library: &mut Library, components: &Components) -> Result<Self, CostError> {
        let mut rows = Vec::new();
        for operation in Operation::ALL {
            let mut measured = Vec::new();
            for numerals in Numerals::ALL {
                for &number in operation.table_numbers(numerals) {
                    let term = operation.term(numerals, number, library, components);
                    let cost = measure(library.store(), term, Self::BUDGET)?;
                    measured.push(Row { operation, number, numerals, cost });
                }
            }
            // Church before binary at each number; the sort is stable.
            measured.sort_by_key(|row| row.number);
            rows.extend(measured);
        }
        Ok(Self { rows })
    }
}

impl fmt::Display for CostTable {
    /// Writes the table as Markdown.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        const HEADINGS: [&str; 9] = [
            "operation",
            "n",
            "numerals",
            "machine β",
            "instructions",
            "thunks",
            "normal-order β",
            "substitutions",
            "result nodes",
        ];
        let optional = |value: Option<u64>| value.map_or_else(|| "-".into(), |v| v.to_string());
        let cells: Vec<[String; 9]> = self
            .rows
            .iter()
            .map(|row| {
                [
                    row.operation.formula().to_owned(),
                    row.number.to_string(),
                    row.numerals.to_string(),
                    row.cost.machine.beta_steps.to_string(),
                    row.cost.machine.instructions.to_string(),
                    row.cost.machine.thunks_created.to_string(),
                    optional(row.cost.normal_order.map(|metrics| metrics.beta_steps)),
                    optional(row.cost.normal_order.map(|metrics| metrics.substitutions)),
                    row.cost.result.tree_nodes.to_string(),
                ]
            })
            .collect();
        let widths: [usize; 9] = std::array::from_fn(|column| {
            cells
                .iter()
                .map(|row| row[column].chars().count())
                .chain([HEADINGS[column].chars().count()])
                .max()
                .unwrap_or(0)
                // A rule needs a dash besides its colon.
                .max(2)
        });
        // Text columns are flush left, numbers flush right.
        let is_text = |column: usize| matches!(column, 0 | 2);
        let mut write_row = |row: [&str; 9]| {
            for (column, cell) in row.into_iter().enumerate() {
                let width = widths[column];
                if is_text(column) {
                    write!(formatter, "| {cell:<width$} ")?;
                } else {
                    write!(formatter, "| {cell:>width$} ")?;
                }
            }
            writeln!(formatter, "|")
        };
        write_row(HEADINGS)?;
        let rules: [String; 9] = std::array::from_fn(|column| {
            let dashes = "-".repeat(widths[column] - 1);
            if is_text(column) { format!(":{dashes}") } else { format!("{dashes}:") }
        });
        write_row(std::array::from_fn(|column| rules[column].as_str()))?;
        for row in &cells {
            write_row(std::array::from_fn(|column| row[column].as_str()))?;
        }
        Ok(())
    }
}
