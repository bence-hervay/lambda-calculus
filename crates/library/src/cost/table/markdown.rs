//! The cost table as Markdown.

use std::fmt;

use lambda_term::option::named_option;

use super::{CostTable, Row};
use crate::cost::measure::{NormalOrder, describe_machine};

/// Which of the costs a printed table shows.
///
/// The two halves are kept apart because they change for different
/// reasons. What the machine did depends on how the machine works: its
/// numbers move when it learns to share more. What normal order did, and
/// how large the result is, depends on the term and on nothing else.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CostColumns {
    /// Every column.
    All,
    /// What the machine did: beta-steps, instructions and thunks.
    Machine,
    /// What normal order did, and the size of the result.
    NormalOrder,
}

named_option! {
    CostColumns: "set of columns" {
        All => "all",
        Machine => "machine",
        NormalOrder => "normal-order",
    }
}

/// A [`CostTable`] that prints as a Markdown table with some of its
/// columns: the value of [`CostTable::markdown`].
#[derive(Clone, Copy, Debug)]
pub struct CostMarkdown<'table> {
    table: &'table CostTable,
    columns: CostColumns,
}

/// One column of the printed table.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Column {
    Operation,
    Number,
    Numerals,
    MachineBetaSteps,
    Instructions,
    Thunks,
    NormalOrderBetaSteps,
    Substitutions,
    ResultNodes,
}

impl Column {
    const WORKLOAD: [Self; 3] = [Self::Operation, Self::Number, Self::Numerals];
    const MACHINE: [Self; 3] = [Self::MachineBetaSteps, Self::Instructions, Self::Thunks];
    const NORMAL_ORDER: [Self; 3] =
        [Self::NormalOrderBetaSteps, Self::Substitutions, Self::ResultNodes];

    const fn heading(self) -> &'static str {
        match self {
            Self::Operation => "operation",
            Self::Number => "n",
            Self::Numerals => "numerals",
            Self::MachineBetaSteps => "machine β",
            Self::Instructions => "instructions",
            Self::Thunks => "thunks",
            Self::NormalOrderBetaSteps => "normal-order β",
            Self::Substitutions => "substitutions",
            Self::ResultNodes => "result nodes",
        }
    }

    /// Text is flush left, numbers are flush right.
    const fn is_text(self) -> bool {
        matches!(self, Self::Operation | Self::Numerals)
    }

    fn cell(self, row: &Row) -> String {
        let optional = |value: Option<u64>| value.map_or_else(|| "-".into(), |v| v.to_string());
        match self {
            Self::Operation => row.operation.formula().to_owned(),
            Self::Number => row.number.to_string(),
            Self::Numerals => row.numerals.to_string(),
            Self::MachineBetaSteps => row.measurement.machine.beta_steps.to_string(),
            Self::Instructions => row.measurement.machine.instructions.to_string(),
            Self::Thunks => row.measurement.machine.thunks_created.to_string(),
            Self::NormalOrderBetaSteps => {
                optional(row.measurement.normal_order.measured().map(|metrics| metrics.beta_steps))
            }
            Self::Substitutions => optional(
                row.measurement.normal_order.measured().map(|metrics| metrics.substitutions),
            ),
            Self::ResultNodes => row.measurement.result.tree_nodes.to_string(),
        }
    }
}

impl CostColumns {
    fn columns(self) -> Vec<Column> {
        let mut columns = Column::WORKLOAD.to_vec();
        match self {
            Self::All => {
                columns.extend(Column::MACHINE);
                columns.extend(Column::NORMAL_ORDER);
            }
            Self::Machine => columns.extend(Column::MACHINE),
            Self::NormalOrder => columns.extend(Column::NORMAL_ORDER),
        }
        columns
    }
}

impl CostTable {
    /// The table as Markdown, with the given columns.
    #[must_use]
    pub const fn markdown(&self, columns: CostColumns) -> CostMarkdown<'_> {
        CostMarkdown { table: self, columns }
    }

    /// What the [standard](Self::standard) table was measured with, in
    /// words, as far as it matters to the given columns: the options of the
    /// machine, the limits of normal order.
    #[must_use]
    pub fn standard_conditions(columns: CostColumns) -> String {
        let machine = format!("The machine ran with {}.", describe_machine(Self::OPTIONS.machine));
        let normal_order = match Self::OPTIONS.normal_order {
            NormalOrder::Skipped => "Normal order was not measured.".to_owned(),
            NormalOrder::Within { fuel, nodes: _ } => format!(
                "Normal order was measured at the smaller numbers only, where it finishes \
                 within {} beta-steps; a dash stands where it was not asked.",
                fuel.get()
            ),
        };
        match columns {
            CostColumns::All => format!("{machine} {normal_order}"),
            CostColumns::Machine => machine,
            CostColumns::NormalOrder => normal_order,
        }
    }

    /// The text this crate keeps of the standard table, which its
    /// documentation shows and its tests compare with what they measure:
    /// the [conditions](Self::standard_conditions) and then the
    /// [table](Self::markdown).
    #[must_use]
    pub fn documented(&self, columns: CostColumns) -> String {
        format!("{}\n\n{}", Self::standard_conditions(columns), self.markdown(columns))
    }
}

impl fmt::Display for CostMarkdown<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let columns = self.columns.columns();
        let cells: Vec<Vec<String>> = self
            .table
            .rows
            .iter()
            .map(|row| columns.iter().map(|column| column.cell(row)).collect())
            .collect();
        let widths: Vec<usize> = columns
            .iter()
            .enumerate()
            .map(|(position, column)| {
                cells
                    .iter()
                    .map(|row| row[position].chars().count())
                    .chain([column.heading().chars().count()])
                    .max()
                    .unwrap_or(0)
                    // A rule needs a dash besides its colon.
                    .max(2)
            })
            .collect();
        let mut write_row = |row: &mut dyn Iterator<Item = &str>| {
            for ((cell, column), &width) in row.zip(&columns).zip(&widths) {
                if column.is_text() {
                    write!(formatter, "| {cell:<width$} ")?;
                } else {
                    write!(formatter, "| {cell:>width$} ")?;
                }
            }
            writeln!(formatter, "|")
        };
        write_row(&mut columns.iter().map(|column| column.heading()))?;
        let rules: Vec<String> = columns
            .iter()
            .zip(&widths)
            .map(|(column, width)| {
                let dashes = "-".repeat(width - 1);
                if column.is_text() { format!(":{dashes}") } else { format!("{dashes}:") }
            })
            .collect();
        write_row(&mut rules.iter().map(String::as_str))?;
        for row in &cells {
            write_row(&mut row.iter().map(String::as_str))?;
        }
        Ok(())
    }
}

impl fmt::Display for CostTable {
    /// Writes the table as Markdown, with every column.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.markdown(CostColumns::All).fmt(formatter)
    }
}
