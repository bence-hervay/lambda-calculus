//! The table of measured costs.

mod markdown;

use lambda_reduce::Fuel;
use lambda_term::NodeLimit;

pub use self::markdown::{CostColumns, CostMarkdown};
use super::measure::{CostError, MeasureOptions, Measurement, NormalOrder, measure_with};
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
    pub measurement: Measurement,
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

    /// The [table numbers](Self::table_numbers) at which the cost table
    /// measures normal order as well: the first few of them.
    ///
    /// The stepper shares nothing and rebuilds the term around every redex,
    /// so it is asked only where it finishes within a few thousand steps on
    /// a term of moderate size. Which numbers those are is written down
    /// here instead of being left to a limit that the stepper runs into: a
    /// cell of the table is then empty because of this list, and never
    /// because the stepper came to use more or less memory than it did.
    #[must_use]
    pub const fn stepped_numbers(self, numerals: Numerals) -> &'static [u64] {
        match (self, numerals) {
            (Self::Successor | Self::Add, Numerals::Church) => &[15, 255, 4095],
            (Self::Successor | Self::Add, Numerals::Binary) => &[15, 255, 4095, u32::MAX as u64],
            // The numeral shrinks one beta-step at a time, and is rebuilt
            // for each.
            (Self::Predecessor, Numerals::Church) => &[16, 256],
            (Self::Predecessor, Numerals::Binary) => &[16, 256, 4096, 1 << 32],
            (Self::Multiply, Numerals::Church) => &[15],
            (Self::Multiply, Numerals::Binary) => &[15, 255],
            (Self::Compare | Self::Equal, Numerals::Church) => &[15],
            (Self::Compare | Self::Equal, Numerals::Binary) => &[15, 255, 4095, u32::MAX as u64],
            (Self::Factorial, Numerals::Church | Numerals::Binary) => &[3],
            (Self::DotProduct, Numerals::Church | Numerals::Binary) => &[15],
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
    /// The beta-steps the machine may take for every measurement of the
    /// standard table.
    pub const FUEL: Fuel = Fuel::steps(20_000_000);

    /// How a row of the standard table is measured where normal order is
    /// measured too ([`Operation::stepped_numbers`]): on the machine as it
    /// is by default, and in normal order within twenty thousand beta-steps
    /// and five million nodes, which is some forty times what the stepper
    /// builds for the largest of those rows. The other rows are measured
    /// with the same machine and without the stepper.
    pub const OPTIONS: MeasureOptions = MeasureOptions {
        machine: MeasureOptions::DEFAULT.machine,
        normal_order: NormalOrder::Within {
            fuel: Fuel::steps(20_000),
            nodes: NodeLimit::nodes(5_000_000),
        },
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
    /// Fails if a measurement does not fit [`CostTable::FUEL`], which would
    /// mean that a component has become drastically more expensive.
    ///
    /// # Panics
    ///
    /// Panics if the components were loaded into another library.
    pub fn standard(library: &mut Library, components: &Components) -> Result<Self, CostError> {
        let machine_only = MeasureOptions { normal_order: NormalOrder::Skipped, ..Self::OPTIONS };
        let mut rows = Vec::new();
        for operation in Operation::ALL {
            let mut measured = Vec::new();
            for numerals in Numerals::ALL {
                let stepped = operation.stepped_numbers(numerals);
                for &number in operation.table_numbers(numerals) {
                    let options =
                        if stepped.contains(&number) { Self::OPTIONS } else { machine_only };
                    let term = operation.term(numerals, number, library, components);
                    let measurement = measure_with(library.store(), term, Self::FUEL, options)?;
                    measured.push(Row { operation, number, numerals, measurement });
                }
            }
            // Church before binary at each number; the sort is stable.
            measured.sort_by_key(|row| row.number);
            rows.extend(measured);
        }
        Ok(Self { rows })
    }
}
