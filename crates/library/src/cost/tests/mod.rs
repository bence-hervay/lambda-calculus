//! The tests of the cost module, sorted by how long their numbers hold.
//!
//! * [`laws`] are facts about how costs grow and how the two kinds of
//!   numeral compare: a degree, a band, a number from which one is cheaper.
//!   They hold for any machine that reduces these terms sensibly, and
//!   **must never be adjusted to a change of the machine**. If one fails
//!   after such a change, the machine got worse or the law was wrong, and
//!   either is worth knowing.
//! * [`definitions`] pins exact numbers that follow from the terms alone:
//!   what normal order does and how large the results are. They move when
//!   a definition changes, and never because the machine did.
//! * [`machine`] pins exact numbers of the machine as it is. They depend on
//!   what the machine shares and on what it counts, and are **regenerated,
//!   with the reason stated in the commit**, when that changes.
//!
//! [`measuring`] and [`workloads`] test how measurements and workloads
//! behave, whatever they come to.

mod definitions;
mod laws;
mod machine;
mod measuring;
mod workloads;

use std::sync::OnceLock;

use lambda_reduce::{Fuel, MachineMetrics};

use super::*;
use crate::StandardLibrary;
use crate::components::Components;
use crate::library::Library;

/// A library and a way to ask what a workload costs.
struct Bench {
    library: Library,
    components: Components,
}

impl Bench {
    /// The fuel of the machine for one measurement in these tests.
    const FUEL: Fuel = Fuel::steps(5_000_000);

    fn new() -> Self {
        let StandardLibrary { library, components } = StandardLibrary::new();
        Self { library, components }
    }

    /// What the machine does, without the stepper.
    fn machine(&mut self, operation: Operation, numerals: Numerals, number: u64) -> MachineMetrics {
        self.measure(operation, numerals, number, Self::FUEL, MeasureOptions::MACHINE_ONLY).machine
    }

    /// What both engines do, within the default limits of normal order.
    fn both(&mut self, operation: Operation, numerals: Numerals, number: u64) -> Measurement {
        self.measure(operation, numerals, number, Self::FUEL, MeasureOptions::DEFAULT)
    }

    fn measure(
        &mut self,
        operation: Operation,
        numerals: Numerals,
        number: u64,
        fuel: Fuel,
        options: MeasureOptions,
    ) -> Measurement {
        let term = operation.term(numerals, number, &mut self.library, &self.components);
        measure_with(self.library.store(), term, fuel, options)
            .unwrap_or_else(|error| panic!("{operation} on {numerals} {number}: {error}"))
    }

    fn beta_steps(&mut self, operation: Operation, numerals: Numerals, number: u64) -> u64 {
        self.machine(operation, numerals, number).beta_steps
    }

    fn crossover(&mut self, operation: Operation, limit: u64) -> Crossover {
        crossover(&mut self.library, &self.components, operation, limit, Self::FUEL)
            .unwrap_or_else(|error| panic!("{operation}: {error}"))
    }
}

/// The standard table, measured once for all the tests that read it.
fn standard_table() -> &'static CostTable {
    static TABLE: OnceLock<CostTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut bench = Bench::new();
        CostTable::standard(&mut bench.library, &bench.components)
            .unwrap_or_else(|error| panic!("the standard table: {error}"))
    })
}

/// How many times as large `larger` is as `smaller`.
fn ratio(larger: u64, smaller: u64) -> f64 {
    larger as f64 / smaller as f64
}

/// The number of `bits` bits that makes the operation work hardest: all
/// ones, or for the predecessor a one and zeros.
fn hardest(operation: Operation, bits: u32) -> u64 {
    match operation {
        Operation::Predecessor => 1 << (bits - 1),
        Operation::Successor
        | Operation::Add
        | Operation::Multiply
        | Operation::Compare
        | Operation::Equal
        | Operation::Factorial
        | Operation::DotProduct => (1 << bits) - 1,
    }
}
