//! Where binary numerals start to pay off.

use lambda_reduce::Fuel;

use super::measure::{CostError, MeasureOptions, measure_with};
use super::workload::{Numerals, Operation};
use crate::components::Components;
use crate::library::Library;

/// From which number on an operation is cheaper on binary numerals than on
/// Church numerals, for the two costs of the machine that matter most.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Crossover {
    /// The operation that was compared.
    pub operation: Operation,
    /// From where on binary numerals take fewer beta-steps.
    pub beta_steps: BinaryWins,
    /// From where on binary numerals take fewer machine instructions.
    pub instructions: BinaryWins,
    /// The largest number that was checked. Nothing is claimed beyond it.
    pub checked_up_to: u64,
}

/// The outcome of a crossover search for one cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryWins {
    /// At every checked number from this one on, the binary numerals were
    /// strictly cheaper.
    From(u64),
    /// At the largest checked number the Church numerals were at least as
    /// cheap.
    NotYet,
}

impl BinaryWins {
    /// Takes the comparison at the next checked number into account.
    fn observe(&mut self, number: u64, binary: u64, church: u64) {
        *self = match (*self, binary < church) {
            (Self::From(start), true) => Self::From(start),
            (Self::NotYet, true) => Self::From(number),
            (Self::From(_) | Self::NotYet, false) => Self::NotYet,
        };
    }
}

/// The numbers a crossover search looks at, up to `limit`.
///
/// Every number up to 128 is checked. Beyond that the cost of binary
/// arithmetic depends on the pattern of bits far more than on the size of
/// the number, so each power of two `p` contributes the patterns that
/// matter: `p` itself (a one and zeros), `p + p/2 - 1` (a zero below the
/// top, then ones), `p + p/2`, and `2p - 1` (all ones, the hardest number of
/// its length).
#[must_use]
pub fn checked_numbers(limit: u64) -> Vec<u64> {
    const DENSE: u64 = 128;
    let mut numbers: Vec<u64> = (0..=limit.min(DENSE)).collect();
    let mut power = DENSE;
    while power <= limit {
        let half = power / 2;
        // `power - 1 + power` is `2 * power - 1` without the overflow.
        let candidates = [power, power + half - 1, power + half, power - 1 + power];
        numbers.extend(candidates.into_iter().filter(|&number| number <= limit));
        let Some(next) = power.checked_mul(2) else { break };
        power = next;
    }
    numbers.dedup();
    numbers
}

/// Finds from which number on `operation` is cheaper on binary numerals than
/// on Church numerals, among the [`checked_numbers`] up to `limit`.
///
/// Every number is measured in both systems, so `limit` has to stay within
/// what Church numerals can afford: the cost of most operations on them
/// grows linearly or quadratically with the number.
///
/// A search should end on a number that is hard for binary numerals, such
/// as `2ᵏ - 1`. If it ends on a power of two, which they multiply or
/// increment almost for free, a win at that last number alone is reported
/// as a crossover.
///
/// # Errors
///
/// Fails if one of the measurements needs more than `fuel` beta-steps.
pub fn crossover(
    library: &mut Library,
    components: &Components,
    operation: Operation,
    limit: u64,
    fuel: Fuel,
) -> Result<Crossover, CostError> {
    let mut found = Crossover {
        operation,
        beta_steps: BinaryWins::NotYet,
        instructions: BinaryWins::NotYet,
        checked_up_to: 0,
    };
    for number in checked_numbers(limit) {
        let mut machine = |numerals| {
            let term = operation.term(numerals, number, library, components);
            measure_with(library.store(), term, fuel, MeasureOptions::MACHINE_ONLY)
                .map(|measurement| measurement.machine)
        };
        let church = machine(Numerals::Church)?;
        let binary = machine(Numerals::Binary)?;
        found.beta_steps.observe(number, binary.beta_steps, church.beta_steps);
        found.instructions.observe(number, binary.instructions, church.instructions);
        found.checked_up_to = number;
    }
    Ok(found)
}

impl std::fmt::Display for Crossover {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let describe = |wins: BinaryWins| match wins {
            BinaryWins::From(0) => "for every n".to_owned(),
            BinaryWins::From(number) => format!("from n = {number} on"),
            BinaryWins::NotYet => "not yet".to_owned(),
        };
        write!(
            formatter,
            "`{}`, checked to n = {}: binary takes fewer beta-steps {}, fewer instructions {}",
            self.operation.formula(),
            self.checked_up_to,
            describe(self.beta_steps),
            describe(self.instructions),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_numbers_are_dense_at_first_and_then_follow_the_bit_patterns() {
        assert_eq!(checked_numbers(0), [0]);
        assert_eq!(checked_numbers(5), [0, 1, 2, 3, 4, 5]);
        assert_eq!(checked_numbers(128).len(), 129);
        let numbers = checked_numbers(600);
        assert_eq!(numbers[..=128], (0..=128).collect::<Vec<u64>>());
        assert_eq!(numbers[129..], [191, 192, 255, 256, 383, 384, 511, 512]);
        assert_eq!(checked_numbers(511)[129..], [191, 192, 255, 256, 383, 384, 511]);
        assert_eq!(checked_numbers(127).last(), Some(&127));
        let all = checked_numbers(u64::MAX);
        assert!(all.is_sorted());
        assert_eq!(all.last(), Some(&u64::MAX));
    }

    #[test]
    fn a_win_only_counts_if_it_lasts() {
        let mut wins = BinaryWins::NotYet;
        wins.observe(1, 5, 9);
        assert_eq!(wins, BinaryWins::From(1));
        wins.observe(2, 6, 9);
        assert_eq!(wins, BinaryWins::From(1));
        wins.observe(3, 9, 9);
        assert_eq!(wins, BinaryWins::NotYet, "a tie is not a win");
        wins.observe(4, 2, 9);
        assert_eq!(wins, BinaryWins::From(4));
    }
}
