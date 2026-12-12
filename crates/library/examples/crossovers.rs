//! Prints, for every operation that exists on both kinds of numeral, from
//! which number on the binary numerals are cheaper than the Church numerals.
//!
//! ```sh
//! cargo run -p lambda-library --example crossovers
//! ```
//!
//! Counted in beta-steps, the square and the dot product cross over at
//! numbers that Church numerals cannot be measured at one by one: the
//! square of 4095 alone has 33 million nodes. With the argument `dense` the
//! example therefore also measures the binary operation at every number up
//! to 16 384 and compares it with the cost of the Church operation as given
//! by a formula, after checking the formula where that is affordable:
//!
//! ```sh
//! cargo run --release -p lambda-library --example crossovers dense
//! ```

use lambda_library::cost::{
    CostError, CostTable, MeasureOptions, Numerals, Operation, checked_numbers, crossover,
    measure_with,
};
use lambda_library::{Components, Library, StandardLibrary};

fn main() {
    let dense = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("dense") => true,
        Some(other) => {
            eprintln!("unknown argument `{other}`; the only one is `dense`");
            std::process::exit(2);
        }
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for operation in Operation::ALL {
        let limit = operation.crossover_limit();
        let fuel = CostTable::FUEL;
        match crossover(&mut library, &components, operation, limit, fuel) {
            Ok(crossover) => println!("{crossover}"),
            Err(error) => println!("`{}`: {error}", operation.formula()),
        }
    }
    if dense {
        for formula in ChurchFormula::KNOWN {
            let operation = formula.operation.formula();
            match last_church_win(&mut library, &components, formula) {
                Ok(last) => println!(
                    "`{operation}`, every n from 2 to {DENSE_LIMIT}: the last n at which Church \
                     numerals take no more beta-steps than binary ones is {last}"
                ),
                Err(error) => println!("`{operation}`: {error}"),
            }
        }
    }
}

/// What an operation costs on Church numerals, as a formula.
#[derive(Clone, Copy)]
struct ChurchFormula {
    /// The operation the formula is for.
    operation: Operation,
    /// The beta-steps of the machine for the operation on `n`, for `n ≥ 2`;
    /// below that the operations take shortcuts.
    beta_steps: fn(u64) -> u64,
    /// Up to which number the formula is compared with measurements before
    /// it is trusted.
    verified_up_to: u64,
}

impl ChurchFormula {
    /// The formulas for the operations whose crossover lies beyond what
    /// Church numerals can be measured at.
    const KNOWN: [Self; 2] = [
        Self {
            operation: Operation::Multiply,
            beta_steps: |number| number + 4,
            verified_up_to: 1024,
        },
        Self {
            operation: Operation::DotProduct,
            beta_steps: |number| 4 * number + 154,
            verified_up_to: 256,
        },
    ];
}

/// How far the dense search goes.
const DENSE_LIMIT: u64 = 16_384;

/// The largest number up to [`DENSE_LIMIT`] at which the operation takes at
/// least as many beta-steps on binary numerals as the formula says it takes
/// on Church numerals.
///
/// The formula is compared with a measurement at every checked number from
/// 2 to `formula.verified_up_to` first.
fn last_church_win(
    library: &mut Library,
    components: &Components,
    formula: ChurchFormula,
) -> Result<u64, CostError> {
    let operation = formula.operation;
    let mut beta_steps = |numerals: Numerals, number: u64| {
        let term = operation.term(numerals, number, library, components);
        measure_with(library.store(), term, CostTable::FUEL, MeasureOptions::MACHINE_ONLY)
            .map(|cost| cost.machine.beta_steps)
    };
    for number in checked_numbers(formula.verified_up_to).into_iter().filter(|&number| number >= 2)
    {
        let measured = beta_steps(Numerals::Church, number)?;
        let predicted = (formula.beta_steps)(number);
        assert_eq!(measured, predicted, "the formula for `{operation}` is wrong at {number}");
    }
    let mut last = 0;
    for number in 2..=DENSE_LIMIT {
        if beta_steps(Numerals::Binary, number)? >= (formula.beta_steps)(number) {
            last = number;
        }
    }
    Ok(last)
}
