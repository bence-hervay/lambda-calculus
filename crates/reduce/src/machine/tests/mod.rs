//! Tests of the machine as a whole, one file for each thing asked of it.
//!
//! | module             | what it checks                                          |
//! |--------------------|---------------------------------------------------------|
//! | [`results`]        | normal forms, under every setting                       |
//! | [`cost`]           | what sharing saves, in beta-steps                       |
//! | [`limits`]         | fuel, and the capacity a term can exceed                |
//! | [`free_variables`] | variables bound outside the term                        |
//! | [`pauses`]         | that pausing changes nothing that is counted            |
//! | [`read_back`]      | the steps of reading back, and their limit              |
//! | [`memory`]         | collection, and what the peak figures mean              |
//! | [`reach`]          | which shared computations a collection keeps, and cost  |
//! | [`reducts`]        | the term a paused machine stands for, and its cost      |
//! | [`shared_forms`]   | the same term with the machine's sharing kept           |
//! | [`session`]        | a session's roots, its pauses, releases and compactions |
//! | [`session_forms`]  | a session's state as one term, the chain of its roots   |
//! | [`worker`]         | that a normalizer's runs do not depend on those before  |

mod cost;
mod free_variables;
mod limits;
mod memory;
mod pauses;
mod reach;
mod read_back;
mod reducts;
mod results;
mod session;
mod session_forms;
mod shared_forms;
mod worker;

use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

use super::{
    CollectionPolicy, Machine, MachineMetrics, MachineOptions, Normalizer, ReadBackLimit, Reduct,
    normalize,
};
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reducer, Reduction};

const IDENTITY: &str = "(λx. x)";
const OMEGA: &str = "((λx. x x) (λx. x x))";

/// Every combination of settings; results must never depend on them.
fn machine_options() -> [MachineOptions; 6] {
    let relaxed = CollectionPolicy::DEFAULT;
    let stress = CollectionPolicy::STRESS;
    let young = CollectionPolicy::STRESS_YOUNG;
    [
        MachineOptions { share_closed_subterms: true, collection: relaxed },
        MachineOptions { share_closed_subterms: false, collection: relaxed },
        MachineOptions { share_closed_subterms: true, collection: stress },
        MachineOptions { share_closed_subterms: false, collection: stress },
        MachineOptions { share_closed_subterms: true, collection: young },
        MachineOptions { share_closed_subterms: false, collection: young },
    ]
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    let options = named::ParseOptions { free_variables: &["p", "q"], ..Default::default() };
    named::parse_with(source, store, options).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}

/// Normalises `source` under every configuration and checks the result.
#[track_caller]
fn assert_normalizes(source: &str, expected: &str) {
    for options in machine_options() {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let expected_term = parse(&mut store, expected);
        let reduction = reduced(options, &mut store, term, Fuel::steps(1_000_000));
        assert!(reduction.is_finished(), "{source} under {options:?}");
        assert_eq!(
            named::print(&store, reduction.term()),
            named::print(&store, expected_term),
            "{source} under {options:?}"
        );
        assert!(store.is_normal(reduction.term()));
    }
}

/// A run of a fresh machine with `options` that ends at the term it
/// reached: the normal form, or the reduct where the fuel ran out.
#[track_caller]
fn reduced(
    options: MachineOptions,
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
) -> Reduction<MachineMetrics, TermId> {
    let reduction = Normalizer::new(options).reduce(store, term, fuel).unwrap();
    let outcome = match reduction.outcome {
        Outcome::Finished(term) => Outcome::Finished(term),
        Outcome::OutOfFuel(mut machine) => Outcome::OutOfFuel(machine.reduct(store).unwrap().term),
        Outcome::OutOfReadBack(mut machine) => {
            Outcome::OutOfReadBack(machine.reduct(store).unwrap().term)
        }
    };
    Reduction { outcome, metrics: reduction.metrics }
}

/// [`reduced`] with the default options, through [`normalize`].
#[track_caller]
fn normalized(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
) -> Reduction<MachineMetrics, TermId> {
    let reduction = normalize(store, term, fuel, ReadBackLimit::DEFAULT).unwrap();
    let outcome = match reduction.outcome {
        Outcome::Finished(term) => Outcome::Finished(term),
        Outcome::OutOfFuel(mut machine) => Outcome::OutOfFuel(machine.reduct(store).unwrap().term),
        Outcome::OutOfReadBack(mut machine) => {
            Outcome::OutOfReadBack(machine.reduct(store).unwrap().term)
        }
    };
    Reduction { outcome, metrics: reduction.metrics }
}

fn church(number: u32) -> String {
    format!("(λf x. {}x{})", "f (".repeat(number as usize), ")".repeat(number as usize))
}
