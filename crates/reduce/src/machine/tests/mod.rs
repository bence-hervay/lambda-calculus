//! Tests of the machine as a whole, one file for each thing asked of it.
//!
//! | module             | what it checks                                          |
//! |--------------------|---------------------------------------------------------|
//! | [`results`]        | normal forms, under every setting                       |
//! | [`cost`]           | what sharing saves, in beta-steps                       |
//! | [`limits`]         | fuel, and the capacity a term can exceed                |
//! | [`free_variables`] | variables bound outside the term                        |
//! | [`pauses`]         | that pausing changes nothing that is counted            |
//! | [`memory`]         | collection, and what the peak figures mean              |
//! | [`snapshots`]      | the term a paused machine stands for, and its cost      |

mod cost;
mod free_variables;
mod limits;
mod memory;
mod pauses;
mod results;
mod snapshots;

use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

use super::snapshot::Snapshot;
use super::{CollectionPolicy, Machine, MachineConfig, Normalizer, normalize};
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reducer};

const IDENTITY: &str = "(λx. x)";
const OMEGA: &str = "((λx. x x) (λx. x x))";

/// Every combination of settings; results must never depend on them.
fn configurations() -> [MachineConfig; 4] {
    let relaxed = CollectionPolicy::DEFAULT;
    let stress = CollectionPolicy::STRESS;
    [
        MachineConfig { share_closed_subterms: true, collection: relaxed },
        MachineConfig { share_closed_subterms: false, collection: relaxed },
        MachineConfig { share_closed_subterms: true, collection: stress },
        MachineConfig { share_closed_subterms: false, collection: stress },
    ]
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    let options = named::ParseOptions { free_variables: &["p", "q"], ..Default::default() };
    named::parse_with(source, store, &options).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}

/// Normalises `source` under every configuration and checks the result.
#[track_caller]
fn assert_normalizes(source: &str, expected: &str) {
    for config in configurations() {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        let expected_term = parse(&mut store, expected);
        let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::steps(1_000_000));
        assert_eq!(reduction.outcome, Outcome::Finished, "{source} under {config:?}");
        assert_eq!(
            named::print(&store, reduction.term),
            named::print(&store, expected_term),
            "{source} under {config:?}"
        );
        assert!(store.is_normal(reduction.term));
    }
}

fn church(number: u32) -> String {
    format!("(λf x. {}x{})", "f (".repeat(number as usize), ")".repeat(number as usize))
}
