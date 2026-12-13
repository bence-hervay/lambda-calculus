//! What the components are checked on: weights that are all zero, some
//! zero, and wide; logits past a table's reach, within it, at its edge and
//! equal; and states one of which draws into the generator's top run.

use super::table::{LengthLimit, SamplingTable, TableOptions};
use crate::components::control::random::{MinimalStandard, redrawn};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::{Specified, Supply};
use crate::typed::number::{Binary, Signed};
use crate::typed::{List, Pair, Trie};

/// The states the draws start in: the first, the last, the 10 000th from
/// the seed 1, and the first whose next draw of 24 bits is drawn again.
fn states() -> [u64; 4] {
    [1, MinimalStandard::MODULUS - 1, 399_268_537, redrawn()]
}

/// The arguments of `sample_weighted`.
type Weighted = (Specified<List<Binary>>, Specified<Binary>);

/// The arguments of `sample_logits`.
type Logits = (Specified<Pair<Binary, Trie<Binary>>>, Specified<List<Signed>>, Specified<Binary>);

/// Lists of weights, each with every state.
pub(super) fn weights(library: &mut Library) -> Supply<Weighted> {
    let lists: [&[u64]; 9] = [
        &[],
        &[0, 0, 0],
        &[5],
        &[1, 2, 3],
        &[0, 7, 0, 1],
        &[3, 0, 0, 0, 9],
        &[255, 1],
        &[1 << 30, 1 << 30, 1],
        &[1; 24],
    ];
    let store = library.store_mut();
    let mut supply = Vec::new();
    for list in lists {
        let weights: Vec<Natural> = list.iter().copied().map(Natural::from).collect();
        for state in states() {
            supply.push((
                Specified::value(weights.clone(), store),
                Specified::value(Natural::from(state), store),
            ));
        }
    }
    Ok(supply)
}

/// The tables the logits are drawn by: one of a few entries, one at a
/// temperature below one, and one whose weight at the distance 0 is zero,
/// so that a single logit has no weight at all.
fn tables() -> Vec<SamplingTable> {
    let options = |temperature, logits, power| TableOptions { temperature, logits, power };
    let made =
        |options| SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a short table");
    vec![made(options(1.0, 2, 4)), made(options(0.5, 3, 6)), SamplingTable::new(vec![0, 3, 1])]
}

/// Every table with lists of logits, each with two states.
pub(super) fn logits(library: &mut Library) -> Supply<Logits> {
    let lists: [&[i64]; 8] = [
        &[],
        &[0],
        &[-5],
        &[3, -2, 7, 7],
        &[-5, -100, 40, 39, 38],
        &[0, 0, 0, 0, 0, 0],
        &[1000, -1000, 999, 998],
        &[-3, 12, -3, 11, 10, 9],
    ];
    let store = library.store_mut();
    let mut supply = Vec::new();
    for table in tables() {
        let term = table.term(store, DEFAULT_NODE_LIMIT).expect("a short table");
        // Logits at the edge of the table's reach: one within it, one at the
        // length below the greatest, and one past it.
        let length = table.entries().len() as i64;
        let edge = [7, 7 - (length - 1), 7 - length, 7 - (length + 1)];
        for list in lists.into_iter().chain([&edge[..]]) {
            let logits: Vec<Integer> = list.iter().copied().map(Integer::from).collect();
            for state in [states()[0], states()[3]] {
                supply.push((
                    term.clone(),
                    Specified::value(logits.clone(), store),
                    Specified::value(Natural::from(state), store),
                ));
            }
        }
    }
    Ok(supply)
}
