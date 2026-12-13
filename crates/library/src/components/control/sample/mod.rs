//! Drawing at random by weights: an index of a list of weights, and a
//! token from a model's integer logits at a temperature.
//!
//! A token is drawn from logits in three steps, each a pass over them:
//!
//! 1. The greatest logit.
//! 2. The weight of every logit: a [`SamplingTable`] looked up at its
//!    distance below the greatest, `round(2^p · e^(−d / (2^f · t)))` for a
//!    temperature `t`, logits with `f` bits after the point and weights of
//!    `p` bits, made once in `f64` and held by the term as a trie with its
//!    length. The temperature is in the table, so a logit within the
//!    table's reach costs a subtraction and a lookup and no product. Past
//!    the reach, about `(p + 1) · ln 2 · t` nats below the greatest, where
//!    most of a large vocabulary is, a weight is zero, and a logit costs a
//!    comparison with the greatest less the table's length and nothing
//!    more.
//! 3. A number below the total of the weights, drawn from the generator
//!    of [`random`](super::random) by rejection: as many bits as the total
//!    has, drawn again until they are below it, which they are at least
//!    one draw in two. The token is the first whose running sum passes the
//!    number.
//!
//! The draw is exact: every token is drawn with the probability its
//! weight gives it, as the generator's bits are uniform. A wider draw
//! reduced modulo the total would take a fixed number of draws but leave a
//! bias, and its reduction is a division of numbers wider than the total,
//! which costs more than the second draw that rejection needs one time in
//! two at worst.
//!
//! [`SamplingTable::draw`] is the native reference, and
//! [`SamplingTable::term`] makes the table a term, counted against a limit
//! on nodes before it is made. [`SamplingTable::cut_below`] drops the
//! weights below a least one, which is the cut by a least probability
//! relative to the likeliest token and makes the term no dearer; a cut to
//! the `k` likeliest tokens or to a share of the probability would need
//! the logits in order, a sort of the whole vocabulary, and is not here.
//!
//! ```
//! use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
//! use lambda_library::cost::DEFAULT_NODE_LIMIT;
//! use lambda_library::reference::Specified;
//! use lambda_library::{Integer, Natural, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let table = SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT)?;
//! let logits: Vec<Integer> = [512, -300, 700, 690].into_iter().map(Integer::from).collect();
//! let state = Natural::from(42_u64);
//! let expected = table.draw(&logits, state.clone());
//! let store = library.store_mut();
//! let term = table.term(store, DEFAULT_NODE_LIMIT)?;
//! let drawn = components.control.sample.logits().apply(&term, store).apply_to(logits, store)
//!     .apply_to(state, store);
//! let (index, after) = library.evaluate(drawn.term(), Fuel::DEFAULT)?;
//! assert_eq!((index, after), (expected.index, expected.state));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What it costs
//!
//! The laws of the group state the cost of a logit past the table's reach,
//! of one within it, and of a weight of zero, each by the number of them.
//! Every logit is compared with the greatest and with the edge of the
//! table, so a logit past the reach costs two comparisons and little more;
//! one within it costs about three times as much, as its weight is looked
//! up, added to the total and passed by the search. A draw costs what the
//! generator's draws of the total's width cost, twice at worst on average,
//! whatever the number of logits. The law of logits past the reach, whose
//! search passes every one, and the law of logits all within it, whose
//! search stops at the first, together bound a draw in the two numbers
//! that decide it: of all the logits, and of those within reach.

mod checks;
mod laws;
mod native;
mod table;
#[cfg(test)]
mod tests;

pub use self::native::{Drawn, draw_weighted};
pub use self::table::{LengthLimit, SamplingTable, TableError, TableOptions, TableTooLarge};
use crate::component_group;
use crate::components::Naming;
use crate::number::{Integer, Natural};
use crate::reference::ReferenceOverflow;
use crate::reference::native::{binary, ternary};

use crate::typed::number::{Binary, Signed};
use crate::typed::{Function2, Function3, List, NativeFunction, Pair, Trie};

/// The meaning of `sample_logits table logits state`, the table its
/// length and its trie: the index drawn from `logits` and the state of the
/// generator after.
///
/// # Errors
///
/// Fails where the trie's meaning does.
pub(crate) fn drawn_by(
    (length, trie): &(Natural, NativeFunction<Binary, Binary>),
    logits: &[Integer],
    state: Natural,
) -> Result<(Natural, Natural), ReferenceOverflow> {
    let weights = native::weights_of(logits, |distance| match distance < *length {
        true => trie(distance),
        false => Ok(Natural::zero()),
    })?;
    let drawn = draw_weighted(&weights, state);
    Ok((drawn.index, drawn.state))
}

component_group! {
    /// Drawing an index by weights, and a token from logits by a table of
    /// weights.
    pub struct Samples {
        family: "control",
        group: "sample",
        names: Naming::Prefixed(&["sample"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// An index drawn from a list of weights with probability proportional
    /// to its weight, and the state of the generator after, both
    /// evaluated: the index 0 and the state as it was if every weight is
    /// zero.
    weighted = "sample_weighted": Function2<List<Binary>, Binary, Pair<Binary, Binary>>
        => binary(|weights: Vec<Natural>, state: Natural| {
            let drawn = draw_weighted(&weights, state);
            (drawn.index, drawn.state)
        }),
        checked with checks::weights;

    /// A token drawn from integer logits by a table of weights, a pair of
    /// its length and a trie from a distance below the greatest logit to a
    /// weight, and the state of the generator after, as `sample_weighted`
    /// draws them. A logit at the length below the greatest, or farther,
    /// has no weight.
    logits = "sample_logits": Function3<Pair<Binary, Trie<Binary>>, List<Signed>, Binary, Pair<Binary, Binary>>
        => ternary(|table: (Natural, NativeFunction<Binary, Binary>), logits: Vec<Integer>, state: Natural| {
            drawn_by(&table, &logits, state)
        }),
        checked with checks::logits;
}
