//! The native reference: an index drawn by weights, and a token drawn
//! from logits by a table of weights, with the generator of
//! [`random`](super::super::random).

use super::super::random::MinimalStandard;
use crate::number::{Integer, Natural};

/// What a draw gives: the index drawn and the state the generator is left
/// in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Drawn {
    /// The index, counted from zero.
    pub index: Natural,
    /// The state after the draw.
    pub state: Natural,
}

/// An index drawn from `weights` with probability proportional to its
/// weight, from the generator in `state`: as many bits as the total of the
/// weights has, drawn again until they are below the total, and the first
/// index whose running sum passes them. If every weight is zero nothing is
/// drawn: the index 0, and the state as it was.
#[must_use]
pub fn draw_weighted(weights: &[Natural], state: Natural) -> Drawn {
    let total: Natural = weights.iter().sum();
    if total.is_zero() {
        return Drawn { index: Natural::zero(), state };
    }
    let width = total.bit_length();
    let mut generator = MinimalStandard { state };
    let mut below = loop {
        let drawn = generator.bits(width);
        if drawn < total {
            break drawn;
        }
    };
    let mut index = Natural::zero();
    for weight in weights {
        if below < *weight {
            break;
        }
        below = below.checked_subtract(weight).unwrap_or_else(|| unreachable!("not below"));
        index = index.successor();
    }
    Drawn { index, state: generator.state }
}

/// The weights of `logits`: `weight` of each one's distance below the
/// greatest.
///
/// # Errors
///
/// Fails if `weight` does.
pub(super) fn weights_of<E>(
    logits: &[Integer],
    weight: impl Fn(Natural) -> Result<Natural, E>,
) -> Result<Vec<Natural>, E> {
    let Some(greatest) = logits.iter().max() else { return Ok(Vec::new()) };
    logits
        .iter()
        .map(|logit| {
            let distance = Natural::try_from(&(greatest - logit))
                .unwrap_or_else(|_| unreachable!("no logit is above the greatest"));
            weight(distance)
        })
        .collect()
}
