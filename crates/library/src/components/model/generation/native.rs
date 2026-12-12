//! The native counterparts of the generation group's components.

use crate::components::model::attention::native::Mask;
use crate::components::model::transformer::SelectionRule;
use crate::components::model::transformer::Weights;
use crate::components::model::transformer::native::{forward, rule};
use crate::number::Natural;
use crate::reference::ReferenceOverflow;

/// The last `count` entries of `entries`, or all of them if there are
/// fewer.
pub(crate) fn last<E>(count: usize, entries: &[E]) -> &[E] {
    &entries[entries.len().saturating_sub(count)..]
}

/// One step with the forward pass of a model of `T` positions: the window
/// cut to its last `T` tokens and padded with `pad` to `T`, the token
/// chosen at the last of them appended, and the last `T` kept. An empty
/// window stays empty.
///
/// # Errors
///
/// Fails where the forward pass does.
pub(crate) fn step<const T: usize>(
    forward: &impl Fn([Natural; T]) -> Result<[Natural; T], ReferenceOverflow>,
    pad: &Natural,
    window: &[Natural],
) -> Result<Vec<Natural>, ReferenceOverflow> {
    let window = last(T, window);
    let Some(position) = window.len().checked_sub(1) else {
        return Ok(Vec::new());
    };
    let padded = std::array::from_fn(|position| window.get(position).unwrap_or(pad).clone());
    let chosen = forward(padded)?[position].clone();
    let mut next = window.to_vec();
    next.push(chosen);
    Ok(last(T, &next).to_vec())
}

/// `steps` steps from the last `T` tokens of the prompt.
///
/// # Errors
///
/// Fails where the forward pass does.
pub(crate) fn generate<const T: usize>(
    forward: &impl Fn([Natural; T]) -> Result<[Natural; T], ReferenceOverflow>,
    pad: &Natural,
    steps: u64,
    prompt: &[Natural],
) -> Result<Vec<Natural>, ReferenceOverflow> {
    let mut window = last(T, prompt).to_vec();
    for _ in 0..steps {
        window = step(forward, pad, &window)?;
    }
    Ok(window)
}

/// The model with the causal mask at the scale `scale`, the heads
/// selecting by `rule`, as a native forward pass.
pub(crate) fn causal<
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
>(
    rule: SelectionRule,
    scale: u64,
    weights: &Weights<V, T, D, K, H>,
) -> impl Fn([Natural; T]) -> Result<[Natural; T], ReferenceOverflow> + '_ {
    move |tokens| forward(&self::rule(rule, scale), Mask::Causal, scale, weights, &tokens)
}

impl<const V: usize, const T: usize, const D: usize, const K: usize, const H: usize>
    Weights<V, T, D, K, H>
{
    /// The window after `steps` steps of generation from `prompt` at the
    /// scale `S`, with the heads selecting by `rule` under the causal mask
    /// and the window padded with `pad`: exactly what
    /// [`generate_hard`](crate::Generation::generate_hard) or
    /// [`generate_normalised`](crate::Generation::generate_normalised)
    /// gives. It is the last `T` tokens of the prompt followed by the
    /// tokens generated.
    ///
    /// # Panics
    ///
    /// As [`forward`](Self::forward).
    #[must_use]
    pub fn generate<const S: usize>(
        &self,
        rule: SelectionRule,
        pad: &Natural,
        steps: u64,
        prompt: &[Natural],
    ) -> Vec<Natural> {
        generate(&causal(rule, S as u64, self), pad, steps, prompt)
            .unwrap_or_else(|_| unreachable!("the native rules do not overflow"))
    }
}
