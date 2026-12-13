//! The rotary turn of a vector whose heads pair their halves.

use crate::components::float::components::Turn;
use crate::evaluation::{Component, Constant, Evaluator, Passed, SharedValue, TermCell};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List, Pair};

/// `model_bitnet_rotate_halves format turns x`: every head of `x`, as wide as
/// twice the table, turned by halves: entry `i` of a head with entry
/// `i + h/2`, by turn `i` of the table, a [`Turn`] each pair, as the
/// checkpoints of Hugging Face store the heads of their queries and keys.
/// A last part shorter than a head, and a vector turned by an empty
/// table, stay. Of the first half of each head's turned pairs, then the
/// second.
pub struct RotateHalves<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for RotateHalves<P, W> {
    const NAME: &'static str = "model_bitnet_rotate_halves";
    type Arguments =
        (FloatFormat<P, W>, Constant<List<Pair<Float<P, W>, Float<P, W>>>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), turns, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let turns = turns.value();
        let half = turns.len();
        if half == 0 {
            return Ok(x.clone());
        }
        let cells: Vec<TermCell> = turns.iter().map(|_| TermCell::new()).collect();
        let shared: Vec<SharedValue<'_, _>> =
            turns.iter().zip(&cells).map(|(turn, cell)| SharedValue::new(turn, cell)).collect();
        let mut turned = Vec::with_capacity(x.len());
        let mut heads = x.chunks_exact(2 * half);
        let mut second = Vec::with_capacity(half);
        for head in heads.by_ref() {
            let (firsts, seconds) = head.split_at(half);
            second.clear();
            for ((&turn, a), b) in shared.iter().zip(firsts).zip(seconds) {
                let (c, d) = evaluator.apply::<Turn<P, W>>((&(), turn, a, b))?;
                turned.push(c);
                second.push(d);
            }
            turned.extend_from_slice(&second);
        }
        turned.extend_from_slice(heads.remainder());
        Ok(turned)
    }
}
