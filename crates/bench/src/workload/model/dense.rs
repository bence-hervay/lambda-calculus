//! A model of one block in which every shape is the width, with dense
//! random weights.
//!
//! As many tokens as positions, and the positions, the keys and the hidden
//! layer all as wide: every matrix of the model is square. Unlike those of
//! the demonstrations, the weights are almost never zero, so every product
//! of the pass is computed, and a pass costs about the cube of the width in
//! products of two numbers.

use lambda_library::components::model::transformer::{BlockWeights, FeedForwardWeights, Weights};
use lambda_library::cost::law::{Pattern, Seed};
use lambda_library::{HeadWeights, Integer, Natural, StandardLibrary};

use super::{problem, spelled};
use crate::workload::{Engine, Family, Problem, Size, Workload, WorkloadError};

/// The binary digits of a weight after the point, which is the scale of
/// the model: every weight lies strictly between −1 and 1.
pub const SCALE: usize = 4;

/// The narrowest model.
pub const MINIMUM_WIDTH: Size = Size::new(1);

/// The widest model. Every width is a type of its own, compiled into the
/// harness.
pub const MAXIMUM_WIDTH: Size = Size::new(12);

/// Where the weights are drawn from.
const SEED: Seed = Seed(1);

/// Weights drawn one after the other: a sign and then [`SCALE`] binary
/// digits each, the most significant first, from a random pattern.
struct Draws {
    bits: std::vec::IntoIter<bool>,
}

impl Draws {
    /// Enough bits for `weights` weights.
    fn new(weights: usize) -> Self {
        let size = u64::try_from(weights * (SCALE + 1)).expect("a few thousand bits");
        // A pattern's top bit is always a one: it is left out.
        let mut bits = Pattern::Random(SEED).bits(size + 1);
        bits.pop();
        Self { bits: bits.into_iter() }
    }

    fn bit(&mut self) -> bool {
        self.bits.next().expect("as many weights are drawn as were asked for")
    }

    fn weight(&mut self) -> Integer {
        let negative = self.bit();
        let magnitude =
            (0..SCALE).fold(0_i64, |magnitude, _| 2 * magnitude + i64::from(self.bit()));
        Integer::from(if negative { -magnitude } else { magnitude })
    }

    fn vector<const N: usize>(&mut self) -> [Integer; N] {
        std::array::from_fn(|_| self.weight())
    }

    fn matrix<const M: usize, const N: usize>(&mut self) -> [[Integer; N]; M] {
        std::array::from_fn(|_| self.vector())
    }
}

/// The weights of the model of width `N`: eight square matrices and two
/// biases, in the order the model lists them.
fn weights<const N: usize>() -> Weights<N, N, N, N, N> {
    let mut draws = Draws::new(8 * N * N + 2 * N);
    let embedding = draws.matrix();
    let positions = draws.matrix();
    let attention =
        HeadWeights { query: draws.matrix(), key: draws.matrix(), value: draws.matrix() };
    let (hidden, hidden_bias) = (draws.matrix(), draws.vector());
    let (output, output_bias) = (draws.matrix(), draws.vector());
    let feed_forward = FeedForwardWeights { hidden, hidden_bias, output, output_bias };
    Weights {
        embedding,
        positions,
        blocks: vec![BlockWeights { attention, feed_forward }],
        unembedding: draws.matrix(),
    }
}

/// A forward pass of the model of width `N` on the tokens 0 to `N − 1`,
/// with the hard rule.
fn pass<const N: usize>() -> Problem {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tokens: [Natural; N] = std::array::from_fn(|token| Natural::from(token as u64));
    let store = library.store_mut();
    let pass = components
        .model
        .transformer
        .forward_hard::<SCALE, N, N, N, N, N>()
        .apply_to(SCALE as u64, store)
        .apply_to(weights::<N>(), store)
        .apply_to(tokens.clone(), store);
    let name = format!("a pass of the dense model of width {N} on {}", spelled(&tokens));
    let reference = pass.reference().map(<[Natural; N]>::as_slice);
    problem(name, library.store(), pass.term().term(), reference)
}

/// A forward pass of the dense model whose width is `size`.
///
/// # Errors
///
/// Fails if `size` is below [`MINIMUM_WIDTH`] or past [`MAXIMUM_WIDTH`].
///
/// # Panics
///
/// Panics where [`StandardLibrary::new`] does: if a definition file built
/// into the library is broken.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let problem = match size.get() {
        0 => return Err(WorkloadError::SizeTooSmall { size, minimum: MINIMUM_WIDTH }),
        1 => pass::<1>(),
        2 => pass::<2>(),
        3 => pass::<3>(),
        4 => pass::<4>(),
        5 => pass::<5>(),
        6 => pass::<6>(),
        7 => pass::<7>(),
        8 => pass::<8>(),
        9 => pass::<9>(),
        10 => pass::<10>(),
        11 => pass::<11>(),
        12 => pass::<12>(),
        _ => return Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_WIDTH }),
    };
    Ok(vec![problem])
}

/// The pass on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "model/dense".to_owned(),
        family: Family::Model,
        engine: Engine::Machine,
        summary: format!(
            "a forward pass of a model of width n with random weights of {SCALE} bits \
             and a sign, every matrix n × n"
        ),
        size_unit: "the width",
        size: Size::new(10),
        quick_size: Size::new(2),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_are_dense_and_below_one() {
        let weights = weights::<8>();
        let block = &weights.blocks[0];
        let all: Vec<&Integer> = [&weights.embedding, &weights.positions, &weights.unembedding]
            .into_iter()
            .chain([&block.attention.query, &block.attention.key, &block.attention.value])
            .chain([&block.feed_forward.hidden, &block.feed_forward.output])
            .flatten()
            .flatten()
            .chain(&block.feed_forward.hidden_bias)
            .chain(&block.feed_forward.output_bias)
            .collect();
        assert_eq!(all.len(), 8 * 64 + 2 * 8);
        let one = Integer::from(1_i64 << SCALE);
        assert!(all.iter().all(|&weight| *weight < one && -weight.clone() < one));
        let zeros = all.iter().filter(|&&weight| *weight == Integer::zero()).count();
        assert!(zeros < all.len() / 8, "{zeros} zeros among {} weights", all.len());
        let negative = all.iter().filter(|&&weight| *weight < Integer::zero()).count();
        assert!((all.len() / 3..all.len() * 2 / 3).contains(&negative), "{negative} negative");
    }

    #[test]
    fn a_width_outside_the_types_is_refused() {
        let size = Size::new(0);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooSmall { size, minimum: MINIMUM_WIDTH }
        );
        let size = Size::new(MAXIMUM_WIDTH.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_WIDTH }
        );
        assert!(problems(MINIMUM_WIDTH).is_ok());
    }
}
