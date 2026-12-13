//! The integer model as the library's Llama: the same integers as the
//! weights of [`llama`](lambda_library::components::model::llama), whose
//! components compute each step as a term, and whose
//! [`ModelForward`](llama::ModelForward) composes them.

use std::fmt;

use lambda_library::Natural;
use lambda_library::components::model::llama::{
    self, LayerWeights, ModelWeights, ShapeError, WeightMatrix, WeightsError, Widths,
};

use super::matrix::{IntegerMatrix, MatrixWeights};
use super::model::{Embedding, IntegerModel};

/// Why an integer model is not a model of the library's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LibraryError {
    /// The library does not take the model's shape.
    Shape(ShapeError),
    /// The library does not take its weights.
    Weights(WeightsError),
}

impl fmt::Display for LibraryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(error) => write!(formatter, "the library's shape: {error}"),
            Self::Weights(error) => write!(formatter, "the library's weights: {error}"),
        }
    }
}

impl std::error::Error for LibraryError {}

/// `matrix` as the library's: its rows of integers, each rescaled by its
/// multiplier, read from the weights as they are, with no integer made a
/// weight on the way.
fn weight_matrix(matrix: &IntegerMatrix) -> WeightMatrix {
    let multipliers = (0..matrix.rows())
        .map(|row| {
            let multiplier = matrix.multiplier(row);
            llama::Multiplier {
                multiplier: Natural::from(multiplier.multiplier),
                shift: u64::from(multiplier.shift),
            }
        })
        .collect();
    let columns = matrix.columns();
    match matrix.weights() {
        MatrixWeights::Narrow(weights) => WeightMatrix::from_small(columns, weights, multipliers),
        MatrixWeights::Wide(weights) => WeightMatrix::from_small(columns, weights, multipliers),
    }
    .unwrap_or_else(|_| unreachable!("a matrix has rows of one length and a multiplier each"))
}

impl IntegerModel {
    /// The fractions of the library's model: the model's own, but for the
    /// residual's and the logits', which are folded into the embedding,
    /// the constant of the normalisation and the multipliers.
    #[must_use]
    pub const fn widths(&self) -> Widths {
        let options = self.options();
        let fraction = llama::Fraction;
        Widths {
            normalised: fraction(options.normalised.0),
            norm_reciprocal: fraction(options.norm_reciprocal_bits),
            query: fraction(options.query.0),
            key: fraction(options.key.0),
            value: fraction(options.value.0),
            rotary: fraction(options.rotary.0),
            exponent: fraction(options.exponent.0),
            power: fraction(options.power.0),
            attention_reciprocal: fraction(options.attention_reciprocal_bits),
            attended: fraction(options.attended.0),
            gate: fraction(options.gate.0),
            up: fraction(options.up.0),
            hidden: fraction(options.hidden.0),
        }
    }

    /// The model as the library's weights: what
    /// [`ModelForward`](llama::ModelForward) runs, natively or as terms,
    /// and computes exactly what [`IntegerForward`](super::IntegerForward)
    /// computes. Every weight and entry of the embedding is kept at the
    /// width it fits, two bytes where it fits sixteen bits, and read so
    /// without an [`Integer`](lambda_library::Integer) made for it.
    ///
    /// # Errors
    ///
    /// Fails if the library does not take the model's shape or weights.
    pub fn model_weights(&self) -> Result<ModelWeights, LibraryError> {
        let sizes = self.shape().sizes();
        let shape = llama::Shape::new(llama::Sizes {
            width: sizes.width,
            hidden: sizes.hidden,
            layers: sizes.layers,
            heads: sizes.heads,
            key_value_heads: sizes.key_value_heads,
            vocabulary: sizes.vocabulary,
            context: sizes.context,
        })
        .map_err(LibraryError::Shape)?;
        let embedding = match &self.embedding {
            Embedding::Narrow(entries) => llama::EmbeddingTable::from_small(sizes.width, entries),
            Embedding::Wide(entries) => llama::EmbeddingTable::from_small(sizes.width, entries),
            Embedding::Full(entries) => llama::EmbeddingTable::from_small(sizes.width, entries),
        };
        let layers = self
            .layers()
            .iter()
            .map(|layer| LayerWeights {
                query: weight_matrix(&layer.query),
                key: weight_matrix(&layer.key),
                value: weight_matrix(&layer.value),
                output: weight_matrix(&layer.output),
                gate: weight_matrix(&layer.gate),
                up: weight_matrix(&layer.up),
                down: weight_matrix(&layer.down),
            })
            .collect();
        let epsilon = Natural::from(u64::try_from(self.epsilon).unwrap_or(0));
        ModelWeights::new(
            shape,
            self.widths(),
            embedding,
            layers,
            weight_matrix(self.classifier()),
            epsilon,
            self.rotary_base,
        )
        .map_err(LibraryError::Weights)
    }
}
