//! The weights of a Llama-style model in `f32`, as a checkpoint holds them.

use std::fmt;

use super::matrix::FloatMatrix;
use super::shape::Shape;

/// The weights of one block.
///
/// Every matrix has a row an output and a column an input. The names are
/// those of what the matrices do; Llama's names are in brackets.
#[derive(Clone, PartialEq, Debug)]
pub struct LayerWeights {
    /// The gains of the normalisation before attention (`attention_norm`),
    /// one an entry of the width.
    pub attention_norm: Vec<f32>,
    /// Width × width: every head's query, head after head (`wq`).
    pub query: FloatMatrix,
    /// Key-value width × width: every key-value head's key (`wk`).
    pub key: FloatMatrix,
    /// Key-value width × width: every key-value head's value (`wv`).
    pub value: FloatMatrix,
    /// Width × width: what the heads give back to the stream (`wo`).
    pub output: FloatMatrix,
    /// The gains of the normalisation before the feed-forward layer
    /// (`ffn_norm`).
    pub feed_forward_norm: Vec<f32>,
    /// Hidden × width: the gate, which goes through the gate function
    /// (`w1`).
    pub gate: FloatMatrix,
    /// Hidden × width: multiplied entry by entry with the gate's output
    /// (`w3`).
    pub up: FloatMatrix,
    /// Width × hidden: from the hidden layer back to the stream (`w2`).
    pub down: FloatMatrix,
}

/// The matrix that scores every token at the end.
#[derive(Clone, PartialEq, Debug)]
pub enum Classifier {
    /// The embedding's rows score the tokens too.
    Tied,
    /// A matrix of its own, vocabulary × width.
    Separate(FloatMatrix),
}

/// The weights of a whole model.
#[derive(Clone, PartialEq, Debug)]
pub struct FloatWeights {
    /// Vocabulary × width: what every token starts as.
    pub embedding: FloatMatrix,
    /// The blocks, the first applied first.
    pub layers: Vec<LayerWeights>,
    /// The gains of the normalisation before the classifier.
    pub final_norm: Vec<f32>,
    /// What scores the tokens.
    pub classifier: Classifier,
}

/// The constants of the architecture that a checkpoint does not hold.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Constants {
    /// Added to the mean square before its root is taken.
    pub norm_epsilon: f32,
    /// The base of the rotary positions' frequencies, θ: the pair `i` of a
    /// head of width `d` turns by `θ^(−2i/d)` radians a position.
    pub rotary_base: f32,
}

impl Constants {
    /// Llama's and llama2.c's: ε = 10⁻⁵ and θ = 10,000.
    pub const LLAMA: Self = Self { norm_epsilon: 1e-5, rotary_base: 10_000.0 };
}

/// A tensor of the weights, for errors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Tensor {
    /// [`FloatWeights::embedding`].
    Embedding,
    /// [`LayerWeights::attention_norm`].
    AttentionNorm,
    /// [`LayerWeights::query`].
    Query,
    /// [`LayerWeights::key`].
    Key,
    /// [`LayerWeights::value`].
    Value,
    /// [`LayerWeights::output`].
    Output,
    /// [`LayerWeights::feed_forward_norm`].
    FeedForwardNorm,
    /// [`LayerWeights::gate`].
    Gate,
    /// [`LayerWeights::down`].
    Down,
    /// [`LayerWeights::up`].
    Up,
    /// [`FloatWeights::final_norm`].
    FinalNorm,
    /// The cosines of a stored table of rotary positions.
    RotaryCosines,
    /// The sines of a stored table of rotary positions.
    RotarySines,
    /// [`Classifier::Separate`].
    Classifier,
}

lambda_term::option::named_option! {
    Tensor: "tensor" {
        Embedding => "embedding",
        AttentionNorm => "attention-norm",
        Query => "query",
        Key => "key",
        Value => "value",
        Output => "output",
        FeedForwardNorm => "feed-forward-norm",
        Gate => "gate",
        Down => "down",
        Up => "up",
        FinalNorm => "final-norm",
        RotaryCosines => "rotary-cosines",
        RotarySines => "rotary-sines",
        Classifier => "classifier",
    }
}

/// Weights whose sizes are not those of the shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WeightsDoNotFit {
    /// The tensor that does not fit.
    pub tensor: Tensor,
    /// Its layer, if it belongs to one.
    pub layer: Option<usize>,
    /// The rows and columns the shape asks for (a vector has one row).
    pub expected: (usize, usize),
    /// The rows and columns it has.
    pub found: (usize, usize),
}

impl fmt::Display for WeightsDoNotFit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "the {}", self.tensor)?;
        if let Some(layer) = self.layer {
            write!(formatter, " of layer {layer}")?;
        }
        write!(
            formatter,
            " is {} × {}, where the shape asks for {} × {}",
            self.found.0, self.found.1, self.expected.0, self.expected.1
        )
    }
}

impl std::error::Error for WeightsDoNotFit {}

/// A model: its shape, its constants and its weights, which fit the shape.
#[derive(Clone, PartialEq, Debug)]
pub struct FloatModel {
    shape: Shape,
    constants: Constants,
    weights: FloatWeights,
}

impl FloatModel {
    /// The model of `shape` with `weights`.
    ///
    /// # Errors
    ///
    /// Fails if a tensor's sizes are not those the shape asks for, or the
    /// number of layers is not.
    pub fn new(
        shape: Shape,
        constants: Constants,
        weights: FloatWeights,
    ) -> Result<Self, WeightsDoNotFit> {
        check(&shape, &weights)?;
        Ok(Self { shape, constants, weights })
    }

    /// The shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The constants.
    #[must_use]
    pub const fn constants(&self) -> Constants {
        self.constants
    }

    /// The weights.
    #[must_use]
    pub const fn weights(&self) -> &FloatWeights {
        &self.weights
    }

    /// The matrix that scores the tokens: the embedding if it is tied.
    #[must_use]
    pub fn classifier(&self) -> &FloatMatrix {
        match &self.weights.classifier {
            Classifier::Tied => &self.weights.embedding,
            Classifier::Separate(matrix) => matrix,
        }
    }
}

/// Whether every tensor of `weights` has the sizes `shape` asks for.
fn check(shape: &Shape, weights: &FloatWeights) -> Result<(), WeightsDoNotFit> {
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let matrix = |tensor, layer, matrix: &FloatMatrix, rows, columns| {
        let found = (matrix.rows(), matrix.columns());
        if found == (rows, columns) {
            Ok(())
        } else {
            Err(WeightsDoNotFit { tensor, layer, expected: (rows, columns), found })
        }
    };
    let vector = |tensor, layer, vector: &[f32], length| {
        if vector.len() == length {
            Ok(())
        } else {
            Err(WeightsDoNotFit { tensor, layer, expected: (1, length), found: (1, vector.len()) })
        }
    };
    matrix(Tensor::Embedding, None, &weights.embedding, shape.vocabulary(), width)?;
    if weights.layers.len() != shape.layers() {
        return Err(WeightsDoNotFit {
            tensor: Tensor::AttentionNorm,
            layer: None,
            expected: (shape.layers(), width),
            found: (weights.layers.len(), width),
        });
    }
    for (index, layer) in weights.layers.iter().enumerate() {
        let at = Some(index);
        vector(Tensor::AttentionNorm, at, &layer.attention_norm, width)?;
        matrix(Tensor::Query, at, &layer.query, width, width)?;
        matrix(Tensor::Key, at, &layer.key, key_value, width)?;
        matrix(Tensor::Value, at, &layer.value, key_value, width)?;
        matrix(Tensor::Output, at, &layer.output, width, width)?;
        vector(Tensor::FeedForwardNorm, at, &layer.feed_forward_norm, width)?;
        matrix(Tensor::Gate, at, &layer.gate, hidden, width)?;
        matrix(Tensor::Up, at, &layer.up, hidden, width)?;
        matrix(Tensor::Down, at, &layer.down, width, hidden)?;
    }
    vector(Tensor::FinalNorm, None, &weights.final_norm, width)?;
    if let Classifier::Separate(classifier) = &weights.classifier {
        matrix(Tensor::Classifier, None, classifier, shape.vocabulary(), width)?;
    }
    Ok(())
}
