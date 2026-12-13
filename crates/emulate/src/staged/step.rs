//! The kinds of step a forward pass is staged into.

use lambda_term::option::named_option;

/// A kind of step: a component applied to the values of the step before,
/// reduced to its normal form before the next begins, or computed
/// natively where the component has no term yet.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Step {
    /// A text to its tokens, by the library's tokenizer.
    TokenEncode,
    /// A library model's embedding: tokens to rows.
    Embed,
    /// A library model's block: attention and feed-forward layer.
    Block,
    /// A library model's unembedding: rows to tokens.
    Unembed,
    /// The integer pass's row of the embedding.
    Embedding,
    /// A root-mean-square normalisation, but for its square root and its
    /// reciprocal where they are steps of their own.
    Normalisation,
    /// The integer square root of a normalisation's sum of squares.
    SquareRoot,
    /// A rounded reciprocal: of a normalisation's root, or of the sum of a
    /// head's powers.
    Reciprocal,
    /// An exact product of a weight matrix and a vector.
    WeightProduct,
    /// A product of a weight matrix and a vector of floats, every dot
    /// product a loop from +0 in index order.
    FloatWeightProduct,
    /// Exact products rescaled: by a row's multiplier, or by the softmax's
    /// reciprocal.
    Rescale,
    /// The rotary turn of queries and keys.
    Rotation,
    /// The scores of a head: its cached keys times its query, exactly in
    /// integers and as a loop of floats.
    Scores,
    /// A head's weights from its scores: in integers its powers and their
    /// sum, in floats the scores scaled and their softmax.
    Softmax,
    /// The sum of a head's values weighted by its powers or its weights.
    WeightedValues,
    /// An addition to the residual stream.
    Residual,
    /// The gate function, times the up projection.
    GatedUnit,
    /// The next token chosen from integer logits, by the library's
    /// `sample_logits` at a temperature or `integer_vector_argmax`
    /// without one.
    Sample,
    /// The next token chosen from float scores, natively.
    FloatSample,
    /// A token to its bytes, by the library's tokenizer.
    TokenDecode,
}

named_option! {
    Step: "step" {
        TokenEncode => "token-encode",
        Embed => "embed",
        Block => "block",
        Unembed => "unembed",
        Embedding => "embedding",
        Normalisation => "normalisation",
        SquareRoot => "square-root",
        Reciprocal => "reciprocal",
        WeightProduct => "weight-product",
        FloatWeightProduct => "float-weight-product",
        Rescale => "rescale",
        Rotation => "rotation",
        Scores => "scores",
        Softmax => "softmax",
        WeightedValues => "weighted-values",
        Residual => "residual",
        GatedUnit => "gated-unit",
        Sample => "sample",
        FloatSample => "float-sample",
        TokenDecode => "token-decode",
    }
}

impl Step {
    /// Whether the library has a term for the step. The others run
    /// natively whatever the policy: "native only, no term yet".
    #[must_use]
    pub const fn has_term(self) -> bool {
        match self {
            Self::TokenEncode
            | Self::Embed
            | Self::Block
            | Self::Unembed
            | Self::SquareRoot
            | Self::Reciprocal
            | Self::WeightProduct
            | Self::FloatWeightProduct
            | Self::Scores
            | Self::WeightedValues
            | Self::Sample
            | Self::TokenDecode => true,
            Self::Embedding
            | Self::Normalisation
            | Self::Rescale
            | Self::Rotation
            | Self::Softmax
            | Self::Residual
            | Self::GatedUnit
            | Self::FloatSample => false,
        }
    }

    /// The step's place in [`ALL`](Self::ALL).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}
