//! The kinds of step a forward pass is staged into.

use lambda_term::option::named_option;

/// A kind of step: a component applied to the values of the step before,
/// reduced to its normal form before the next begins, or computed
/// natively where the component has no term yet.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Step {
    /// A library model's embedding: tokens to rows.
    Embed,
    /// A library model's block: attention and feed-forward layer.
    Block,
    /// A library model's unembedding: rows to tokens.
    Unembed,
    /// The integer pass's row of the embedding.
    Embedding,
    /// A root-mean-square normalisation.
    Normalisation,
    /// An exact product of a weight matrix and a vector.
    WeightProduct,
    /// Exact products rescaled: by a row's multiplier, or by the softmax's
    /// reciprocal.
    Rescale,
    /// The rotary turn of queries and keys.
    Rotation,
    /// The exact scores of a head: its cached keys times its query.
    Scores,
    /// A head's powers from its scores, and the reciprocal of their sum.
    Softmax,
    /// The exact sum of a head's values weighted by its powers.
    WeightedValues,
    /// An addition to the residual stream.
    Residual,
    /// The gate function by its table, times the up projection.
    GatedUnit,
}

named_option! {
    Step: "step" {
        Embed => "embed",
        Block => "block",
        Unembed => "unembed",
        Embedding => "embedding",
        Normalisation => "normalisation",
        WeightProduct => "weight-product",
        Rescale => "rescale",
        Rotation => "rotation",
        Scores => "scores",
        Softmax => "softmax",
        WeightedValues => "weighted-values",
        Residual => "residual",
        GatedUnit => "gated-unit",
    }
}

impl Step {
    /// Whether the library has a term for the step. The others run
    /// natively whatever the policy: "native only, no term yet".
    #[must_use]
    pub const fn has_term(self) -> bool {
        match self {
            Self::Embed
            | Self::Block
            | Self::Unembed
            | Self::WeightProduct
            | Self::Scores
            | Self::WeightedValues => true,
            Self::Embedding
            | Self::Normalisation
            | Self::Rescale
            | Self::Rotation
            | Self::Softmax
            | Self::Residual
            | Self::GatedUnit => false,
        }
    }

    /// The step's place in [`ALL`](Self::ALL).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}
