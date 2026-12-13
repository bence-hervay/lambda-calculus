//! The choices that make a float model into an integer one.

/// Bits after the binary point: a quantity at `Fraction(f)` is the
/// integer `round(value · 2^f)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Fraction(pub u32);

/// The widths an integer model is made with. Every field is part of the
/// definition of what the model computes: two models made with different
/// options compute different things.
///
/// A configuration belongs to one model's files, like the rest of the
/// evidence: it is chosen by measuring that model's integer pass against
/// its float pass, and a model not measured starts from the
/// [default](Self::DEFAULT).
///
#[doc = include_str!("widths.md")]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct QuantiseOptions {
    /// The bits of a weight of a block, sign included: a weight is an
    /// integer of magnitude at most `2^(bits − 1) − 1`, so that 2 bits
    /// are the ternary weights −1, 0 and 1.
    pub weight_bits: u32,
    /// The same for the classifier.
    pub classifier_bits: u32,
    /// The bits of every multiplier that rescales a dot product.
    pub multiplier_bits: u32,
    /// The residual stream.
    pub residual: Fraction,
    /// A normalised vector, the input of every matrix: the entry
    /// `x / √(Σ x²)`, which the gains and `√width` folded into the matrix
    /// bring back to `x / rms(x)`.
    pub normalised: Fraction,
    /// The reciprocal of a root mean square: `round(2^bits / r)` for the
    /// root `r` of the residual's sum of squares. It keeps `bits − log₂ r`
    /// bits of precision, so it should exceed the bits the
    /// [root](super::Quantity::Root) reaches by as many as are wanted; at
    /// `r ≥ 2^(bits + 1)` the reciprocal is zero.
    pub norm_reciprocal_bits: u32,
    /// A query, with `log₂ e / √(head width)` folded in so that a score is
    /// a power of two.
    pub query: Fraction,
    /// A key.
    pub key: Fraction,
    /// A value.
    pub value: Fraction,
    /// The cosines and sines of the rotary positions.
    pub rotary: Fraction,
    /// A score's distance below the row's greatest, in powers of two: the
    /// input of the table of `2^−d`.
    pub exponent: Fraction,
    /// An entry of the table of `2^−d`, at most one.
    pub power: Fraction,
    /// The reciprocal of a row's sum of powers: `round(2^(power +
    /// bits) / sum)`.
    pub attention_reciprocal_bits: u32,
    /// What a head receives, the input of the output matrix.
    pub attended: Fraction,
    /// The gate of the feed-forward layer, and the gate function's value.
    pub gate: Fraction,
    /// The up projection of the feed-forward layer.
    pub up: Fraction,
    /// The gated unit, the input of the down matrix.
    pub hidden: Fraction,
    /// The scores of the tokens.
    pub logits: Fraction,
}

impl QuantiseOptions {
    /// What a model with no measurement of its own starts from: the one
    /// configuration measured that met the bar on both SmolLM2-135M and
    /// SmolLM2-360M (every reference step chosen as the float pass
    /// chooses it, and every greedy continuation the reference's), as the
    /// [table](Self#the-widths-measured) shows. Weights of 14 bits,
    /// activations at the fraction 12, a score's distance read at the
    /// fraction 6 and the softmax's powers at 14, every other width
    /// [stories260K's](Self::STORIES_260K).
    pub const DEFAULT: Self = Self {
        exponent: Fraction(6),
        power: Fraction(14),
        ..Self::STORIES_260K.with_widths(14, Fraction(12))
    };

    /// SmolLM2-135M's own measured choice, the narrowest configuration
    /// that met the bar on it, which it runs at: weights of 12 bits and
    /// activations at the fraction 10, the softmax's widths the
    /// [default's](Self::DEFAULT). It fails the bar on SmolLM2-360M.
    pub const SMOLLM2_135M: Self = Self {
        exponent: Fraction(6),
        power: Fraction(14),
        ..Self::STORIES_260K.with_widths(12, Fraction(10))
    };

    /// SmolLM2-360M's measured choice: the [default](Self::DEFAULT).
    pub const SMOLLM2_360M: Self = Self::DEFAULT;

    /// The widths the agreement measurements on stories260K chose: weights
    /// of nine bits, magnitudes to 255, the most the library's accumulator
    /// multiplies on its fast path; a softmax table of 178 entries; and
    /// eight fraction bits for the activations.
    pub const STORIES_260K: Self = Self {
        weight_bits: 9,
        classifier_bits: 9,
        multiplier_bits: 16,
        residual: Fraction(10),
        normalised: Fraction(10),
        norm_reciprocal_bits: 30,
        query: Fraction(8),
        key: Fraction(8),
        value: Fraction(8),
        rotary: Fraction(14),
        exponent: Fraction(4),
        power: Fraction(10),
        attention_reciprocal_bits: 10,
        attended: Fraction(8),
        gate: Fraction(8),
        up: Fraction(8),
        hidden: Fraction(8),
        logits: Fraction(8),
    };

    /// These options with weights of `weight_bits` bits in the blocks and
    /// the classifier; queries, keys, values, what a head receives, the
    /// gate, the up projection and the gated unit at the fraction
    /// `activations`; the residual stream and a normalised vector two bits
    /// finer; and the reciprocal of a normalisation's root 32 bits beyond
    /// the stream's fraction, which keeps 16 bits of it where the stream's
    /// root reaches 2^16. A configuration named `wWaA` in the measurements
    /// is [stories260K's](Self::STORIES_260K) with the widths `W` and `A`.
    #[must_use]
    pub const fn with_widths(self, weight_bits: u32, activations: Fraction) -> Self {
        let finer = Fraction(activations.0 + 2);
        Self {
            weight_bits,
            classifier_bits: weight_bits,
            residual: finer,
            normalised: finer,
            norm_reciprocal_bits: finer.0 + 32,
            query: activations,
            key: activations,
            value: activations,
            attended: activations,
            gate: activations,
            up: activations,
            hidden: activations,
            ..self
        }
    }
}

/// The [default](QuantiseOptions::DEFAULT) widths.
impl Default for QuantiseOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}
