//! The choices that make a float model into an integer one.

/// Bits after the binary point: a quantity at `Fraction(f)` is the
/// integer `round(value · 2^f)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Fraction(pub u32);

/// The widths an integer model is made with. Every field is part of the
/// definition of what the model computes: two models made with different
/// options compute different things.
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
    /// The widths the agreement measurements on stories260K chose: weights
    /// of nine bits, magnitudes to 255, the most the library's accumulator
    /// multiplies on its fast path; a softmax table of 178 entries; and
    /// eight fraction bits for the activations.
    pub const DEFAULT: Self = Self {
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
}

/// The [default](QuantiseOptions::DEFAULT) widths.
impl Default for QuantiseOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}
