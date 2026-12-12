//! Where the binary point of every quantity of the model sits.

/// Bits after the binary point: a quantity at `Fraction(f)` is the
/// integer `round(value · 2^f)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Fraction(pub u32);

impl Fraction {
    /// The bits after the point, as a count of places to shift by.
    #[must_use]
    pub const fn places(self) -> i64 {
        self.0 as i64
    }
}

/// How many places a product is shifted right by, rounding a half away
/// from zero, to be at the fraction of its result; a negative number of
/// places shifts left, exactly.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Places(pub i64);

/// The fraction of every quantity the forward pass computes. Every field
/// is part of the definition of what the model computes: two models with
/// different widths compute different things. The residual stream and
/// the logits have fractions too, but the pass does not read them: they
/// are folded into the embedding, the constant of the normalisation and
/// the multipliers of the matrices.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Widths {
    /// A normalised vector, the input of every matrix: the entry
    /// `x / √(Σ x²)`, which the gains and `√width` folded into the matrix
    /// bring back to `x / rms(x)`.
    pub normalised: Fraction,
    /// The reciprocal of the root of a residual's sum of squares:
    /// `round(2^f / r)`. It keeps `f − log₂ r` bits of precision, and is
    /// zero at `r ≥ 2^(f + 1)`.
    pub norm_reciprocal: Fraction,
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
    /// The reciprocal of a row's sum of powers, beyond the power's own
    /// fraction: `round(2^(power + f) / sum)`.
    pub attention_reciprocal: Fraction,
    /// What a head receives, the input of the output matrix.
    pub attended: Fraction,
    /// The gate of the feed-forward layer, and the gate function's value.
    pub gate: Fraction,
    /// The up projection of the feed-forward layer.
    pub up: Fraction,
    /// The gated unit, the input of the down matrix.
    pub hidden: Fraction,
}

impl Widths {
    /// The widths the emulator's agreement measurements on llama2.c's
    /// stories260K chose: a softmax table of 178 entries, and eight bits
    /// after the point for the activations.
    pub const DEFAULT: Self = Self {
        normalised: Fraction(10),
        norm_reciprocal: Fraction(30),
        query: Fraction(8),
        key: Fraction(8),
        value: Fraction(8),
        rotary: Fraction(14),
        exponent: Fraction(4),
        power: Fraction(10),
        attention_reciprocal: Fraction(10),
        attended: Fraction(8),
        gate: Fraction(8),
        up: Fraction(8),
        hidden: Fraction(8),
    };

    /// The places a normalised entry `x · ι` is shifted right by.
    #[must_use]
    pub const fn normalisation_places(&self) -> Places {
        Places(self.norm_reciprocal.places() - self.normalised.places())
    }

    /// The places a score's distance below the greatest is shifted right
    /// by, to be the table's input.
    #[must_use]
    pub const fn exponent_places(&self) -> Places {
        Places(self.query.places() + self.key.places() - self.exponent.places())
    }

    /// The fraction of the reciprocal of a sum of powers.
    #[must_use]
    pub const fn attention_reciprocal_fraction(&self) -> Fraction {
        Fraction(self.power.0 + self.attention_reciprocal.0)
    }

    /// The places `ρ · Σ e v` is shifted right by, to be what a head
    /// receives.
    #[must_use]
    pub const fn attended_places(&self) -> Places {
        let fraction = self.attention_reciprocal_fraction();
        Places(fraction.places() + self.value.places() - self.attended.places())
    }

    /// The places `σ(g) · u` is shifted right by, to be the gated unit.
    #[must_use]
    pub const fn hidden_places(&self) -> Places {
        Places(self.gate.places() + self.up.places() - self.hidden.places())
    }
}

impl Default for Widths {
    fn default() -> Self {
        Self::DEFAULT
    }
}
