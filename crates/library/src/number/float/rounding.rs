//! The directions in which a number is rounded to an integer.

use lambda_term::option::named_option;

/// Which way a number between two integers goes (IEEE 754 clause 4.3):
/// the rounding-direction attribute of `convertToInteger` and
/// `roundToIntegral`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum RoundingDirection {
    /// To the nearest integer, and from a tie to the even one
    /// (`roundTiesToEven`).
    #[default]
    NearestEven,
    /// To the integer nearer zero (`roundTowardZero`): the integer part.
    TowardZero,
    /// To the integer below (`roundTowardNegative`): the floor.
    TowardNegative,
    /// To the integer above (`roundTowardPositive`): the ceiling.
    TowardPositive,
}

named_option! {
    RoundingDirection: "rounding direction" {
        NearestEven => "nearest-even",
        TowardZero => "toward-zero",
        TowardNegative => "toward-negative",
        TowardPositive => "toward-positive",
    }
}

impl RoundingDirection {
    /// Whether a magnitude whose integer part is odd or even (`odd`), of
    /// this sign (`negative`), goes up to the next integer, from the first
    /// bit below the unit (`round`) and whether any bit below that is a one
    /// (`sticky`).
    #[must_use]
    pub const fn rounds_up(self, negative: bool, odd: bool, round: bool, sticky: bool) -> bool {
        match self {
            Self::NearestEven => round && (sticky || odd),
            Self::TowardZero => false,
            Self::TowardNegative => negative && (round || sticky),
            Self::TowardPositive => !negative && (round || sticky),
        }
    }
}
