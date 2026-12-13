//! A fraction for each axis by which a picture is drawn.

use std::fmt;
use std::str::FromStr;

use super::ratio::{InvalidScaleRatio, ScaleRatio};
use super::scale::Scale;

/// How many output pixels one pixel of a picture becomes across and down:
/// one [`ScaleRatio`] for each axis.
///
/// ```
/// use lambda_diagram::{ScaleRatio, ScaleRatios};
///
/// let wide = "1/64x1/4".parse::<ScaleRatios>().expect("two ratios");
/// assert_eq!(wide.horizontal, ScaleRatio::new(1, 64).unwrap());
/// assert_eq!(wide.vertical, ScaleRatio::new(1, 4).unwrap());
/// assert_eq!(wide.to_string(), "1/64x1/4");
/// let both = ScaleRatios::from(ScaleRatio::new(1, 8).unwrap());
/// assert_eq!("1/8".parse(), Ok(both));
/// assert_eq!(both.to_string(), "1/8");
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ScaleRatios {
    /// Output pixels per pixel of the picture, across.
    pub horizontal: ScaleRatio,
    /// Output pixels per pixel of the picture, down.
    pub vertical: ScaleRatio,
}

impl ScaleRatios {
    /// The original size.
    pub const ONE: Self = Self::uniform(ScaleRatio::ONE);

    /// `ratio` on both axes.
    #[must_use]
    pub const fn uniform(ratio: ScaleRatio) -> Self {
        Self { horizontal: ratio, vertical: ratio }
    }

    /// The whole enlargement `scale` as a ratio on each axis.
    #[must_use]
    pub const fn whole(scale: Scale) -> Self {
        Self { horizontal: whole(scale.horizontal()), vertical: whole(scale.vertical()) }
    }
}

/// The whole factor `factor`, which is never zero, as a ratio.
const fn whole(factor: u32) -> ScaleRatio {
    match ScaleRatio::new(factor as u64, 1) {
        Some(ratio) => ratio,
        None => unreachable!(),
    }
}

impl Default for ScaleRatios {
    fn default() -> Self {
        Self::ONE
    }
}

impl From<ScaleRatio> for ScaleRatios {
    fn from(ratio: ScaleRatio) -> Self {
        Self::uniform(ratio)
    }
}

impl From<Scale> for ScaleRatios {
    fn from(scale: Scale) -> Self {
        Self::whole(scale)
    }
}

/// The ratio alone when it is the same on both axes, else the ratio
/// across and the ratio down joined by `x`.
impl fmt::Display for ScaleRatios {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.horizontal == self.vertical {
            write!(formatter, "{}", self.horizontal)
        } else {
            write!(formatter, "{}x{}", self.horizontal, self.vertical)
        }
    }
}

/// Reads one ratio for both axes, or the ratio across and the ratio down
/// joined by `x`, each as [`ScaleRatio`] reads it.
impl FromStr for ScaleRatios {
    type Err = InvalidScaleRatio;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidScaleRatio { given: text.to_owned() };
        match text.split_once('x') {
            Some((horizontal, vertical)) => Ok(Self {
                horizontal: horizontal.parse().map_err(|_| invalid())?,
                vertical: vertical.parse().map_err(|_| invalid())?,
            }),
            None => text.parse().map(Self::uniform),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
        ScaleRatio::new(numerator, denominator).expect("neither is zero")
    }

    #[test]
    fn ratios_are_written_and_read_as_one_for_both_axes_or_one_for_each() {
        let wide = ScaleRatios { horizontal: ratio(1, 64), vertical: ratio(1, 4) };
        assert_eq!(wide.to_string(), "1/64x1/4");
        assert_eq!("1/64x1/4".parse(), Ok(wide));
        assert_eq!("2/128x1/4".parse(), Ok(wide));
        assert_eq!("3".parse(), Ok(ScaleRatios::uniform(ratio(3, 1))));
        assert_eq!(
            "1/2x2/4".parse::<ScaleRatios>().map(|ratios| ratios.to_string()),
            Ok("1/2".into())
        );
        assert_eq!(ScaleRatios::default(), ScaleRatios::ONE);
        assert_eq!(
            ScaleRatios::whole(Scale::axes(2, 9).unwrap()),
            ScaleRatios { horizontal: ratio(2, 1), vertical: ratio(9, 1) }
        );
        for given in ["", "x", "1/2x", "x1/2", "1/2x1/3x1/4", "0x1", "1x0", "1/0x1", "1 x 2", "1X2"]
        {
            assert_eq!(
                given.parse::<ScaleRatios>(),
                Err(InvalidScaleRatio { given: given.into() })
            );
        }
    }
}
