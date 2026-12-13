//! Whole factors by which a picture is enlarged.

use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;

/// How many times larger a picture is drawn on each axis: every pixel
/// becomes a rectangle of `horizontal` pixels across and `vertical` down,
/// a square when the two are equal. Neither is zero.
///
/// ```
/// use lambda_diagram::Scale;
///
/// let square = Scale::new(8).expect("not zero");
/// assert_eq!((square.horizontal(), square.vertical()), (8, 8));
/// let taller = Scale::axes(2, 8).expect("neither is zero");
/// assert_eq!(taller.to_string(), "2x8");
/// assert_eq!("2x8".parse(), Ok(taller));
/// assert_eq!("8".parse(), Ok(square));
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Scale {
    horizontal: NonZeroU32,
    vertical: NonZeroU32,
}

impl Scale {
    /// The original size.
    pub const ONE: Self = Self { horizontal: NonZeroU32::MIN, vertical: NonZeroU32::MIN };

    /// A scale of `factor` on both axes, or `None` if `factor` is zero.
    #[must_use]
    pub const fn new(factor: u32) -> Option<Self> {
        Self::axes(factor, factor)
    }

    /// A scale of `horizontal` across and `vertical` down, or `None` if
    /// either is zero.
    #[must_use]
    pub const fn axes(horizontal: u32, vertical: u32) -> Option<Self> {
        match (NonZeroU32::new(horizontal), NonZeroU32::new(vertical)) {
            (Some(horizontal), Some(vertical)) => Some(Self { horizontal, vertical }),
            _ => None,
        }
    }

    /// The factor across.
    #[must_use]
    pub const fn horizontal(self) -> u32 {
        self.horizontal.get()
    }

    /// The factor down.
    #[must_use]
    pub const fn vertical(self) -> u32 {
        self.vertical.get()
    }

    /// Whether every pixel becomes a square.
    #[must_use]
    pub const fn is_square(self) -> bool {
        self.horizontal.get() == self.vertical.get()
    }
}

impl Default for Scale {
    fn default() -> Self {
        Self::ONE
    }
}

/// The factor alone when it is the same on both axes, else
/// `horizontal` and `vertical` joined by `x`.
impl fmt::Display for Scale {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_square() {
            write!(formatter, "{}", self.horizontal)
        } else {
            write!(formatter, "{}x{}", self.horizontal, self.vertical)
        }
    }
}

/// Text that is not a whole factor, or two joined by `x`, each from one
/// to `u32::MAX`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InvalidScale {
    /// What was given.
    pub given: String,
}

impl fmt::Display for InvalidScale {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is not a scale: expected a whole number from 1 to {}, \
             or two joined by x, across then down",
            self.given,
            u32::MAX
        )
    }
}

impl std::error::Error for InvalidScale {}

/// Reads a whole factor for both axes, or `horizontal` and `vertical`
/// joined by `x`, in decimal digits.
impl FromStr for Scale {
    type Err = InvalidScale;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let factor = |digits: &str| {
            let decimal = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
            decimal.then(|| digits.parse::<u32>().ok()).flatten()
        };
        let (horizontal, vertical) = match text.split_once('x') {
            Some((horizontal, vertical)) => (factor(horizontal), factor(vertical)),
            None => (factor(text), factor(text)),
        };
        horizontal
            .zip(vertical)
            .and_then(|(horizontal, vertical)| Self::axes(horizontal, vertical))
            .ok_or_else(|| InvalidScale { given: text.to_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_is_never_zero() {
        assert_eq!(Scale::new(0), None);
        assert_eq!(Scale::axes(3, 0), None);
        assert_eq!(Scale::axes(0, 3), None);
        assert_eq!(Scale::new(1), Some(Scale::ONE));
        assert_eq!(Scale::default(), Scale::ONE);
        let twelve = Scale::new(12).expect("twelve is not zero");
        assert_eq!((twelve.horizontal(), twelve.vertical()), (12, 12));
        assert!(twelve.is_square() && !Scale::axes(1, 2).unwrap().is_square());
        assert_eq!(size_of::<Option<Scale>>(), size_of::<u64>());
    }

    #[test]
    fn a_scale_is_written_and_read_as_one_factor_or_two() {
        assert_eq!(Scale::new(12).unwrap().to_string(), "12");
        assert_eq!(Scale::axes(1, 4).unwrap().to_string(), "1x4");
        assert_eq!("12".parse(), Ok(Scale::new(12).unwrap()));
        assert_eq!("1x4".parse(), Ok(Scale::axes(1, 4).unwrap()));
        assert_eq!("4x4".parse::<Scale>().map(|scale| scale.to_string()), Ok("4".to_owned()));
        assert_eq!("4294967295x1".parse::<Scale>().map(Scale::horizontal), Ok(u32::MAX));
        for given in [
            "",
            "0",
            "2x0",
            "0x2",
            "x",
            "2x",
            "x2",
            "2x2x2",
            "4294967296",
            "1x4294967296",
            "-1",
            "+1",
            "1.5",
            "2X2",
            "2 x 2",
            "2*2",
        ] {
            assert_eq!(given.parse::<Scale>(), Err(InvalidScale { given: given.into() }));
        }
        assert_eq!(
            "2x0".parse::<Scale>().unwrap_err().to_string(),
            "\"2x0\" is not a scale: expected a whole number from 1 to 4294967295, \
             or two joined by x, across then down"
        );
    }
}
