//! The proportion in which a pixel of a picture is drawn into a frame.

use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;

/// How many times as high as wide a pixel of the picture is drawn: the
/// fraction `high / wide`, in lowest terms, each part at most `u32::MAX`.
///
/// A framing that keeps proportions draws the picture at the scale
/// `wide · s` across and `high · s` down for the largest `s` that fits,
/// so that a picture far wider than high, the diagram of a long run, can
/// be drawn taller than its own proportions would let it. The default is
/// [`SQUARE`](Self::SQUARE).
///
/// ```
/// use lambda_diagram::Aspect;
///
/// let taller = Aspect::new(8, 2).expect("neither is zero");
/// assert_eq!((taller.high(), taller.wide()), (4, 1));
/// assert_eq!(taller.to_string(), "4");
/// assert_eq!("4".parse(), Ok(taller));
/// assert_eq!("1/4".parse::<Aspect>().map(Aspect::wide), Ok(4));
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Aspect {
    high: NonZeroU32,
    wide: NonZeroU32,
}

impl Aspect {
    /// A pixel of the picture drawn as high as wide.
    pub const SQUARE: Self = Self { high: NonZeroU32::MIN, wide: NonZeroU32::MIN };

    /// A pixel drawn `high / wide` times as high as wide, in lowest terms,
    /// or `None` if either is zero.
    #[must_use]
    pub const fn new(high: u32, wide: u32) -> Option<Self> {
        if high == 0 || wide == 0 {
            return None;
        }
        let (mut a, mut b) = (high, wide);
        while a != 0 {
            let remainder = b % a;
            b = a;
            a = remainder;
        }
        match (NonZeroU32::new(high / b), NonZeroU32::new(wide / b)) {
            (Some(high), Some(wide)) => Some(Self { high, wide }),
            _ => None,
        }
    }

    /// The numerator: how high a pixel is drawn, in parts of which it is
    /// [`wide`](Self::wide) wide.
    #[must_use]
    pub const fn high(self) -> u32 {
        self.high.get()
    }

    /// The denominator: how wide a pixel is drawn, in parts of which it
    /// is [`high`](Self::high) high.
    #[must_use]
    pub const fn wide(self) -> u32 {
        self.wide.get()
    }
}

impl Default for Aspect {
    fn default() -> Self {
        Self::SQUARE
    }
}

/// `high/wide`, or `high` alone when `wide` is one.
impl fmt::Display for Aspect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.wide.get() == 1 {
            write!(formatter, "{}", self.high)
        } else {
            write!(formatter, "{}/{}", self.high, self.wide)
        }
    }
}

/// Text that is not a whole number or a ratio of two, each from one to
/// `u32::MAX`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InvalidAspect {
    /// What was given.
    pub given: String,
}

impl fmt::Display for InvalidAspect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is not an aspect: expected how many times as high as wide a pixel is drawn, \
             a whole number or a ratio such as 1/4, of numbers from 1 to {}",
            self.given,
            u32::MAX
        )
    }
}

impl std::error::Error for InvalidAspect {}

/// Reads `high/wide` or a whole number, in decimal digits.
impl FromStr for Aspect {
    type Err = InvalidAspect;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let number = |digits: &str| {
            let decimal = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
            decimal.then(|| digits.parse::<u32>().ok()).flatten()
        };
        let (high, wide) = match text.split_once('/') {
            Some((high, wide)) => (number(high), number(wide)),
            None => (number(text), Some(1)),
        };
        high.zip(wide)
            .and_then(|(high, wide)| Self::new(high, wide))
            .ok_or_else(|| InvalidAspect { given: text.to_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_aspect_is_kept_in_lowest_terms_and_is_never_zero() {
        let aspect = |high, wide| Aspect::new(high, wide).expect("neither is zero");
        assert_eq!(aspect(6, 4), aspect(3, 2));
        assert_eq!((aspect(6, 4).high(), aspect(6, 4).wide()), (3, 2));
        assert_eq!(aspect(7, 7), Aspect::SQUARE);
        assert_eq!(aspect(u32::MAX, u32::MAX), Aspect::SQUARE);
        assert_eq!(Aspect::new(0, 1), None);
        assert_eq!(Aspect::new(1, 0), None);
        assert_eq!(Aspect::default(), Aspect::SQUARE);
    }

    #[test]
    fn an_aspect_is_written_and_read_as_a_fraction_or_a_whole_number() {
        let aspect = |high, wide| Aspect::new(high, wide).expect("neither is zero");
        assert_eq!(aspect(4, 1).to_string(), "4");
        assert_eq!(aspect(1, 4).to_string(), "1/4");
        assert_eq!("3/2".parse(), Ok(aspect(3, 2)));
        assert_eq!("4294967295".parse::<Aspect>().map(Aspect::high), Ok(u32::MAX));
        for given in
            ["", "0", "1/0", "0/1", "/", "4/", "/4", "-4", "1.5", "4294967296", "1/2/3", "4x1"]
        {
            assert_eq!(given.parse::<Aspect>(), Err(InvalidAspect { given: given.into() }));
        }
        assert_eq!(
            "0".parse::<Aspect>().unwrap_err().to_string(),
            "\"0\" is not an aspect: expected how many times as high as wide a pixel is drawn, \
             a whole number or a ratio such as 1/4, of numbers from 1 to 4294967295"
        );
    }
}
