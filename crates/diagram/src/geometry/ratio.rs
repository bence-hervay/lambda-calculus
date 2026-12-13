//! Scales that are fractions: a picture drawn smaller, or larger, by a
//! ratio of whole numbers.

use std::cmp::Ordering;
use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;

use super::scale::Scale;

/// How many pixels of a frame one pixel of a picture becomes along one
/// axis: the fraction `numerator / denominator`, kept in lowest terms and
/// never zero.
///
/// A ratio below one draws the picture smaller. An output pixel then stands
/// for a box of `denominator / numerator` pixels of the picture a side,
/// which need not be whole: at 2/5 an output pixel is two and a half
/// pixels of the picture wide, and every second pixel of the picture is
/// split between two output pixels. A ratio of one or more draws it larger.
///
/// ```
/// use lambda_diagram::ScaleRatio;
///
/// let ratio = ScaleRatio::new(6, 15).expect("neither is zero");
/// assert_eq!((ratio.numerator(), ratio.denominator()), (2, 5));
/// assert_eq!(ratio.to_string(), "2/5");
/// assert_eq!("2/5".parse(), Ok(ratio));
/// assert_eq!("3".parse::<ScaleRatio>().map(ScaleRatio::denominator), Ok(1));
/// assert_eq!(ScaleRatio::new(0, 4), None);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ScaleRatio {
    numerator: NonZeroU64,
    denominator: NonZeroU64,
}

impl ScaleRatio {
    /// The original size.
    pub const ONE: Self = Self { numerator: NonZeroU64::MIN, denominator: NonZeroU64::MIN };

    /// The ratio `numerator / denominator` in lowest terms, or `None` if
    /// either is zero.
    #[must_use]
    pub const fn new(numerator: u64, denominator: u64) -> Option<Self> {
        if numerator == 0 || denominator == 0 {
            return None;
        }
        let divisor = greatest_common_divisor(numerator, denominator);
        match (NonZeroU64::new(numerator / divisor), NonZeroU64::new(denominator / divisor)) {
            (Some(numerator), Some(denominator)) => Some(Self { numerator, denominator }),
            _ => None,
        }
    }

    /// The whole enlargement `scale` as a ratio: `scale / 1`.
    #[must_use]
    pub const fn whole(scale: Scale) -> Self {
        match Self::new(scale.get() as u64, 1) {
            Some(ratio) => ratio,
            None => unreachable!(),
        }
    }

    /// The number of output pixels in `denominator` pixels of the picture.
    #[must_use]
    pub const fn numerator(self) -> u64 {
        self.numerator.get()
    }

    /// The number of pixels of the picture that become `numerator` output
    /// pixels.
    #[must_use]
    pub const fn denominator(self) -> u64 {
        self.denominator.get()
    }

    /// Whether the ratio is a whole number: every pixel of the picture
    /// becomes a whole number of output pixels.
    #[must_use]
    pub const fn is_whole(self) -> bool {
        self.denominator.get() == 1
    }

    /// How many output pixels `pixels` pixels of the picture cover, rounded
    /// up to whole ones: the length of the picture at this scale. Computed
    /// in 128 bits, which no product of two 64-bit numbers overflows.
    #[must_use]
    pub const fn scaled_length(self, pixels: u64) -> u128 {
        (pixels as u128 * self.numerator.get() as u128).div_ceil(self.denominator.get() as u128)
    }
}

/// The greatest common divisor of two numbers, `b` if `a` is zero.
const fn greatest_common_divisor(mut a: u64, mut b: u64) -> u64 {
    while a != 0 {
        let remainder = b % a;
        b = a;
        a = remainder;
    }
    b
}

/// Ratios are ordered by their value.
impl Ord for ScaleRatio {
    fn cmp(&self, other: &Self) -> Ordering {
        let left = u128::from(self.numerator()) * u128::from(other.denominator());
        let right = u128::from(other.numerator()) * u128::from(self.denominator());
        left.cmp(&right)
    }
}

impl PartialOrd for ScaleRatio {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Default for ScaleRatio {
    fn default() -> Self {
        Self::ONE
    }
}

impl From<Scale> for ScaleRatio {
    fn from(scale: Scale) -> Self {
        Self::whole(scale)
    }
}

/// `numerator/denominator`, or the numerator alone when the ratio is
/// whole.
impl fmt::Display for ScaleRatio {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_whole() {
            write!(formatter, "{}", self.numerator)
        } else {
            write!(formatter, "{}/{}", self.numerator, self.denominator)
        }
    }
}

/// Text that is not a ratio of two whole numbers of at least one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InvalidScaleRatio {
    /// What was given.
    pub given: String,
}

impl fmt::Display for InvalidScaleRatio {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is not a scale: expected a whole number or a ratio such as 1/250, \
             of numbers from 1 to {}",
            self.given,
            u64::MAX
        )
    }
}

impl std::error::Error for InvalidScaleRatio {}

/// Reads `numerator/denominator` or a whole number, in decimal digits.
impl FromStr for ScaleRatio {
    type Err = InvalidScaleRatio;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let number = |digits: &str| {
            let decimal = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
            decimal.then(|| digits.parse::<u64>().ok()).flatten()
        };
        let (numerator, denominator) = match text.split_once('/') {
            Some((numerator, denominator)) => (number(numerator), number(denominator)),
            None => (number(text), Some(1)),
        };
        numerator
            .zip(denominator)
            .and_then(|(numerator, denominator)| Self::new(numerator, denominator))
            .ok_or_else(|| InvalidScaleRatio { given: text.to_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
        ScaleRatio::new(numerator, denominator).expect("neither is zero")
    }

    #[test]
    fn a_ratio_is_kept_in_lowest_terms_and_is_never_zero() {
        assert_eq!(ratio(1920, 4_000_000), ratio(3, 6_250));
        assert_eq!(ratio(1920, 4_000_000).numerator(), 3);
        assert_eq!(ratio(1920, 4_000_000).denominator(), 6_250);
        assert_eq!(ratio(7, 7), ScaleRatio::ONE);
        assert_eq!(ScaleRatio::new(0, 1), None);
        assert_eq!(ScaleRatio::new(1, 0), None);
        assert_eq!(ScaleRatio::new(0, 0), None);
        assert_eq!(ratio(u64::MAX, u64::MAX), ScaleRatio::ONE);
        assert_eq!(ratio(u64::MAX, 1).numerator(), u64::MAX);
        assert_eq!(ScaleRatio::whole(Scale::new(9).unwrap()), ratio(9, 1));
        assert_eq!(ScaleRatio::default(), ScaleRatio::ONE);
        assert!(ratio(4, 1).is_whole() && !ratio(1, 4).is_whole());
    }

    #[test]
    fn ratios_are_ordered_by_value() {
        assert!(ratio(1, 3) < ratio(1, 2));
        assert!(ratio(2, 3) > ratio(3, 5));
        assert!(ratio(u64::MAX, u64::MAX - 1) > ScaleRatio::ONE);
        assert_eq!(ratio(1, 2).cmp(&ratio(2, 4)), Ordering::Equal);
    }

    #[test]
    fn a_scaled_length_is_rounded_up_to_whole_pixels() {
        assert_eq!(ratio(2, 5).scaled_length(10), 4);
        assert_eq!(ratio(2, 5).scaled_length(11), 5);
        assert_eq!(ratio(2, 5).scaled_length(0), 0);
        assert_eq!(ratio(u64::MAX, 1).scaled_length(u64::MAX), u128::from(u64::MAX).pow(2));
    }

    #[test]
    fn a_ratio_is_written_and_read_as_a_fraction_or_a_whole_number() {
        assert_eq!(ratio(1, 250).to_string(), "1/250");
        assert_eq!(ratio(3, 1).to_string(), "3");
        assert_eq!("1/250".parse(), Ok(ratio(1, 250)));
        assert_eq!("4/6".parse(), Ok(ratio(2, 3)));
        assert_eq!("3".parse(), Ok(ratio(3, 1)));
        for given in ["", "0", "1/0", "0/5", "/", "1/", "/2", "-1/2", "1.5", "1/2/3", "a/b", "+1"] {
            assert_eq!(given.parse::<ScaleRatio>(), Err(InvalidScaleRatio { given: given.into() }));
        }
        let too_large = "18446744073709551616/1";
        assert!(too_large.parse::<ScaleRatio>().is_err());
        assert_eq!(
            "1/0".parse::<ScaleRatio>().unwrap_err().to_string(),
            "\"1/0\" is not a scale: expected a whole number or a ratio such as 1/250, \
             of numbers from 1 to 18446744073709551615"
        );
    }
}
