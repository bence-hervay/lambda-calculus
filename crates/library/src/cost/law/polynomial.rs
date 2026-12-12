//! Exact polynomials, found by finite differences.

use std::fmt;
use std::ops::RangeInclusive;

/// The highest degree [`Polynomial::fit`] looks for.
pub const MAXIMUM_DEGREE: u32 = 6;

/// A polynomial in the size `k` with rational coefficients, found exactly
/// from integer values at consecutive sizes.
///
/// The `d`-th differences of a polynomial of degree `d` are constant, and
/// those of every higher order are zero; that is how [`fit`](Self::fit)
/// finds the degree, without rounding anywhere. The constant `d`-th
/// difference is `d!` times the leading coefficient.
///
/// ```
/// use lambda_library::cost::law::Polynomial;
///
/// // 16k + 18 at k = 2, 3, 4, 5.
/// let line = Polynomial::fit(2, &[50, 66, 82, 98]).unwrap();
/// assert_eq!((line.degree(), line.to_string()), (1, "16k + 18".to_owned()));
/// // (k² + k) / 2, the triangular numbers, at k = 1 … 5.
/// let triangle = Polynomial::fit(1, &[1, 3, 6, 10, 15]).unwrap();
/// assert_eq!(triangle.to_string(), "(k² + k) / 2");
/// assert!(triangle.leading_within(&(0..=1)));
/// // Powers of two are no polynomial.
/// assert_eq!(Polynomial::fit(1, &[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]), None);
/// ```
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Polynomial {
    /// The coefficients times the denominator, of `k⁰` first. The last is
    /// not zero, unless the polynomial is zero and this has one entry.
    numerators: Vec<i128>,
    /// Positive, a divisor of `d!`, and without a factor common to every
    /// numerator.
    denominator: i64,
}

impl Polynomial {
    /// The polynomial of the least degree that takes the value `values[i]`
    /// at the size `first + i` for every `i`, if there is one of degree at
    /// most [`MAXIMUM_DEGREE`] that is confirmed by at least two values
    /// beyond the `degree + 1` that determine it.
    #[must_use]
    pub fn fit(first: u64, values: &[u64]) -> Option<Self> {
        let first = i128::from(first);
        let mut rows: Vec<Vec<i128>> =
            vec![values.iter().map(|&value| i128::from(value)).collect()];
        for degree in 0..=MAXIMUM_DEGREE as usize {
            let last = &rows[degree];
            let next: Vec<i128> = last.windows(2).map(|pair| pair[1] - pair[0]).collect();
            if next.len() < 2 {
                return None;
            }
            if next.iter().all(|&difference| difference == 0) {
                let initial: Vec<i128> = rows.iter().map(|row| row[0]).collect();
                return Some(Self::from_newton(first, &initial));
            }
            rows.push(next);
        }
        None
    }

    /// The polynomial `Σ initial[i] · C(k − first, i)`, expanded.
    fn from_newton(first: i128, initial: &[i128]) -> Self {
        let degree = initial.len() - 1;
        let factorial: i128 = (1..=degree as i128).product();
        // factorial · p(k) = Σ initial[i] · (factorial / i!) · (k − first)(k − first − 1)…
        let mut numerators = vec![0_i128; degree + 1];
        let mut falling = vec![1_i128]; // (k − first)…(k − first − i + 1)
        let mut over_factorial = factorial; // factorial / i!
        for (i, &difference) in initial.iter().enumerate() {
            if i > 0 {
                over_factorial /= i as i128;
                let root = first + i as i128 - 1;
                let mut product = vec![0_i128; falling.len() + 1];
                for (power, &coefficient) in falling.iter().enumerate() {
                    product[power + 1] += coefficient;
                    product[power] -= coefficient * root;
                }
                falling = product;
            }
            for (power, &coefficient) in falling.iter().enumerate() {
                numerators[power] += difference * over_factorial * coefficient;
            }
        }
        while numerators.len() > 1 && numerators.last() == Some(&0) {
            numerators.pop();
        }
        let common = numerators.iter().fold(factorial, |common, &numerator| gcd(common, numerator));
        let numerators = numerators.into_iter().map(|numerator| numerator / common).collect();
        let denominator =
            i64::try_from(factorial / common).expect("a factorial up to MAXIMUM_DEGREE is small");
        Self { numerators, denominator }
    }

    /// `d!`, for the degree `d`.
    fn factorial(&self) -> i128 {
        (1..=i128::from(self.degree())).product()
    }

    /// The degree. The zero polynomial has degree zero.
    #[must_use]
    pub fn degree(&self) -> u32 {
        u32::try_from(self.numerators.len() - 1).expect("the degree is at most MAXIMUM_DEGREE")
    }

    /// The leading coefficient as a fraction in lowest terms: numerator and
    /// a positive denominator.
    #[must_use]
    pub fn leading(&self) -> (i128, i128) {
        let numerator = self.numerators[self.numerators.len() - 1];
        let denominator = i128::from(self.denominator);
        let common = gcd(numerator, denominator);
        (numerator / common, denominator / common)
    }

    /// Whether the leading coefficient lies in `band`, exactly: `low ≤ c ≤
    /// high` is checked as `low · d! ≤ d! · c ≤ high · d!` in integers.
    #[must_use]
    pub fn leading_within(&self, band: &RangeInclusive<u64>) -> bool {
        let factorial = self.factorial();
        // d! · c, a whole number because the denominator divides d!.
        let numerator = self.numerators[self.numerators.len() - 1];
        let scaled_leading = numerator * (factorial / i128::from(self.denominator));
        let scaled = |bound: u64| i128::from(bound) * factorial;
        (scaled(*band.start())..=scaled(*band.end())).contains(&scaled_leading)
    }

    /// The value at `size`, if it is a whole number.
    #[must_use]
    pub fn at(&self, size: u64) -> Option<i128> {
        let size = i128::from(size);
        let scaled = self.numerators.iter().rev().fold(0, |sum, &numerator| sum * size + numerator);
        let denominator = i128::from(self.denominator);
        (scaled % denominator == 0).then_some(scaled / denominator)
    }
}

impl fmt::Display for Polynomial {
    /// Highest power first, in `k`: `16k + 18`, `14k² + 20k + 7`,
    /// `(k² + k) / 2`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut text = String::new();
        for (power, &numerator) in self.numerators.iter().enumerate().rev() {
            if numerator == 0 && self.numerators.len() > 1 {
                continue;
            }
            let magnitude = numerator.unsigned_abs();
            match (text.is_empty(), numerator < 0) {
                (true, true) => text.push('-'),
                (true, false) => {}
                (false, true) => text.push_str(" - "),
                (false, false) => text.push_str(" + "),
            }
            if magnitude != 1 || power == 0 {
                text.push_str(&magnitude.to_string());
            }
            match power {
                0 => {}
                1 => text.push('k'),
                2 => text.push_str("k²"),
                3 => text.push_str("k³"),
                _ => text.push_str(&format!("k^{power}")),
            }
        }
        if self.denominator == 1 {
            formatter.write_str(&text)
        } else if self.numerators.iter().filter(|&&numerator| numerator != 0).count() > 1 {
            write!(formatter, "({text}) / {}", self.denominator)
        } else {
            write!(formatter, "{text} / {}", self.denominator)
        }
    }
}

/// The greatest common divisor, never negative; `gcd(0, 0)` is zero.
fn gcd(mut first: i128, mut second: i128) -> i128 {
    first = first.abs();
    second = second.abs();
    while second != 0 {
        (first, second) = (second, first % second);
    }
    first
}
