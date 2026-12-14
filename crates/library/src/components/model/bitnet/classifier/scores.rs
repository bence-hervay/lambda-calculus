//! The two passes natively: the stream as integers, the integer scores,
//! the bound, the candidates and their scores in floating point.

use std::cmp::Ordering;
use std::fmt;

use super::bounds::{RowBound, ScoreBounds};
use super::reach::Reach;
use super::rows::{ScaledRow, ScaledRows};
use crate::ProductForm;
use crate::components::model::bitnet::embedding::Embedding;
use crate::number::{Floating, Integer, Natural, RoundingDirection};

/// The choices of the first pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ClassifyOptions {
    /// `b`: the bits of a weight's magnitude, from 1 to 15.
    pub weight_width: u32,
    /// `q`: the fractional bits of an entry of the stream, at most
    /// [`ClassifyOptions::MAXIMUM_FRACTION`].
    pub fraction: u32,
    /// The tokens scored in floating point beside those that may be the
    /// best, for a draw.
    pub reach: Reach,
}

impl ClassifyOptions {
    /// Eight bits a weight with a scale a row, ten fractional bits, and
    /// the best token alone.
    pub const DEFAULT: Self = Self { weight_width: 8, fraction: 10, reach: Reach::BEST };
    /// The most bits a weight's magnitude may take.
    pub const MAXIMUM_WEIGHT_WIDTH: u32 = 15;
    /// The most fractional bits an entry may take.
    pub const MAXIMUM_FRACTION: u32 = 30;
}

impl Default for ClassifyOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A classifier that cannot be made: one the bound does not hold for, or
/// one whose first pass a form cannot hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ClassifierError {
    /// A weight of no bits, or of more than the most.
    WeightWidth {
        /// The width asked for.
        asked: u32,
    },
    /// More fractional bits than the most.
    Fraction {
        /// The bits asked for.
        asked: u32,
    },
    /// Logits of more bits after the point than the most.
    Logits {
        /// The bits asked for.
        asked: u32,
    },
    /// A format into which bfloat16 does not widen exactly: one of fewer
    /// than eight bits of significand or of exponent.
    Format {
        /// Its bits of significand.
        precision: usize,
        /// Its bits of exponent.
        exponent: usize,
    },
    /// Rows longer than `2^(P − 2)`, past which the bound on the format's
    /// rounding is not stated.
    Columns {
        /// The length of a row.
        columns: usize,
        /// The longest for the format.
        maximum: u64,
    },
    /// A form of the integer product that holds no weight as wide as the
    /// width asks for.
    Form {
        /// The form asked for.
        form: ProductForm,
        /// The width asked for.
        weight_width: u32,
    },
}

impl fmt::Display for ClassifierError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WeightWidth { asked } => write!(
                formatter,
                "a weight of {asked} bits; a classifier takes 1 to {}",
                ClassifyOptions::MAXIMUM_WEIGHT_WIDTH
            ),
            Self::Fraction { asked } => write!(
                formatter,
                "{asked} fractional bits; a classifier takes at most {}",
                ClassifyOptions::MAXIMUM_FRACTION
            ),
            Self::Logits { asked } => write!(
                formatter,
                "logits of {asked} bits after the point; a classifier takes at most {}",
                Reach::MAXIMUM_LOGITS
            ),
            Self::Format { precision, exponent } => write!(
                formatter,
                "bfloat16 does not widen exactly into {precision} bits of significand and \
                 {exponent} of exponent; a classifier needs at least 8 of each"
            ),
            Self::Columns { columns, maximum } => write!(
                formatter,
                "rows of {columns} numbers; the format's rounding is bounded for at most {maximum}"
            ),
            Self::Form { form, weight_width } => {
                write!(formatter, "the {form} form holds no weight of {weight_width} bits")
            }
        }
    }
}

impl std::error::Error for ClassifierError {}

/// What the two passes found: the best token, the candidates the first
/// pass left, in order, and their scores in floating point.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Classification<const P: usize, const W: usize> {
    /// The first token with the greatest score.
    pub token: usize,
    /// The tokens the first pass could not rule out, in order.
    pub candidates: Vec<usize>,
    /// The score of each candidate in floating point.
    pub scores: Vec<Floating<P, W>>,
}

/// The classifier of an embedding in the format of precision `P` and
/// exponent width `W`: its rows as the first pass holds them and the
/// constants of the bound.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Classifier<const P: usize, const W: usize> {
    rows: ScaledRows,
    bounds: ScoreBounds,
    options: ClassifyOptions,
    columns: usize,
}

impl<const P: usize, const W: usize> Classifier<P, W> {
    /// The classifier of `embedding` with the choices of `options`.
    ///
    /// # Errors
    ///
    /// Fails if a choice is out of its range, if the format is narrower
    /// than bfloat16, or if the rows are too long for the format.
    pub fn new(embedding: &Embedding, options: ClassifyOptions) -> Result<Self, ClassifierError> {
        let ClassifyOptions { weight_width, fraction, reach } = options;
        if !(1..=ClassifyOptions::MAXIMUM_WEIGHT_WIDTH).contains(&weight_width) {
            return Err(ClassifierError::WeightWidth { asked: weight_width });
        }
        if fraction > ClassifyOptions::MAXIMUM_FRACTION {
            return Err(ClassifierError::Fraction { asked: fraction });
        }
        if reach.logits > Reach::MAXIMUM_LOGITS {
            return Err(ClassifierError::Logits { asked: reach.logits });
        }
        if P < 8 || W < 8 {
            return Err(ClassifierError::Format { precision: P, exponent: W });
        }
        let columns = embedding.columns();
        let maximum = 1_u64 << (P - 2).min(63);
        let count = u64::try_from(columns).unwrap_or(u64::MAX);
        if count > maximum {
            return Err(ClassifierError::Columns { columns, maximum });
        }
        // `c`: the least with `2^c ≥ n`, at most `P − 2`.
        let bits = u64::from(count.max(1).next_power_of_two().trailing_zeros());
        let rows = ScaledRows::new(embedding, weight_width);
        let precision = i64::try_from(P).expect("a precision");
        let least_exponent = 2 - (1_i64 << (W - 1));
        let exponent = i64::try_from(bits).expect("a few bits") + 2 + least_exponent - precision
            + i64::from(fraction)
            - i64::from(rows.lowest_scale());
        let subnormals = u64::try_from(exponent)
            .ok()
            .filter(|&exponent| exponent > 0)
            .map_or_else(|| Integer::from(1), |exponent| Integer::from(1).shift_left(exponent));
        let lowest = rows.lowest_scale();
        let half = count.div_ceil(2);
        let bounds = ScoreBounds {
            half,
            reach: rows.largest_magnitude() + half,
            rounding_shift: u64::try_from(P).expect("a precision") - 2 - bits,
            subnormals,
            margin: reach.margin(fraction, lowest),
            rows: rows
                .rows()
                .iter()
                .map(|row| RowBound {
                    shift: u64::try_from(row.scale() - lowest).expect("at least the least"),
                    magnitude: row.magnitude(),
                })
                .collect(),
        };
        Ok(Self { rows, bounds, options, columns })
    }

    /// The rows as the first pass holds them.
    #[must_use]
    pub const fn rows(&self) -> &ScaledRows {
        &self.rows
    }

    /// The constants of the bound.
    #[must_use]
    pub const fn bounds(&self) -> &ScoreBounds {
        &self.bounds
    }

    /// The choices it was made with.
    #[must_use]
    pub const fn options(&self) -> ClassifyOptions {
        self.options
    }

    /// `X`: every entry of `stream` times `2^q`, rounded to the nearest
    /// integer, a tie to the even one.
    ///
    /// # Panics
    ///
    /// Panics if an entry is not finite or reaches `2^(62 − q)`, which
    /// would not be exact in the 62 bits the term holds an integer to, or
    /// if the stream is not as long as a row.
    #[must_use]
    pub fn stream(&self, stream: &[Floating<P, W>]) -> Vec<Integer> {
        assert_eq!(stream.len(), self.columns, "a stream as long as a row");
        stream
            .iter()
            .map(|entry| {
                let integer = entry
                    .scale_b(i64::from(self.options.fraction))
                    .to_integer(RoundingDirection::NearestEven)
                    .expect("the classifier scores a finite stream");
                assert!(
                    i64::try_from(&integer).is_ok_and(|integer| integer.unsigned_abs() >> 62 == 0),
                    "the classifier scores a stream below 2^(62 − q)"
                );
                integer
            })
            .collect()
    }

    /// `S_t`, the first pass's score of `token` on the stream's integers.
    #[must_use]
    pub fn score(&self, token: usize, stream: &[Integer]) -> Integer {
        integer_score(&self.rows.rows()[token], stream, small(stream).as_deref())
    }

    /// The first pass's score of every token.
    #[must_use]
    pub fn scores(&self, stream: &[Integer]) -> Vec<Integer> {
        let small = small(stream);
        self.rows.rows().iter().map(|row| integer_score(row, stream, small.as_deref())).collect()
    }

    /// Both passes on `stream`, the final normalised stream, with the
    /// rows of `embedding`, which the classifier was made from.
    ///
    /// # Panics
    ///
    /// Panics if an entry is not finite, the stream is not as long as a
    /// row, or the embedding has another number of rows.
    #[must_use]
    pub fn classify(
        &self,
        embedding: &Embedding,
        stream: &[Floating<P, W>],
    ) -> Classification<P, W> {
        assert_eq!(embedding.rows(), self.rows.rows().len(), "the classifier's embedding");
        let integers = self.stream(stream);
        let scores = self.scores(&integers);
        let candidates = self.bounds.candidates(&scores, &self.bounds.widening(&integers));
        let scores: Vec<Floating<P, W>> =
            candidates.iter().map(|&token| float_score(embedding, token, stream)).collect();
        Classification { token: candidates[best(&scores)], candidates, scores }
    }
}

/// The entries of `stream` as 64-bit integers, if every one is below
/// `2^62` and there are fewer than `2^48`: then a score is a sum in 128
/// bits that cannot overflow.
fn small(stream: &[Integer]) -> Option<Vec<i64>> {
    if stream.len() >> 48 != 0 {
        return None;
    }
    stream
        .iter()
        .map(|entry| i64::try_from(entry).ok().filter(|entry| entry.unsigned_abs() >> 62 == 0))
        .collect()
}

/// `Σ_i W_i X_i`, in 128 bits when the entries are `small`.
fn integer_score(row: &ScaledRow, stream: &[Integer], small: Option<&[i64]>) -> Integer {
    match small {
        Some(entries) => {
            let sum: i128 = row
                .weights()
                .iter()
                .zip(entries)
                .map(|(&weight, &entry)| i128::from(weight) * i128::from(entry))
                .sum();
            let magnitude = sum.unsigned_abs();
            let high = u64::try_from(magnitude >> 64).expect("64 bits");
            let low = u64::try_from(magnitude & u128::from(u64::MAX)).expect("64 bits");
            Integer::from_sign_and_magnitude(
                sum < 0,
                (Natural::from(high) << 64) + Natural::from(low),
            )
        }
        _ => row
            .weights()
            .iter()
            .zip(stream)
            .map(|(&weight, entry)| Integer::from(i64::from(weight)) * entry)
            .sum(),
    }
}

/// `f_t`: the dot product of row `token` of `embedding`, widened, with
/// `stream`, in index order.
pub(in crate::components::model::bitnet) fn float_score<const P: usize, const W: usize>(
    embedding: &Embedding,
    token: usize,
    stream: &[Floating<P, W>],
) -> Floating<P, W> {
    let row: Vec<Floating<P, W>> =
        embedding.row(token).into_iter().map(Floating::convert::<P, W>).collect();
    Floating::dot(&row, stream)
}

/// The position of the first greatest of `scores`, which are finite; the
/// two zeros are equal.
///
/// # Panics
///
/// Panics if there are no scores.
pub(in crate::components::model::bitnet) fn best<const P: usize, const W: usize>(
    scores: &[Floating<P, W>],
) -> usize {
    assert!(!scores.is_empty(), "a score to choose from");
    let mut best = 0;
    for (position, &score) in scores.iter().enumerate() {
        if score.compare(scores[best]) == Some(Ordering::Greater) {
            best = position;
        }
    }
    best
}
