//! Why a law does not hold.

use std::fmt;
use std::ops::RangeInclusive;

use super::{Input, Pattern, Polynomial, Unit};
use crate::cost::CostError;

/// A law that does not hold, and where.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LawFailure {
    /// The name of the law.
    pub law: String,
    /// What went wrong.
    pub kind: LawFailureKind,
}

/// The ways a law can fail.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LawFailureKind {
    /// The law is measured at too few sizes: a polynomial of degree `d`
    /// needs `d + 3` of them, `d + 1` to determine it and two more to
    /// confirm it, and any other law at least one.
    TooFewSizes {
        /// The number of sizes the law has.
        sizes: u64,
        /// The number it needs.
        needed: u64,
    },
    /// A term of the law could not be measured.
    Unmeasured {
        /// The input whose term it was.
        input: Input,
        /// Why it could not.
        error: CostError,
    },
    /// The counts on one pattern are no polynomial of a degree up to
    /// [`MAXIMUM_DEGREE`](super::MAXIMUM_DEGREE).
    NotPolynomial {
        /// The pattern.
        pattern: Pattern,
        /// What the law counts.
        unit: Unit,
        /// The counts, size by size.
        counts: Vec<u64>,
    },
    /// The counts grow with another degree than the law says.
    Degree {
        /// The pattern.
        pattern: Pattern,
        /// What the law counts.
        unit: Unit,
        /// The degree of the law.
        expected: u32,
        /// The polynomial the counts are.
        found: Polynomial,
    },
    /// The leading coefficient lies outside the band of the law.
    Leading {
        /// The pattern.
        pattern: Pattern,
        /// What the law counts.
        unit: Unit,
        /// The band of the law.
        band: RangeInclusive<u64>,
        /// The polynomial the counts are.
        found: Polynomial,
    },
    /// An input costs less or more than the law allows at its size: less
    /// than the cheapest pattern or more than the dearest one of a
    /// [`Between`](super::Shape::Between) law, or outside the band of a
    /// [`Bounded`](super::Shape::Bounded) one.
    Outside {
        /// The input.
        input: Input,
        /// What the law counts.
        unit: Unit,
        /// Its count.
        count: u64,
        /// The least count the law allows at its size.
        lowest: u64,
        /// The greatest count the law allows at its size.
        highest: u64,
    },
    /// The machine shares what a [sharing pair](super::SharingPair) says it
    /// does not: the form written against the rule is no longer the dearer
    /// one by the gap the pair states. Every component written around the
    /// rule deserves another look.
    Shared {
        /// What the pair counts.
        unit: Unit,
        /// The count of the form that breaks the rule.
        unshared: u64,
        /// The count of the form that follows it.
        shared: u64,
        /// The least the first should take, in percent of the second.
        at_least_percent: u64,
    },
}

impl fmt::Display for LawFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "the law `{}` does not hold: ", self.law)?;
        match &self.kind {
            LawFailureKind::TooFewSizes { sizes, needed } => {
                write!(formatter, "it is measured at {sizes} size(s) and needs {needed}")
            }
            LawFailureKind::Unmeasured { input, error } => {
                write!(formatter, "at {} with k = {}, {error}", input.pattern, input.size)
            }
            LawFailureKind::NotPolynomial { pattern, unit, counts } => write!(
                formatter,
                "on {pattern} the {unit} {counts:?} are no polynomial in k of degree {} or less",
                super::MAXIMUM_DEGREE
            ),
            LawFailureKind::Degree { pattern, unit, expected, found } => write!(
                formatter,
                "on {pattern} the {unit} are {found}, of degree {}, not {expected}",
                found.degree()
            ),
            LawFailureKind::Leading { pattern, unit, band, found } => write!(
                formatter,
                "on {pattern} the {unit} are {found}, whose leading coefficient is not between \
                 {} and {}",
                band.start(),
                band.end()
            ),
            LawFailureKind::Outside { input, unit, count, lowest, highest } => write!(
                formatter,
                "on {} with k = {} the {unit} are {count}, outside {lowest} to {highest}",
                input.pattern, input.size
            ),
            LawFailureKind::Shared { unit, unshared, shared, at_least_percent } => write!(
                formatter,
                "the form against the rule takes {unshared} {unit}, less than \
                 {at_least_percent}% of the {shared} that the form following it takes: the \
                 machine shares more than it did, and the components written around the rule \
                 deserve another look"
            ),
        }
    }
}

impl std::error::Error for LawFailure {}
