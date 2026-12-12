//! Laws of growth: how a cost grows with the size of the input, asserted
//! in a form that no change to the machine's accounting should move.

use std::borrow::Cow;
use std::fmt;
use std::ops::RangeInclusive;

use lambda_reduce::{Fuel, MachineMetrics, MachineOptions};

use super::{Input, LawFailure, LawFailureKind, Pattern, Polynomial, Unit, Workload};
use crate::cost::{MeasureOptions, NormalOrder, measure_with};
use crate::library::Library;

/// A law of growth: on inputs of every size in a range and of the given
/// patterns, a count of the machine grows as the [`Shape`] says.
///
/// A law states a shape, not numbers: a degree and a band for the leading
/// coefficient, or an order between patterns. The exact numbers are
/// machine counts, which change when the machine does; they are the
/// [closed forms](super::ClosedForms), kept in a table that is regenerated
/// with a reason. A law is never adjusted to a change of the machine: if
/// one fails, the machine or the component got worse.
///
/// See the [module](super) for a declaration.
#[derive(Clone, Debug)]
pub struct Growth {
    /// What is measured, with `x` for the input: `binary_add x x`.
    pub name: Cow<'static, str>,
    /// The term for each input.
    pub workload: Workload,
    /// The patterns of the inputs the law holds on.
    pub patterns: Vec<Pattern>,
    /// The sizes it is measured at, consecutive so that their differences
    /// can be taken.
    pub sizes: RangeInclusive<u64>,
    /// What is counted: beta-steps for the work of a component, peak
    /// survivors for the memory it keeps.
    pub unit: Unit,
    /// The machine the law is measured on. A law of work runs on
    /// [`MachineOptions::DEFAULT`]. A law of memory needs a collection
    /// policy that collects at its sizes, because the default one collects
    /// nothing below a million objects.
    pub machine: MachineOptions,
    /// How the count grows.
    pub shape: Shape,
}

/// How the count of a [`Growth`] law grows with the size `k`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Shape {
    /// On every pattern, exactly a polynomial in `k` of this degree, whose
    /// leading coefficient lies in the band. An operation that is the same
    /// on every input of a size (addition walks every bit once) has the
    /// same polynomial on all patterns; one that is not (multiplication
    /// adds once per one bit) has a law per pattern.
    Polynomial {
        /// The degree.
        degree: u32,
        /// The least and the greatest leading coefficient, inclusive. A
        /// coefficient that is a fraction is compared exactly.
        leading: RangeInclusive<u64>,
    },
    /// On every pattern and at every size, a count no less than on
    /// `lowest` and no more than on `highest`: what a law on random
    /// inputs, whose costs are no polynomial, can say.
    Between {
        /// The pattern that costs least.
        lowest: Pattern,
        /// The pattern that costs most.
        highest: Pattern,
    },
    /// On every pattern and at every size `k`, at least `low · k^degree`
    /// and at most `high · k^degree`, for the band `low..=high`: what can
    /// be said of a cost that grows like a polynomial without being one,
    /// such as Euclid's algorithm on consecutive Fibonacci numbers, or the
    /// memory a machine sees only when it collects. Lower terms count
    /// against the band at small sizes, so such a law starts at a size
    /// where the leading term dominates.
    Bounded {
        /// The degree.
        degree: u32,
        /// The least and the greatest multiple of `k^degree`, inclusive.
        leading: RangeInclusive<u64>,
    },
}

/// States the law in words, as `lambda library laws` lists it:
///
/// ```
/// use lambda_library::cost::law::{Pattern, Shape};
///
/// let linear = Shape::Polynomial { degree: 1, leading: 12..=20 };
/// assert_eq!(linear.to_string(), "polynomial of degree 1, leading coefficient 12 to 20");
/// let between = Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones };
/// assert_eq!(between.to_string(), "between power(k) and ones(k)");
/// let bounded = Shape::Bounded { degree: 2, leading: 10..=30 };
/// assert_eq!(bounded.to_string(), "between 10k^2 and 30k^2");
/// ```
impl fmt::Display for Shape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Polynomial { degree, leading } => {
                write!(formatter, "polynomial of degree {degree}, leading coefficient ")?;
                let (least, greatest) = (leading.start(), leading.end());
                match least == greatest {
                    true => write!(formatter, "{least}"),
                    false => write!(formatter, "{least} to {greatest}"),
                }
            }
            Self::Between { lowest, highest } => {
                write!(formatter, "between {lowest} and {highest}")
            }
            Self::Bounded { degree, leading } => {
                let power = match degree {
                    0 => String::new(),
                    1 => "k".to_owned(),
                    _ => format!("k^{degree}"),
                };
                let (least, greatest) = (leading.start(), leading.end());
                write!(formatter, "between {least}{power} and {greatest}{power}")
            }
        }
    }
}

/// What a law's term cost at every size, on one pattern.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Series {
    /// The pattern.
    pub pattern: Pattern,
    /// The first size; the others follow one by one.
    pub first: u64,
    /// What the machine did, size by size.
    pub costs: Vec<MachineMetrics>,
}

impl Series {
    /// The counts in `unit`, size by size.
    #[must_use]
    pub fn counts(&self, unit: Unit) -> Vec<u64> {
        self.costs.iter().map(|cost| unit.count(cost)).collect()
    }
}

impl Growth {
    /// Measures the law on its machine and checks it. Each term may take up
    /// to `fuel` beta-steps. `library` is the one the workload builds its
    /// terms in.
    ///
    /// # Errors
    ///
    /// Fails if a term cannot be measured, if the law has too few sizes for
    /// its degree, and with the first pattern on which the shape does not
    /// hold.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<(), LawFailure> {
        let fail = |kind| LawFailure { law: self.name.to_string(), kind };
        let sizes = match self.sizes.is_empty() {
            true => 0,
            false => (self.sizes.end() - self.sizes.start()).saturating_add(1),
        };
        let needed = match self.shape {
            Shape::Polynomial { degree, .. } => u64::from(degree) + 3,
            Shape::Between { .. } | Shape::Bounded { .. } => 1,
        };
        if sizes < needed {
            return Err(fail(LawFailureKind::TooFewSizes { sizes, needed }));
        }
        let unit = self.unit;
        match &self.shape {
            Shape::Polynomial { degree, leading } => {
                for series in self.measure(library, fuel)? {
                    let pattern = series.pattern;
                    let counts = series.counts(unit);
                    let Some(found) = Polynomial::fit(series.first, &counts) else {
                        return Err(fail(LawFailureKind::NotPolynomial { pattern, unit, counts }));
                    };
                    if found.degree() != *degree {
                        let expected = *degree;
                        return Err(fail(LawFailureKind::Degree {
                            pattern,
                            unit,
                            expected,
                            found,
                        }));
                    }
                    if !found.leading_within(leading) {
                        let band = leading.clone();
                        return Err(fail(LawFailureKind::Leading { pattern, unit, band, found }));
                    }
                }
                Ok(())
            }
            Shape::Between { lowest, highest } => {
                let bound = |pattern: Pattern, library: &mut Library| {
                    self.series(library, pattern, fuel).map(|series| series.counts(unit))
                };
                let lower = bound(*lowest, library)?;
                let upper = bound(*highest, library)?;
                let bounds = |offset: usize, _| (lower[offset], upper[offset]);
                self.check_within(library, fuel, bounds)
            }
            Shape::Bounded { degree, leading } => {
                let bounds = |_, size: u64| {
                    let scaled = |multiple: u64| {
                        let power = u128::from(size).saturating_pow(*degree);
                        u64::try_from(u128::from(multiple).saturating_mul(power))
                            .unwrap_or(u64::MAX)
                    };
                    (scaled(*leading.start()), scaled(*leading.end()))
                };
                self.check_within(library, fuel, bounds)
            }
        }
    }

    /// Checks that every pattern costs, at every size, between the bounds
    /// that `bounds` gives for the offset of the size from the first and
    /// for the size.
    fn check_within(
        &self,
        library: &mut Library,
        fuel: Fuel,
        bounds: impl Fn(usize, u64) -> (u64, u64),
    ) -> Result<(), LawFailure> {
        let unit = self.unit;
        for series in self.measure(library, fuel)? {
            for (offset, &count) in series.counts(unit).iter().enumerate() {
                let size = series.first + offset as u64;
                let (lowest, highest) = bounds(offset, size);
                if !(lowest..=highest).contains(&count) {
                    let input = Input { size, pattern: series.pattern };
                    return Err(LawFailure {
                        law: self.name.to_string(),
                        kind: LawFailureKind::Outside { input, unit, count, lowest, highest },
                    });
                }
            }
        }
        Ok(())
    }

    /// What the law's terms cost on its machine, pattern by pattern, in
    /// every unit.
    ///
    /// # Errors
    ///
    /// Fails if a term cannot be measured.
    pub fn measure(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Series>, LawFailure> {
        self.patterns.iter().map(|&pattern| self.series(library, pattern, fuel)).collect()
    }

    /// The costs on one pattern.
    fn series(
        &self,
        library: &mut Library,
        pattern: Pattern,
        fuel: Fuel,
    ) -> Result<Series, LawFailure> {
        let options = MeasureOptions { machine: self.machine, normal_order: NormalOrder::Skipped };
        let mut costs = Vec::new();
        for size in self.sizes.clone() {
            let input = Input { size, pattern };
            let term = self.workload.term(library, input);
            let measured =
                measure_with(library.store(), term, fuel, options).map_err(|error| LawFailure {
                    law: self.name.to_string(),
                    kind: LawFailureKind::Unmeasured { input, error },
                })?;
            costs.push(measured.machine);
        }
        Ok(Series { pattern, first: *self.sizes.start(), costs })
    }
}
