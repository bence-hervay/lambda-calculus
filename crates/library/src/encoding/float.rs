//! Floating-point numbers and their formats, and their samples.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep, Found};
use super::scott::Constructors;
use crate::number::{FloatDefect, FloatParts, Floating, Natural};
use crate::reference::{Sampled, Specified};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Float, FloatFormat, TermType, Typed};

/// Zero and an infinity have a field, the sign; a finite number has three,
/// the sign, the exponent and the significand; the NaN has none.
pub(crate) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[1, 3, 1, 0]);

pub(crate) const ZERO: u32 = 0;
pub(crate) const FINITE: u32 = 1;
pub(crate) const INFINITE: u32 = 2;
pub(crate) const NOT_A_NUMBER: u32 = 3;

/// What the fields of a finite number are called in a decoding error.
const FINITE_NUMBER: &str = "finite number";

/// A float is written by its [`FloatParts`]: `λz f i n. z s` for a zero,
/// `λz f i n. f s e m` for a finite number, `λz f i n. i s` for an infinity
/// and `λz f i n. n` for the NaN, with a [`Boolean`] sign, true for a
/// negative number, and [`Binary`] numerals for the exponent and the
/// significand. Decoding refuses fields that break the rules of the
/// format ([`Found::Float`]).
impl<const P: usize, const W: usize> Encoding for Float<P, W> {
    fn encode(value: &Floating<P, W>, store: &mut TermStore) -> Typed<Self> {
        let sign = |negative: bool, store: &mut TermStore| Boolean::encode(&negative, store);
        let term = match value.parts() {
            FloatParts::Zero { negative } => {
                let sign = sign(negative, store).term();
                CONSTRUCTORS.construct(ZERO, &[sign], store)
            }
            FloatParts::Finite { negative, exponent, significand } => {
                finite(negative, &Natural::from(exponent), &Natural::from(significand), store)
            }
            FloatParts::Infinite { negative } => {
                let sign = sign(negative, store).term();
                CONSTRUCTORS.construct(INFINITE, &[sign], store)
            }
            FloatParts::NotANumber => CONSTRUCTORS.construct(NOT_A_NUMBER, &[], store),
        };
        Typed::assume(term)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Floating<P, W>, DecodeError> {
        let mut fields = Vec::new();
        let alternative = CONSTRUCTORS
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let field = |constructor, position| DecodeStep::Field { constructor, position };
        let sign = |constructor| {
            Boolean::decode(store, fields[0]).map_err(|error| error.within(field(constructor, 0)))
        };
        let parts = match alternative {
            ZERO => FloatParts::Zero { negative: sign("zero")? },
            FINITE => {
                let natural = |position: u32| {
                    Binary::decode(store, fields[position as usize])
                        .map_err(|error| error.within(field(FINITE_NUMBER, position)))
                };
                let exponent = natural(1)?;
                let significand = natural(2)?;
                let defect =
                    |defect| DecodeError::new(Self::signature(), Found::Float(defect), term);
                let exponent = u64::try_from(&exponent).map_err(|_| {
                    defect(FloatDefect::ExponentTooLarge {
                        exponent: u64::MAX,
                        largest: Floating::<P, W>::LARGEST_EXPONENT,
                    })
                })?;
                let significand = u64::try_from(&significand).map_err(|_| {
                    defect(FloatDefect::SignificandTooWide {
                        bits: significand.bit_length(),
                        precision: u64::from(Floating::<P, W>::PRECISION),
                    })
                })?;
                let negative = sign(FINITE_NUMBER)?;
                let parts = FloatParts::Finite { negative, exponent, significand };
                return Floating::from_parts(parts).map_err(defect);
            }
            INFINITE => FloatParts::Infinite { negative: sign("infinity")? },
            _ => FloatParts::NotANumber,
        };
        Floating::from_parts(parts)
            .map_err(|defect| DecodeError::new(Self::signature(), Found::Float(defect), term))
    }
}

/// A format is `λk. k p w`, its precision and exponent width as
/// [`Church`] numerals. A term of another format is refused
/// ([`FloatDefect::OtherFormat`]).
impl<const P: usize, const W: usize> Encoding for FloatFormat<P, W> {
    fn encode((): &(), store: &mut TermStore) -> Typed<Self> {
        Typed::assume(format(P as u64, W as u64, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<(), DecodeError> {
        let mut fields = Vec::new();
        FORMAT
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let parameter = |position: u32| {
            Church::decode(store, fields[position as usize]).map_err(|error| {
                error.within(DecodeStep::Field { constructor: "format", position })
            })
        };
        let (precision, exponent_width) = (parameter(0)?, parameter(1)?);
        if (precision, exponent_width) == (P as u64, W as u64) {
            Ok(())
        } else {
            let defect = FloatDefect::OtherFormat { precision, exponent_width };
            Err(DecodeError::new(Self::signature(), Found::Float(defect), term))
        }
    }
}

/// A format has one constructor with two fields.
const FORMAT: Constructors<'static> = Constructors::new(&[2]);

impl<const P: usize, const W: usize> Sampled for Float<P, W> {
    /// Both zeros, the smallest subnormal, the smallest normal number, one,
    /// −1.5, the largest finite number, −∞ and the NaN: few, as a function
    /// of two floats is tried on every pair, and each a kind of number that
    /// the operations treat apart.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        // One has the exponent of the middle of the range.
        let minus_one_and_a_half = Floating::from_parts(FloatParts::Finite {
            negative: true,
            exponent: Floating::<P, W>::LARGEST_EXPONENT / 2,
            significand: 3 << (P - 2),
        })
        .unwrap_or(Floating::NAN);
        [
            Floating::ZERO,
            Floating::NEGATIVE_ZERO,
            Floating::MIN_SUBNORMAL,
            Floating::MIN_POSITIVE,
            Floating::ONE,
            minus_one_and_a_half,
            Floating::MAX,
            Floating::NEGATIVE_INFINITY,
            Floating::NAN,
        ]
        .into_iter()
        .map(|value| Specified::value(value, store))
        .collect()
    }
}

impl<const P: usize, const W: usize> Sampled for FloatFormat<P, W> {
    /// The one format.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        vec![Specified::value((), store)]
    }
}

/// The format of precision `precision` and exponent width
/// `exponent_width`, which need not be those of a type: a law measures
/// formats of every precision.
pub(crate) fn format(precision: u64, exponent_width: u64, store: &mut TermStore) -> TermId {
    let precision = Church::encode(&precision, store).term();
    let exponent_width = Church::encode(&exponent_width, store).term();
    FORMAT.construct(0, &[precision, exponent_width], store)
}

/// The finite number of these fields, in a format the caller has made
/// them valid for.
pub(crate) fn finite(
    negative: bool,
    exponent: &Natural,
    significand: &Natural,
    store: &mut TermStore,
) -> TermId {
    let fields = [
        Boolean::encode(&negative, store).term(),
        Binary::encode(exponent, store).term(),
        Binary::encode(significand, store).term(),
    ];
    CONSTRUCTORS.construct(FINITE, &fields, store)
}
