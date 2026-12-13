//! The values of the Llama group as terms: a row's multiplier, a matrix
//! rescaled row by row, places to shift by, the bits after a point, the
//! tables of powers and of the gate function, and the embedding.

use lambda_term::{TermId, TermStore};

use super::embedding::EmbeddingTable;
use super::tables::{GateTable, PowerTable};
use super::weights::{Multiplier, WeightMatrix};
use super::widths::{Fraction, Places};
use crate::TaggedRows;
use crate::encoding::list::write_list_of_terms;
use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::number::{Integer, Natural};
use crate::reference::{Sampled, Specified};
use crate::typed::number::Binary;
use crate::typed::{Church, List, Pair, Signature, Signed, TermType, Typed};

/// A row's [`Multiplier`]: the [`Pair`] of the factor, a [`Binary`]
/// numeral, and the shift, a [`Church`] numeral.
pub struct Rescaling(());

/// A [`WeightMatrix`]: the [`Pair`] of its rows, a [`List`] of lists of
/// [`Signed`] weights, and their [`Rescaling`]s, one a row.
pub struct RescaledRows(());

/// [`Places`] to shift by: `λleft right. right c` to shift right by the
/// [`Church`] numeral `c`, rounding, and `λleft right. left c` to shift
/// left by it.
pub struct PlacesNumeral(());

/// A [`Fraction`], the bits after the point of a quantity: the [`Church`]
/// numeral of its count.
pub struct FractionNumeral(());

/// A [`PowerTable`]: the [`List`] of its entries, [`Binary`] numerals.
pub struct Powers(());

/// A [`GateTable`]: the [`Pair`] of its limit, a [`Signed`] integer, and
/// the [`List`] of its entries from the gate `−limit` up.
pub struct Gates(());

/// An [`EmbeddingTable`]: the [`List`] of its rows, each a [`List`] of
/// [`Signed`] integers, the term and the type of a `List<List<Signed>>`
/// of the same rows, built a row at a time.
pub struct EmbeddingRows(());

impl TermType for Rescaling {
    type Value = Multiplier;

    fn signature() -> Signature {
        Signature::named("Rescaling")
    }
}

impl TermType for RescaledRows {
    type Value = WeightMatrix;

    fn signature() -> Signature {
        Signature::named("RescaledRows")
    }
}

impl TermType for PlacesNumeral {
    type Value = Places;

    fn signature() -> Signature {
        Signature::named("Places")
    }
}

impl TermType for FractionNumeral {
    type Value = Fraction;

    fn signature() -> Signature {
        Signature::named("Fraction")
    }
}

impl TermType for Powers {
    type Value = PowerTable;

    fn signature() -> Signature {
        Signature::named("Powers")
    }
}

impl TermType for Gates {
    type Value = GateTable;

    fn signature() -> Signature {
        Signature::named("Gates")
    }
}

impl TermType for EmbeddingRows {
    type Value = EmbeddingTable;

    fn signature() -> Signature {
        <List<List<Signed>>>::signature()
    }
}

/// The term of a value, and a value from a term, through another type's
/// encoding.
fn through<T: Encoding>(value: &T::Value, store: &mut TermStore) -> TermId {
    T::encode(value, store).term()
}

/// A decoding error of `term` as an `A`.
fn wrong<A: TermType>(found: Found, term: TermId) -> DecodeError {
    DecodeError::new(A::signature(), found, term)
}

/// The same error, as an `A`.
fn as_one<A: TermType>(error: DecodeError) -> DecodeError {
    DecodeError { expected: A::signature(), ..error }
}

impl Encoding for Rescaling {
    fn encode(value: &Multiplier, store: &mut TermStore) -> Typed<Self> {
        let pair = (value.multiplier.clone(), value.shift);
        Typed::assume(through::<Pair<Binary, Church>>(&pair, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Multiplier, DecodeError> {
        let (multiplier, shift) =
            <Pair<Binary, Church>>::decode(store, term).map_err(as_one::<Self>)?;
        Ok(Multiplier { multiplier, shift })
    }
}

/// The rows and the rescalings of a matrix.
type Parts = Pair<TaggedRows, List<Rescaling>>;

impl Encoding for RescaledRows {
    fn encode(value: &WeightMatrix, store: &mut TermStore) -> Typed<Self> {
        let parts = (value.formed().clone(), value.multipliers().to_vec());
        Typed::assume(through::<Parts>(&parts, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<WeightMatrix, DecodeError> {
        let (matrix, multipliers) = Parts::decode(store, term).map_err(as_one::<Self>)?;
        let (count, rescalings) = (matrix.rows().len() as u64, multipliers.len() as u64);
        WeightMatrix::with_form(matrix, multipliers)
            .map_err(|_| wrong::<Self>(Found::Length { expected: count, found: rescalings }, term))
    }
}

impl Encoding for EmbeddingRows {
    fn encode(value: &EmbeddingTable, store: &mut TermStore) -> Typed<Self> {
        let rows: Vec<TermId> = (0..value.len())
            .map(|row| <List<Signed>>::encode(&value.row(row), store).term())
            .collect();
        Typed::assume(write_list_of_terms(&rows, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<EmbeddingTable, DecodeError> {
        let rows = <List<List<Signed>>>::decode(store, term).map_err(as_one::<Self>)?;
        Ok(EmbeddingTable::new(&rows))
    }
}

/// Shifting left has the first constructor, shifting right the second.
const PLACES: Constructors<'static> = Constructors::new(&[1, 1]);
const LEFT: u32 = 0;
const RIGHT: u32 = 1;

impl Encoding for PlacesNumeral {
    fn encode(value: &Places, store: &mut TermStore) -> Typed<Self> {
        let count = Church::encode(&value.0.unsigned_abs(), store).term();
        let side = if value.0 < 0 { LEFT } else { RIGHT };
        Typed::assume(PLACES.construct(side, &[count], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Places, DecodeError> {
        let mut fields = Vec::new();
        let side =
            PLACES.inspect(store, term, &mut fields).map_err(|found| wrong::<Self>(found, term))?;
        let [count] = fields[..] else {
            unreachable!("inspection checked the constructor against its field count");
        };
        let count = Church::decode(store, count).map_err(as_one::<Self>)?;
        let width =
            Found::Width { expected: 63, found: u64::from(u64::BITS - count.leading_zeros()) };
        let magnitude = i64::try_from(count).map_err(|_| wrong::<Self>(width, term))?;
        Ok(Places(if side == LEFT { -magnitude } else { magnitude }))
    }
}

impl Encoding for FractionNumeral {
    fn encode(value: &Fraction, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(through::<Church>(&u64::from(value.0), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Fraction, DecodeError> {
        let count = Church::decode(store, term).map_err(as_one::<Self>)?;
        let width =
            Found::Width { expected: 32, found: u64::from(u64::BITS - count.leading_zeros()) };
        u32::try_from(count).map(Fraction).map_err(|_| wrong::<Self>(width, term))
    }
}

impl Encoding for Powers {
    fn encode(value: &PowerTable, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(through::<List<Binary>>(&value.entries().to_vec(), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<PowerTable, DecodeError> {
        let entries = <List<Binary>>::decode(store, term).map_err(as_one::<Self>)?;
        Ok(PowerTable::of(entries))
    }
}

impl Encoding for Gates {
    fn encode(value: &GateTable, store: &mut TermStore) -> Typed<Self> {
        let pair = (Integer::from(value.limit()), value.entries().to_vec());
        Typed::assume(through::<Pair<Signed, List<Signed>>>(&pair, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<GateTable, DecodeError> {
        let (limit, entries) =
            <Pair<Signed, List<Signed>>>::decode(store, term).map_err(as_one::<Self>)?;
        let length = entries.len() as u64;
        let limit = i64::try_from(&limit).ok();
        let expected = limit.map_or(0, |limit| limit.unsigned_abs().saturating_mul(2));
        limit
            .and_then(|limit| GateTable::of(limit, entries))
            .ok_or_else(|| wrong::<Self>(Found::Length { expected, found: length }, term))
    }
}

/// A rescaling of nothing, one that keeps a product, and ones that round.
impl Sampled for Rescaling {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [(0, 0), (1, 0), (3, 1), (5, 2), (181, 7)]
            .map(|(multiplier, shift)| {
                Specified::value(Multiplier { multiplier: Natural::from(multiplier), shift }, store)
            })
            .into()
    }
}

/// Shifts both ways, and none.
impl Sampled for PlacesNumeral {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 3, -2].map(|places| Specified::value(Places(places), store)).into()
    }
}

/// No bits after the point, a few, and as many as a reciprocal has.
impl Sampled for FractionNumeral {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 3, 10].map(|fraction| Specified::value(Fraction(fraction), store)).into()
    }
}

/// Small tables, which a few samples of distances run past.
impl Sampled for Powers {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [(0, 3), (1, 2)]
            .map(|(exponent, power)| {
                Specified::value(PowerTable::new(Fraction(exponent), Fraction(power)), store)
            })
            .into()
    }
}

/// The tables of gates with no bits and with one bit after the point.
impl Sampled for Gates {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1].map(|gate| Specified::value(GateTable::new(Fraction(gate)), store)).into()
    }
}
