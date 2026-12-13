//! The values of the `BitNet` group as terms: a ternary weight, a row of
//! them, a matrix with its scale, and a vector of activations prepared for
//! the rows of a ternary matrix.

use lambda_reduce::Fuel;
use lambda_term::{TermId, TermStore};

use super::components::{TernaryRowProduct, ternary_sum};
use super::matrix::{TernaryMatrix, TernaryMatrixError, TernaryRow, Trit};
use crate::encoding::list::write_list_of_terms;
use crate::encoding::pair::CONSTRUCTORS as PAIR;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::evaluation::Component;
use crate::library::Library;
use crate::number::Integer;
use crate::reference::native::binary;
use crate::reference::{CheckOptions, Checkable, Disagreement, Specified};
use crate::typed::{
    Float, Function2, List, Pair, Signature, SignatureArgument, Signed, TermType, Typed,
};

/// A [`Trit`]: the [`Signed`] integer −1, 0 or 1.
pub struct SignedTrit(());

/// A [`TernaryRow`]: the [`List`] of its [`SignedTrit`]s, which is also the
/// list of [`Signed`] integers of its weights.
pub struct SignedTrits(());

/// A [`TernaryMatrix`]: the [`Pair`] of its scale, a [`Float`], and its
/// rows, a [`List`] of [`SignedTrits`].
pub struct ScaledTernaryRows<const P: usize, const W: usize>(());

/// A vector of integers prepared once for every row of a ternary matrix
/// that reads it: `model_bitnet_prepare_ternary` of the vector. Its term
/// is made of functions and has no canonical form, so it is checked by
/// what the rows read of it ([`Checkable`]).
pub struct PreparedActivations(());

impl TermType for SignedTrit {
    type Value = Trit;

    fn signature() -> Signature {
        Signature::named("SignedTrit")
    }
}

impl TermType for SignedTrits {
    type Value = TernaryRow;

    fn signature() -> Signature {
        Signature::named("SignedTrits")
    }
}

impl<const P: usize, const W: usize> TermType for ScaledTernaryRows<P, W> {
    type Value = TernaryMatrix<P, W>;

    fn signature() -> Signature {
        Signature::data(
            "ScaledTernaryRows",
            [SignatureArgument::Size(P as u64), SignatureArgument::Size(W as u64)],
        )
    }
}

impl TermType for PreparedActivations {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("PreparedActivations")
    }
}

impl Encoding for SignedTrit {
    fn encode(value: &Trit, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(Signed::encode(&Integer::from(i64::from(value.value())), store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Trit, DecodeError> {
        let integer = Signed::decode(store, term)
            .map_err(|error| DecodeError { expected: Self::signature(), ..error })?;
        i64::try_from(&integer)
            .ok()
            .and_then(Trit::from_value)
            .ok_or_else(|| DecodeError::new(Self::signature(), Found::Body, term))
    }
}

impl Encoding for SignedTrits {
    fn encode(value: &TernaryRow, store: &mut TermStore) -> Typed<Self> {
        let [negative, zero, positive] =
            Trit::ALL.map(|trit| SignedTrit::encode(&trit, store).term());
        let trits: Vec<TermId> = value
            .iter()
            .map(|trit| match trit {
                Trit::Negative => negative,
                Trit::Zero => zero,
                Trit::Positive => positive,
            })
            .collect();
        Typed::assume(write_list_of_terms(&trits, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<TernaryRow, DecodeError> {
        let trits = List::<SignedTrit>::decode(store, term).map_err(|error| {
            if error.path.is_empty() {
                DecodeError { expected: Self::signature(), ..error }
            } else {
                error
            }
        })?;
        Ok(trits.into_iter().collect())
    }
}

impl<const P: usize, const W: usize> Encoding for ScaledTernaryRows<P, W> {
    fn encode(value: &TernaryMatrix<P, W>, store: &mut TermStore) -> Typed<Self> {
        use crate::evaluation::Rows;
        let scale = Float::<P, W>::encode(value.scale(), store).term();
        let rows: Vec<TermId> =
            value.rows().iter().map(|row| SignedTrits::encode(row, store).term()).collect();
        let rows = write_list_of_terms(&rows, store);
        Typed::assume(PAIR.construct(0, &[scale, rows], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<TernaryMatrix<P, W>, DecodeError> {
        let (scale, rows) =
            Pair::<Float<P, W>, List<SignedTrits>>::decode(store, term).map_err(|error| {
                if error.path.is_empty() {
                    DecodeError { expected: Self::signature(), ..error }
                } else {
                    error
                }
            })?;
        TernaryMatrix::new(rows, scale).map_err(|error| {
            let found = match error {
                TernaryMatrixError::NoRows => Found::Length { expected: 1, found: 0 },
                TernaryMatrixError::Ragged { length, columns, .. } => {
                    Found::Length { expected: columns as u64, found: length as u64 }
                }
            };
            DecodeError::new(Self::signature(), found, term)
        })
    }
}

/// Looks at what the rows of a ternary matrix read of a prepared vector:
/// the row with a single `1` at each position, which reads that
/// activation, and the row of `−1` everywhere, which reads their negated
/// sum, each through the group's row product.
impl Checkable for PreparedActivations {
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        let row = library
            .typed::<Function2<Self, SignedTrits, Signed>>(TernaryRowProduct::NAME)
            .expect("the group's row product is defined wherever its preparation is");
        let row = Specified::new(
            row,
            binary(|activations: Vec<Integer>, row: TernaryRow| ternary_sum(&activations, &row)),
        );
        let length = specified.reference().map_or(0, Vec::len);
        let unit = |position: usize| -> TernaryRow {
            (0..length)
                .map(|column| if column == position { Trit::Positive } else { Trit::Zero })
                .collect()
        };
        let mut rows: Vec<TernaryRow> = (0..length).map(unit).collect();
        rows.push((0..length).map(|_| Trit::Negative).collect());
        let mut evaluations = 0;
        for weights in rows {
            let store = library.store_mut();
            let observed = row.apply(specified, store).apply_to(weights, store);
            evaluations += Signed::check_with(&observed, library, fuel, options)?;
        }
        Ok(evaluations)
    }
}
