//! The values of the `BitNet` group as terms: a ternary weight, a row of
//! them, a matrix with its scale, a vector of activations prepared for the
//! rows of a ternary matrix, and the weights of a part of a layer.

use lambda_reduce::Fuel;
use lambda_term::{TermId, TermStore};

use super::components::{TernaryRowProduct, ternary_sum};
use super::matrix::{TernaryMatrix, TernaryMatrixError, TernaryRow, Trit};
use super::weights::FeedForwardWeights;
use crate::encoding::list::write_list_of_terms;
use crate::encoding::pair::CONSTRUCTORS as PAIR;
use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::evaluation::{Component, Held, HeldName};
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

/// [`FeedForwardWeights`]: `λs. s gains gate up hidden_gains down`, the
/// gains [`List`]s of [`Float`]s and the matrices [`ScaledTernaryRows`].
pub struct FeedForwardParts<const P: usize, const W: usize>(());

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

impl<const P: usize, const W: usize> TermType for FeedForwardParts<P, W> {
    type Value = FeedForwardWeights<P, W>;

    fn signature() -> Signature {
        Signature::data(
            "FeedForwardParts",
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
        let rows: Vec<TermId> = (0..value.count())
            .map(|row| SignedTrits::encode(&value.row(row), store).term())
            .collect();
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

/// The one constructor of the parts of a feed-forward part, of five fields.
const FEED_FORWARD: Constructors<'static> = Constructors::new(&[5]);

/// A decoded part, held under the name of its role: what was decoded has
/// no name of its own.
fn decoded<T>(role: &str, value: T) -> Held<T> {
    Held::new(HeldName::new(role), value)
}

impl<const P: usize, const W: usize> Encoding for FeedForwardParts<P, W> {
    fn encode(value: &FeedForwardWeights<P, W>, store: &mut TermStore) -> Typed<Self> {
        let gains = |gains: &Held<Vec<_>>, store: &mut TermStore| {
            List::<Float<P, W>>::encode(gains.value(), store).term()
        };
        let matrix = |matrix: &Held<TernaryMatrix<P, W>>, store: &mut TermStore| {
            ScaledTernaryRows::<P, W>::encode(matrix.value(), store).term()
        };
        let fields = [
            gains(&value.gains, store),
            matrix(&value.gate, store),
            matrix(&value.up, store),
            gains(&value.hidden_gains, store),
            matrix(&value.down, store),
        ];
        Typed::assume(FEED_FORWARD.construct(0, &fields, store))
    }

    /// The parts are held under the names of their roles, `gate` and so
    /// on, as a term does not name them.
    fn decode(store: &TermStore, term: TermId) -> Result<FeedForwardWeights<P, W>, DecodeError> {
        let mut fields = Vec::new();
        FEED_FORWARD
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let step = |field: usize| DecodeStep::Field {
            constructor: "feed-forward part",
            position: u32::try_from(field).unwrap_or(u32::MAX),
        };
        let gains = |field: usize| {
            List::<Float<P, W>>::decode(store, fields[field])
                .map_err(|error| error.within(step(field)))
        };
        let matrix = |field: usize| {
            ScaledTernaryRows::<P, W>::decode(store, fields[field])
                .map_err(|error| error.within(step(field)))
        };
        Ok(FeedForwardWeights {
            gains: decoded("feed-forward gains", gains(0)?),
            gate: decoded("gate", matrix(1)?),
            up: decoded("up", matrix(2)?),
            hidden_gains: decoded("hidden gains", gains(3)?),
            down: decoded("down", matrix(4)?),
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
