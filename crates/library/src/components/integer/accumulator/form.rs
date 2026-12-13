//! The forms of the product of a matrix with a vector, the names of their
//! pieces, and a matrix held in a form.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

use lambda_term::option::named_option;
use lambda_term::{TermId, TermStore};

use crate::encoding::list::write_list_of_terms;
use crate::encoding::lookup::{maximum_weight, write_one_weight, write_row_of_weights};
use crate::encoding::ternary::{write_one_trit, write_row_of_trits};
use crate::encoding::{DecodeError, Encoding, pair};
use crate::evaluation::Rows;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::typed::{
    FormedRow, FormedRows, FormedWeight, List, LookupRow, MadeRow, Signed, TernaryRow, Typed,
};

use super::weights::WeightRow;

/// A form of the product of a matrix with a vector. Each has the same three
/// pieces: a preparation of the vector, a row that runs on a prepared
/// vector, and the whole product, which is exactly the two composed,
///
/// ```text
/// λm. (λrows v. (λp. map (λr. r p) rows) (prepare v)) (map row m)
/// ```
///
/// so that the rows are compiled once for every vector, the vector is
/// prepared once for every row, and a run that reduces the pieces one at a
/// time reduces the term itself. A prepared vector has a type of its own in
/// each form ([`PreparedVector`](crate::PreparedVector),
/// [`TabledVector`](crate::TabledVector),
/// [`DigitVector`](crate::DigitVector),
/// [`MultiplierVector`](crate::MultiplierVector),
/// [`LookupVector`](crate::LookupVector) and
/// [`TernaryVector`](crate::TernaryVector)), but for the plain form,
/// which prepares nothing and runs on the vector as it is: the row of one
/// form does not run on another's preparation. Which form suits which matrix is told
/// in the [module](super).
///
/// A matrix is held in a form as a [`FormedMatrix`]: the form travels with
/// the weights, chosen when they are encoded, and
/// [`apply`](super::Accumulators::apply) is the product of a matrix in any
/// form with a vector, so that what applies a matrix never names its form.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProductForm {
    /// Every weight multiplied with its activation as integers, on the
    /// vector as it is: for a matrix of a few rows, too few to pay for
    /// preparing the vector.
    Plain,
    /// Every weight compiled into the additions of the multiples of its
    /// activation that its digits in base four ask for.
    Rows,
    /// Every activation with a table of its multiples by the magnitudes
    /// below 256, and a weight one addition of its entry.
    Tabled,
    /// Every activation with a table of its multiples by the magnitudes
    /// 0 to 32, and a weight two signed digits of six bits.
    Digits,
    /// Every activation made a multiplier, which reads the weight it meets
    /// by its digits: for a matrix of computed numbers, whose entries are
    /// used once each.
    Multipliers,
    /// Every activation with a table of its multiples by the magnitudes
    /// below 64, and every weight written natively as the paths of its two
    /// signed digits of six bits into it ([`LookupRow`](crate::LookupRow)): a row is nothing
    /// to compile, and a weight is two additions of entries.
    Lookup,
    /// The [lookup](Self::Lookup) form's tables, and every weight written
    /// natively as the paths of its three signed digits of six bits into
    /// them: for weights past twelve bits, the third digit one more
    /// addition of an entry, and nothing when it is zero.
    LookupWide,
    /// Every block of four activations with a table of its sums with the
    /// signs of a pattern, and every block of four ternary weights written
    /// natively as the path of its pattern into it
    /// ([`TernaryRow`](crate::TernaryRow)): for a matrix of weights −1, 0
    /// and 1, a row is nothing to compile, and a block of four weights is
    /// one addition of an entry.
    Ternary,
}

named_option! {
    ProductForm: "form of product" {
        Plain => "plain",
        Rows => "rows",
        Tabled => "tabled",
        Digits => "digits",
        Multipliers => "multipliers",
        Lookup => "lookup",
        LookupWide => "lookup-wide",
        Ternary => "ternary",
    }
}

impl ProductForm {
    /// The name of the component that prepares a vector.
    #[must_use]
    pub const fn preparation(self) -> &'static str {
        match self {
            Self::Plain => "accumulator_plain_vector",
            Self::Rows => "accumulator_prepared_vector",
            Self::Tabled => "accumulator_tabled_vector",
            Self::Digits => "accumulator_digit_vector",
            Self::Multipliers => "accumulator_multiplier_vector",
            Self::Lookup | Self::LookupWide => "accumulator_lookup_vector",
            Self::Ternary => "accumulator_ternary_four_vector",
        }
    }

    /// The name of the component that compiles a row and runs it on a
    /// prepared vector.
    #[must_use]
    pub const fn row(self) -> &'static str {
        match self {
            Self::Plain => "accumulator_plain_row",
            Self::Rows => "accumulator_row",
            Self::Tabled => "accumulator_tabled_row",
            Self::Digits => "accumulator_digit_row",
            Self::Multipliers => "accumulator_multiplier_row",
            Self::Lookup => "accumulator_lookup_row",
            Self::LookupWide => "accumulator_lookup_wide_row",
            Self::Ternary => "accumulator_ternary_row",
        }
    }

    /// The largest magnitude of a weight the form holds, if there is one:
    /// the forms that compile their rows hold every weight.
    #[must_use]
    pub fn maximum_weight(self) -> Option<Natural> {
        match self {
            Self::Plain | Self::Rows | Self::Tabled | Self::Digits | Self::Multipliers => None,
            Self::Lookup => {
                Some(Natural::from(maximum_weight::<LOOKUP_DEPTH, LOOKUP_DIGITS>().unsigned_abs()))
            }
            Self::LookupWide => Some(Natural::from(
                maximum_weight::<LOOKUP_DEPTH, WIDE_LOOKUP_DIGITS>().unsigned_abs(),
            )),
            Self::Ternary => Some(Natural::from(1_u64)),
        }
    }

    /// A weight in the form's own encoding, written natively: what a row
    /// in that encoding is built over ([`row_of_weights`](Self::row_of_weights)).
    /// For the forms that compile their rows it is the [`Signed`]
    /// integer; for [`Lookup`](Self::Lookup), the paths of its two digits,
    /// and for [`LookupWide`](Self::LookupWide) of its three; for
    /// [`Ternary`](Self::Ternary), its choice of a level of a table,
    /// `λc0 c1 c2. cj` for −1, 0 and 1.
    ///
    /// A store that keeps the term of every distinct weight, the alphabet
    /// of the weights (4,095 paths and zero, of either sign, at twelve
    /// bits), builds every further row on top of it: a row of `n` weights
    /// adds `n + 2` nodes in the lookup forms, its spine, and at most `4n`
    /// in the forms of lists, a cell a weight, whatever the rows before it.
    /// The ternary form writes a row by blocks of four, and a block, like
    /// every term, is stored once: a store that holds the 81 blocks and
    /// the end of a row holds the alphabet of its rows, and a row of `n`
    /// weights adds `⌈n/4⌉ + 2` nodes on top of it, its spine.
    ///
    /// # Panics
    ///
    /// Panics if the weight is wider than the form's
    /// [maximum](Self::maximum_weight), which [`FormedMatrix::new`] tells
    /// as an error.
    #[must_use]
    pub fn encode_weight(self, weight: &Integer, store: &mut TermStore) -> Typed<FormedWeight> {
        match self {
            Self::Plain | Self::Rows | Self::Tabled | Self::Digits | Self::Multipliers => {
                Typed::assume(Signed::encode(weight, store).term())
            }
            Self::Lookup => {
                Typed::assume(write_one_weight::<LOOKUP_DEPTH, LOOKUP_DIGITS>(weight, store))
            }
            Self::LookupWide => {
                Typed::assume(write_one_weight::<LOOKUP_DEPTH, WIDE_LOOKUP_DIGITS>(weight, store))
            }
            Self::Ternary => Typed::assume(write_one_trit::<TERNARY_BLOCK>(weight, store)),
        }
    }

    /// The row of `weights`, each in the form's own encoding
    /// ([`encode_weight`](Self::encode_weight)), in that encoding: what the
    /// form's [row](Self::row) takes.
    ///
    /// # Panics
    ///
    /// Panics if a weight was encoded by a form whose weights are not
    /// this one's: a ternary row is built of the choices of its weights.
    #[must_use]
    pub fn row_of_weights(
        self,
        weights: &[Typed<FormedWeight>],
        store: &mut TermStore,
    ) -> Typed<FormedRow> {
        let terms: Vec<TermId> = weights.iter().map(|weight| weight.term()).collect();
        match self {
            Self::Plain | Self::Rows | Self::Tabled | Self::Digits | Self::Multipliers => {
                Typed::assume(write_list_of_terms(&terms, store))
            }
            Self::Lookup => Typed::assume(write_row_of_weights::<LOOKUP_DIGITS>(&terms, store)),
            Self::LookupWide => {
                Typed::assume(write_row_of_weights::<WIDE_LOOKUP_DIGITS>(&terms, store))
            }
            Self::Ternary => Typed::assume(write_row_of_trits::<TERNARY_BLOCK>(&terms, store)),
        }
    }

    /// A row of `weights` in the form's own encoding, written natively:
    /// the [row of](Self::row_of_weights) their
    /// [encodings](Self::encode_weight), each distinct weight written once.
    /// For the forms that compile their rows it is the [`List`](crate::List)
    /// of the weights; for [`Lookup`](Self::Lookup) and
    /// [`LookupWide`](Self::LookupWide), the [`LookupRow`](crate::LookupRow)
    /// of their paths; for [`Ternary`](Self::Ternary), the
    /// [`TernaryRow`](crate::TernaryRow) of their blocks of four.
    ///
    /// # Panics
    ///
    /// Panics if a weight is wider than the form's
    /// [maximum](Self::maximum_weight), which [`FormedMatrix::new`] tells
    /// as an error.
    #[must_use]
    pub fn encode_row(self, weights: &[Integer], store: &mut TermStore) -> Typed<FormedRow> {
        let mut written: HashMap<&Integer, Typed<FormedWeight>> = HashMap::new();
        let encoded: Vec<Typed<FormedWeight>> = weights
            .iter()
            .map(|weight| {
                *written.entry(weight).or_insert_with(|| self.encode_weight(weight, store))
            })
            .collect();
        self.row_of_weights(&encoded, store)
    }

    /// The weights of `term`, a row in the form's own encoding
    /// ([`encode_row`](Self::encode_row)).
    ///
    /// # Errors
    ///
    /// Fails where `term` is not a row in that encoding, as the decoder of
    /// the encoding tells it.
    pub fn decode_row(self, store: &TermStore, term: TermId) -> Result<Vec<Integer>, DecodeError> {
        match self {
            Self::Plain | Self::Rows | Self::Tabled | Self::Digits | Self::Multipliers => {
                <List<Signed>>::decode(store, term)
            }
            Self::Lookup => <LookupRow<LOOKUP_DEPTH, LOOKUP_DIGITS>>::decode(store, term),
            Self::LookupWide => <LookupRow<LOOKUP_DEPTH, WIDE_LOOKUP_DIGITS>>::decode(store, term),
            Self::Ternary => <TernaryRow<TERNARY_BLOCK>>::decode(store, term),
        }
    }

    /// A row made by the form, in the store of `library`: the form's
    /// [row](Self::row) applied to `weights`, a row in the form's encoding
    /// ([`encode_row`](Self::encode_row)). It is a redex that makes the
    /// row the first time it is reduced, a function of a vector prepared by
    /// the form's [preparation](Self::preparation) to the row's dot product
    /// with it.
    ///
    /// # Panics
    ///
    /// Panics if `library` has no definition of the form's row.
    #[must_use]
    pub fn make_row(self, weights: Typed<FormedRow>, library: &mut Library) -> Typed<MadeRow> {
        let row = definition(library, self.row());
        made_row(row, weights, library.store_mut())
    }

    /// The name of the whole product.
    #[must_use]
    pub const fn product(self) -> &'static str {
        match self {
            Self::Plain => "accumulator_plain_rows",
            Self::Rows => "accumulator_rows",
            Self::Tabled => "accumulator_tabled_rows",
            Self::Digits => "accumulator_digit_rows",
            Self::Multipliers => "accumulator_multiplier_rows",
            Self::Lookup => "accumulator_lookup_rows",
            Self::LookupWide => "accumulator_lookup_wide_rows",
            Self::Ternary => "accumulator_ternary_four_rows",
        }
    }
}

/// A matrix of integer weights held in a [form](ProductForm) of the
/// product: the form, chosen when the weights are encoded, and the rows of
/// weights, each a [`WeightRow`] that keeps its weights in the narrowest of
/// sixteen bits, thirty-two bits or integers that holds them. Its term, [`term`](Self::term), is the pair of the
/// form's preparation and its rows, each in the form's encoding
/// ([`ProductForm::encode_row`]) and made by the form's row
/// ([`ProductForm::make_row`]); [`apply`](super::Accumulators::apply)
/// multiplies a matrix in any form with a vector. As a held constant, a
/// row of it is passed in the form's encoding, of which the row's term is
/// the form's row applied.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FormedMatrix {
    form: ProductForm,
    rows: Vec<WeightRow>,
}

impl FormedMatrix {
    /// `rows` held in `form`.
    ///
    /// # Errors
    ///
    /// Fails with the first weight, in the order of the rows, that is
    /// wider than the form's [maximum](ProductForm::maximum_weight).
    pub fn new(form: ProductForm, rows: Vec<Vec<Integer>>) -> Result<Self, WeightTooWide> {
        let rows = rows
            .iter()
            .enumerate()
            .map(|(row, weights)| WeightRow::new(form, row, weights))
            .collect::<Result<_, _>>()?;
        Ok(Self { form, rows })
    }

    /// The rows of `columns` weights each of `weights`, given row after
    /// row as machine integers, held in `form` with no [`Integer`] made
    /// for a weight that fits thirty-two bits: what a model's matrices
    /// are read into without taking several times their size on the way.
    /// A last row shorter than `columns` is kept as it is.
    ///
    /// # Errors
    ///
    /// Fails with the first weight, in the order of the rows, that is
    /// wider than the form's [maximum](ProductForm::maximum_weight).
    ///
    /// # Panics
    ///
    /// Panics if `columns` is zero.
    pub fn from_small<T: Copy + Into<i64>>(
        form: ProductForm,
        columns: usize,
        weights: &[T],
    ) -> Result<Self, WeightTooWide> {
        assert!(columns > 0, "rows of at least one weight");
        let rows = weights
            .chunks(columns)
            .enumerate()
            .map(|(row, weights)| WeightRow::from_small(form, row, weights))
            .collect::<Result<_, _>>()?;
        Ok(Self { form, rows })
    }

    /// The form its rows are made for.
    #[must_use]
    pub const fn form(&self) -> ProductForm {
        self.form
    }

    /// The rows of weights, in order.
    #[must_use]
    pub fn rows(&self) -> &[WeightRow] {
        &self.rows
    }

    /// The term, in the store of `library`: `λk. k prepare rows`, the
    /// form's preparation and the list of the rows, each the form's row
    /// applied to the row in the form's encoding
    /// ([`ProductForm::make_row`]), a redex that makes the row the first
    /// time it is reduced and keeps it made for as long as the matrix is
    /// kept.
    ///
    /// # Panics
    ///
    /// Panics if `library` has no definition of the form's preparation or
    /// row.
    #[must_use]
    pub fn term(&self, library: &mut Library) -> Typed<FormedRows> {
        let preparation = definition(library, self.form.preparation());
        let row = definition(library, self.form.row());
        let store = library.store_mut();
        let rows: Vec<TermId> = self
            .rows
            .iter()
            .map(|weights| made_row(row, weights.encode(store), store).term())
            .collect();
        let rows = write_list_of_terms(&rows, store);
        Typed::assume(pair::CONSTRUCTORS.construct(0, &[preparation, rows], store))
    }

    /// The product with `vector`, natively: every row's dot product with
    /// it, exactly. A row longer than the vector meets zeros, and one
    /// shorter ignores the rest of the vector, as in every form.
    #[must_use]
    pub fn product(&self, vector: &[Integer]) -> Vec<Integer> {
        self.rows.iter().map(|row| row.dot(vector)).collect()
    }

    /// The bytes its rows take on the heap: about two a weight where every
    /// weight fits sixteen bits, and a few words a row.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let rows = self.rows.capacity() * size_of::<WeightRow>();
        rows + self.rows.iter().map(WeightRow::heap_bytes).sum::<usize>()
    }
}

impl Rows for FormedMatrix {
    type Row = WeightRow;

    fn count(&self) -> usize {
        self.rows.len()
    }

    fn row(&self, index: usize) -> Cow<'_, WeightRow> {
        Cow::Borrowed(&self.rows[index])
    }
}

/// A weight wider than the form of a matrix holds: where it is, what it
/// is, and the largest magnitude the form holds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WeightTooWide {
    /// The form asked for.
    pub form: ProductForm,
    /// The row of the weight, counted from zero.
    pub row: usize,
    /// The column of the weight, counted from zero.
    pub column: usize,
    /// The weight.
    pub weight: Integer,
    /// The largest magnitude the form holds.
    pub maximum: Natural,
}

impl fmt::Display for WeightTooWide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the weight {} in row {}, column {} is wider than the {} the {} form holds",
            self.weight, self.row, self.column, self.maximum, self.form
        )
    }
}

impl std::error::Error for WeightTooWide {}

/// The depth of the tables of the [lookup](ProductForm::Lookup) form.
const LOOKUP_DEPTH: usize = 3;
/// The digits of a weight in the [lookup](ProductForm::Lookup) form.
const LOOKUP_DIGITS: usize = 2;
/// The digits of a weight in the [wide lookup](ProductForm::LookupWide)
/// form.
const WIDE_LOOKUP_DIGITS: usize = 3;
/// The weights of a block in the [ternary](ProductForm::Ternary) form.
pub(super) const TERNARY_BLOCK: usize = 4;

/// The form's row `row` applied to `weights`.
fn made_row(row: TermId, weights: Typed<FormedRow>, store: &mut TermStore) -> Typed<MadeRow> {
    Typed::assume(store.app(row, weights.term()))
}

/// The term of the definition `name` in `library`.
///
/// # Panics
///
/// Panics if `library` has no definition of `name`.
fn definition(library: &Library, name: &str) -> TermId {
    library.lookup(name).unwrap_or_else(|| panic!("the library has no definition of `{name}`"))
}
