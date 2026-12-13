//! The forms of the product of a matrix with a vector, the names of their
//! pieces, and a matrix held in a form.

use lambda_term::option::named_option;
use lambda_term::{TermId, TermStore};

use crate::encoding::list::{write_list, write_list_of_terms};
use crate::encoding::pair;
use crate::evaluation::Rows;
use crate::library::Library;
use crate::number::Integer;
use crate::typed::{FormedRow, FormedRows, MadeRow, Signed, Typed};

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
/// [`DigitVector`](crate::DigitVector) and
/// [`MultiplierVector`](crate::MultiplierVector)), but for the plain form,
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
}

named_option! {
    ProductForm: "form of product" {
        Plain => "plain",
        Rows => "rows",
        Tabled => "tabled",
        Digits => "digits",
        Multipliers => "multipliers",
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
        }
    }

    /// A row of `weights` in the form's own encoding, written natively:
    /// what the form's [row](Self::row) takes. For every form so far it is
    /// the [`List`](crate::List) of the weights, which the row compiles.
    #[must_use]
    pub fn encode_row(self, weights: &[Integer], store: &mut TermStore) -> Typed<FormedRow> {
        match self {
            Self::Plain | Self::Rows | Self::Tabled | Self::Digits | Self::Multipliers => {
                Typed::assume(write_list::<Signed>(weights, store))
            }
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
        }
    }
}

/// A matrix of integer weights held in a [form](ProductForm) of the
/// product: the form, chosen when the weights are encoded, and the rows of
/// weights as they are. Its term, [`term`](Self::term), is the pair of the
/// form's preparation and its rows, each in the form's encoding
/// ([`ProductForm::encode_row`]) and made by the form's row
/// ([`ProductForm::make_row`]); [`apply`](super::Accumulators::apply)
/// multiplies a matrix in any form with a vector. As a held constant, a
/// row of it is passed in the form's encoding, of which the row's term is
/// the form's row applied.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FormedMatrix {
    /// The form its rows are made for.
    pub form: ProductForm,
    /// The rows of weights, in order.
    pub rows: Vec<Vec<Integer>>,
}

impl FormedMatrix {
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
            .map(|weights| {
                let weights = self.form.encode_row(weights, store);
                made_row(row, weights, store).term()
            })
            .collect();
        let rows = write_list_of_terms(&rows, store);
        Typed::assume(pair::CONSTRUCTORS.construct(0, &[preparation, rows], store))
    }

    /// The product with `vector`, natively: every row's dot product with
    /// it, exactly. A row longer than the vector meets zeros, and one
    /// shorter ignores the rest of the vector, as in every form.
    #[must_use]
    pub fn product(&self, vector: &[Integer]) -> Vec<Integer> {
        super::product(&self.rows, vector)
    }
}

impl Rows for FormedMatrix {
    type Row = Vec<Integer>;

    fn rows(&self) -> &[Vec<Integer>] {
        &self.rows
    }
}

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
