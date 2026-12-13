//! The forms of the product of a matrix with a vector, and the names of
//! their pieces.

use lambda_term::option::named_option;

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
