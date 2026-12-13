//! The ternary matrices of `BitNet`, held natively at two bits a weight:
//! a matrix is never a term held whole, and a row becomes a term only
//! when a product needs it, in the [ternary form](ProductForm::Ternary)
//! of the integer product.

use std::borrow::Cow;
use std::fmt;

use crate::components::integer::accumulator::{ProductForm, WeightRow};
use crate::evaluation::Rows;
use crate::number::{Floating, Integer};

/// A ternary weight.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Trit {
    /// −1.
    Negative,
    /// 0.
    Zero,
    /// +1.
    Positive,
}

impl Trit {
    /// Every trit, from the least.
    pub const ALL: [Self; 3] = [Self::Negative, Self::Zero, Self::Positive];

    /// The weight as an integer.
    #[must_use]
    pub const fn value(self) -> i8 {
        match self {
            Self::Negative => -1,
            Self::Zero => 0,
            Self::Positive => 1,
        }
    }

    /// The trit of `value`, if it is −1, 0 or 1.
    #[must_use]
    pub const fn from_value(value: i64) -> Option<Self> {
        match value {
            -1 => Some(Self::Negative),
            0 => Some(Self::Zero),
            1 => Some(Self::Positive),
            _ => None,
        }
    }

    /// The two bits the trit is packed as.
    const fn code(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::Positive => 1,
            Self::Negative => 2,
        }
    }

    /// The trit packed as `code`, whose two bits a row only ever sets to
    /// one of the three codes.
    const fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Zero,
            1 => Self::Positive,
            _ => Self::Negative,
        }
    }
}

/// How many trits a byte packs.
const TRITS_A_BYTE: usize = 4;

/// A row of ternary weights, packed four to a byte.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct TernaryRow {
    length: usize,
    packed: Box<[u8]>,
}

impl TernaryRow {
    /// How many weights the row has.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.length
    }

    /// Whether the row has no weight.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The weights, in order.
    pub fn iter(&self) -> impl Iterator<Item = Trit> + '_ {
        (0..self.length).map(|column| self.get(column))
    }

    /// The weight in `column`.
    ///
    /// # Panics
    ///
    /// Panics if the row has no column `column`.
    #[must_use]
    pub fn get(&self, column: usize) -> Trit {
        assert!(column < self.length, "column {column} of a row of {}", self.length);
        let byte = self.packed[column / TRITS_A_BYTE];
        Trit::from_code((byte >> (2 * (column % TRITS_A_BYTE))) & 3)
    }

    /// The weights as integers.
    #[must_use]
    pub fn values(&self) -> Vec<i8> {
        self.iter().map(Trit::value).collect()
    }

    /// The row held for the [ternary form](ProductForm::Ternary) of the
    /// integer product, as row `row` of a matrix.
    #[must_use]
    pub fn weight_row(&self, row: usize) -> WeightRow {
        let integers: Vec<Integer> =
            self.iter().map(|trit| Integer::from(i64::from(trit.value()))).collect();
        WeightRow::new(ProductForm::Ternary, row, &integers)
            .unwrap_or_else(|_| unreachable!("every trit is within the ternary form's maximum"))
    }
}

impl FromIterator<Trit> for TernaryRow {
    fn from_iter<I: IntoIterator<Item = Trit>>(trits: I) -> Self {
        let mut packed = Vec::new();
        let mut length = 0;
        for trit in trits {
            if length % TRITS_A_BYTE == 0 {
                packed.push(0);
            }
            let last = packed.len() - 1;
            packed[last] |= trit.code() << (2 * (length % TRITS_A_BYTE));
            length += 1;
        }
        Self { length, packed: packed.into_boxed_slice() }
    }
}

impl fmt::Debug for TernaryRow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_list().entries(self.values()).finish()
    }
}

/// A ternary matrix and the scale its products are multiplied by, a
/// number of the format `P`, `W`: a linear map of `BitNet`. A held matrix
/// hands out its rows ([`Rows`]) in the [ternary form](ProductForm::Ternary)
/// of the integer product, each made from the packed row when it is asked
/// for, so that the matrix is held at two bits a weight and its product is
/// the one product of a matrix held in a form.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TernaryMatrix<const P: usize, const W: usize> {
    columns: usize,
    rows: Vec<TernaryRow>,
    scale: Floating<P, W>,
}

impl<const P: usize, const W: usize> TernaryMatrix<P, W> {
    /// The matrix of `rows`, all as long as the first, with the scale
    /// `scale`.
    ///
    /// # Errors
    ///
    /// Fails if there is no row, or with the first row of another length.
    pub fn new(rows: Vec<TernaryRow>, scale: Floating<P, W>) -> Result<Self, TernaryMatrixError> {
        let Some(first) = rows.first() else { return Err(TernaryMatrixError::NoRows) };
        let columns = first.len();
        if let Some((row, ragged)) = rows.iter().enumerate().find(|(_, row)| row.len() != columns) {
            return Err(TernaryMatrixError::Ragged { row, length: ragged.len(), columns });
        }
        Ok(Self { columns, rows, scale })
    }

    /// How long a row is.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The scale.
    #[must_use]
    pub const fn scale(&self) -> &Floating<P, W> {
        &self.scale
    }

    /// The rows, packed.
    #[must_use]
    pub fn rows(&self) -> &[TernaryRow] {
        &self.rows
    }
}

impl<const P: usize, const W: usize> Rows for TernaryMatrix<P, W> {
    type Row = WeightRow;

    fn count(&self) -> usize {
        self.rows.len()
    }

    /// Row `index` in the ternary form, made from its packed weights.
    fn row(&self, index: usize) -> Cow<'_, WeightRow> {
        Cow::Owned(self.rows[index].weight_row(index))
    }
}

/// Rows that do not make a [`TernaryMatrix`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TernaryMatrixError {
    /// There is no row.
    NoRows,
    /// A row is not as long as the first.
    Ragged {
        /// Which row.
        row: usize,
        /// Its length.
        length: usize,
        /// The first row's length.
        columns: usize,
    },
}

impl fmt::Display for TernaryMatrixError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoRows => write!(formatter, "a ternary matrix has no rows"),
            Self::Ragged { row, length, columns } => write!(
                formatter,
                "row {row} of a ternary matrix has {length} weights where the first has {columns}"
            ),
        }
    }
}

impl std::error::Error for TernaryMatrixError {}
