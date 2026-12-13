//! The embedding of `BitNet`: a row of bfloat16 numbers a token, held
//! natively at sixteen bits a number, which the classifier reads too.

use std::borrow::Cow;
use std::fmt;

use crate::evaluation::Rows;
use crate::number::Floating;

/// bfloat16: a significand of eight bits and an exponent of eight.
pub type Bfloat16 = Floating<8, 8>;

/// A table of [`Bfloat16`] numbers, a row a token, held as their bits: a
/// table of a released model is never a term held whole, and a row
/// becomes one only when it is read, handed out by a held table
/// ([`Rows`]) as the token's row is looked up.
#[derive(Clone, PartialEq, Eq)]
pub struct Embedding {
    rows: usize,
    columns: usize,
    bits: Box<[u16]>,
}

impl Embedding {
    /// The table of `rows`, every row as long as the first.
    ///
    /// # Errors
    ///
    /// Fails if there are no rows, or at the first row of another length.
    pub fn new<I: IntoIterator<Item = Vec<Bfloat16>>>(rows: I) -> Result<Self, EmbeddingError> {
        let mut bits = Vec::new();
        let mut columns = None;
        let mut count = 0;
        for (row, entries) in rows.into_iter().enumerate() {
            let columns = *columns.get_or_insert(entries.len());
            if entries.len() != columns {
                return Err(EmbeddingError::Ragged { row, length: entries.len(), columns });
            }
            bits.extend(
                entries
                    .iter()
                    .map(|entry| u16::try_from(entry.to_bits()).expect("sixteen bits a bfloat16")),
            );
            count += 1;
        }
        let columns = columns.ok_or(EmbeddingError::NoRows)?;
        Ok(Self { rows: count, columns, bits: bits.into_boxed_slice() })
    }

    /// How many rows, one a token.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// How many numbers a row.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The row of `token`.
    ///
    /// # Panics
    ///
    /// Panics if the table has no such row.
    #[must_use]
    pub fn row(&self, token: usize) -> Vec<Bfloat16> {
        assert!(token < self.rows, "row {token} of an embedding of {} rows", self.rows);
        self.bits[token * self.columns..][..self.columns]
            .iter()
            .map(|&bits| Bfloat16::from_bits(u64::from(bits)).expect("sixteen bits a bfloat16"))
            .collect()
    }
}

impl Rows for Embedding {
    type Row = Vec<Bfloat16>;

    fn count(&self) -> usize {
        self.rows
    }

    /// Row `index`, made from its bits.
    fn row(&self, index: usize) -> Cow<'_, Vec<Bfloat16>> {
        Cow::Owned(Self::row(self, index))
    }
}

impl fmt::Debug for Embedding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Embedding({} × {})", self.rows, self.columns)
    }
}

/// Rows that make no embedding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EmbeddingError {
    /// There were no rows.
    NoRows,
    /// Row `row` has `length` numbers where the first has `columns`.
    Ragged {
        /// The row, counted from zero.
        row: usize,
        /// Its length.
        length: usize,
        /// The length of the first.
        columns: usize,
    },
}

impl fmt::Display for EmbeddingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRows => write!(formatter, "an embedding has no rows"),
            Self::Ragged { row, length, columns } => write!(
                formatter,
                "row {row} of an embedding has {length} numbers where the first has {columns}"
            ),
        }
    }
}

impl std::error::Error for EmbeddingError {}
