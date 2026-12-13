//! The embedding: every token's row, held as compactly as its entries fit.

use std::borrow::Cow;

use crate::evaluation::Rows;
use crate::number::{CompactIntegers, Integer};

/// Every token's row of the embedding, each held in the narrowest of
/// sixteen bits, thirty-two bits or integers that holds its entries, as a
/// [`WeightRow`](crate::WeightRow) holds its weights. Its term is the
/// list of its rows, each a list of signed integers
/// ([`EmbeddingRows`](super::EmbeddingRows)), and a row is handed out as
/// integers, made when it is asked for.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct EmbeddingTable {
    rows: Vec<CompactIntegers>,
}

impl EmbeddingTable {
    /// `rows`, each held as compactly as its entries fit.
    #[must_use]
    pub fn new(rows: &[Vec<Integer>]) -> Self {
        Self { rows: rows.iter().map(|row| CompactIntegers::new(row)).collect() }
    }

    /// The rows of `width` entries each of `entries`, given row after row
    /// as machine integers, with no [`Integer`] made for an entry that
    /// fits thirty-two bits. A last row shorter than `width` is kept as it
    /// is.
    ///
    /// # Panics
    ///
    /// Panics if `width` is zero.
    #[must_use]
    pub fn from_small<T: Copy + Into<i64>>(width: usize, entries: &[T]) -> Self {
        assert!(width > 0, "rows of at least one entry");
        Self { rows: entries.chunks(width).map(CompactIntegers::from_small).collect() }
    }

    /// The number of rows, a token each.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether there is no row.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The number of entries of row `index`.
    ///
    /// # Panics
    ///
    /// Panics if there is no row `index`.
    #[must_use]
    pub fn row_length(&self, index: usize) -> usize {
        self.rows[index].len()
    }

    /// Row `index`, as integers.
    ///
    /// # Panics
    ///
    /// Panics if there is no row `index`.
    #[must_use]
    pub fn row(&self, index: usize) -> Vec<Integer> {
        self.rows[index].integers()
    }

    /// The bytes its rows take on the heap: about two an entry where every
    /// entry fits sixteen bits, and a few words a row.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let rows = self.rows.capacity() * size_of::<CompactIntegers>();
        rows + self.rows.iter().map(CompactIntegers::heap_bytes).sum::<usize>()
    }
}

/// A row is passed alone, as integers.
impl Rows for EmbeddingTable {
    type Row = Vec<Integer>;

    fn count(&self) -> usize {
        self.rows.len()
    }

    fn row(&self, index: usize) -> Cow<'_, Vec<Integer>> {
        Cow::Owned(self.rows[index].integers())
    }
}
