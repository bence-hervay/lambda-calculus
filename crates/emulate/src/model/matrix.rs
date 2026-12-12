//! A matrix of `f32`, row by row.

use std::fmt;

/// A matrix of `f32` stored row after row: `rows × columns` entries.
///
/// A weight matrix of a linear map has a row an output and a column an
/// input, so that output `i` is row `i` times the input.
#[derive(Clone, PartialEq, Debug)]
pub struct FloatMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<f32>,
}

/// Entries that are not `rows × columns` many.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WrongEntryCount {
    /// The rows asked for.
    pub rows: usize,
    /// The columns asked for.
    pub columns: usize,
    /// The entries given.
    pub entries: usize,
}

impl fmt::Display for WrongEntryCount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} entries do not make a matrix of {} rows and {} columns",
            self.entries, self.rows, self.columns
        )
    }
}

impl std::error::Error for WrongEntryCount {}

impl FloatMatrix {
    /// The matrix of `rows` rows of `columns` entries, given row after row.
    ///
    /// # Errors
    ///
    /// Fails unless there are exactly `rows × columns` entries.
    pub fn new(rows: usize, columns: usize, entries: Vec<f32>) -> Result<Self, WrongEntryCount> {
        if rows.checked_mul(columns) == Some(entries.len()) {
            Ok(Self { rows, columns, entries })
        } else {
            Err(WrongEntryCount { rows, columns, entries: entries.len() })
        }
    }

    /// The number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns: the length of every row.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Row `row`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such row.
    #[must_use]
    pub fn row(&self, row: usize) -> &[f32] {
        assert!(row < self.rows, "row {row} of a matrix of {} rows", self.rows);
        &self.entries[row * self.columns..(row + 1) * self.columns]
    }

    /// Every row, the first first.
    pub fn row_slices(&self) -> impl ExactSizeIterator<Item = &[f32]> {
        // A matrix of zero columns still has its rows, each empty.
        (0..self.rows).map(|row| &self.entries[row * self.columns..(row + 1) * self.columns])
    }

    /// Every entry, row after row.
    #[must_use]
    pub fn entries(&self) -> &[f32] {
        &self.entries
    }
}
