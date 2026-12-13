//! A tensor of a safetensors file: its name, type and shape, and a view
//! of its bytes in the file.

use super::dtype::Dtype;

/// A tensor: what the header says of it, and its bytes, borrowed from the
/// file, not copied.
///
/// The reader has checked that the bytes are exactly as many as the shape
/// and type need.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TensorView<'a> {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: &'a [u8],
    offset: u64,
}

impl<'a> TensorView<'a> {
    /// The tensor named `name`, whose bytes, `bytes`, the reader has
    /// checked against `dtype` and `shape`, and which begin at `offset` in
    /// the file.
    pub(super) fn new(
        name: String,
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: &'a [u8],
        offset: u64,
    ) -> Self {
        debug_assert_eq!(shape.iter().product::<usize>() * dtype.size(), bytes.len());
        Self { name, dtype, shape, bytes, offset }
    }

    /// The name, as the header has it.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The type of the elements.
    #[must_use]
    pub const fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The length of each dimension, outermost first.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The bytes of the elements, in row-major order, little-endian.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Where the bytes begin in the file.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// The number of elements: the product of the shape, 1 for a scalar.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.bytes.len() / self.dtype.size()
    }

    /// The number of rows: the length of the outermost dimension, 1 for a
    /// scalar.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    /// The elements in a row: the product of every dimension but the
    /// outermost.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.shape.iter().skip(1).product()
    }

    /// The bytes of row `row`.
    ///
    /// # Panics
    ///
    /// Panics unless `row` is less than [`rows`](Self::rows).
    #[must_use]
    pub fn row_bytes(&self, row: usize) -> &'a [u8] {
        assert!(row < self.rows(), "row {row} of a tensor of {} rows", self.rows());
        let length = self.columns() * self.dtype.size();
        &self.bytes[row * length..(row + 1) * length]
    }
}
