//! Ternary weights as the packed file holds them: four to a byte, two
//! bits each, and the scale of their matrix in the bits the file gives it.

use std::fmt;

use crate::safetensors::FloatFormat;

/// A weight of a ternary matrix: −1, 0 or +1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Ternary {
    /// −1, code 0.
    Negative,
    /// 0, code 1.
    Zero,
    /// +1, code 2.
    Positive,
}

impl Ternary {
    /// Every weight, in the order of their codes.
    pub const ALL: [Self; 3] = [Self::Negative, Self::Zero, Self::Positive];

    /// The weight as a number.
    #[must_use]
    pub const fn value(self) -> i8 {
        match self {
            Self::Negative => -1,
            Self::Zero => 0,
            Self::Positive => 1,
        }
    }

    /// The two bits that stand for the weight in the packed file.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Negative => 0,
            Self::Zero => 1,
            Self::Positive => 2,
        }
    }

    /// The weight two bits stand for: `None` for 3, which stands for none.
    ///
    /// # Panics
    ///
    /// Panics if `code` has more than two bits.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Negative),
            1 => Some(Self::Zero),
            2 => Some(Self::Positive),
            3 => None,
            _ => panic!("a code has two bits"),
        }
    }
}

impl fmt::Display for Ternary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(match self {
            Self::Negative => "-1",
            Self::Zero => "0",
            Self::Positive => "+1",
        })
    }
}

/// The scale of a ternary matrix, kept in the type and bits the file gives
/// it; [`value`](Self::value) is exact, since every such type fits in an
/// `f32`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TernaryScale {
    format: FloatFormat,
    /// The little-endian bits of the element, in the low bits.
    bits: u32,
}

impl TernaryScale {
    /// The scale whose element, in `format`, has the little-endian bytes
    /// `bytes`.
    ///
    /// # Panics
    ///
    /// Panics unless `bytes` is one element of `format` long.
    #[must_use]
    pub fn new(format: FloatFormat, bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), format.dtype().size(), "one element");
        let bits = bytes.iter().rev().fold(0_u32, |bits, &byte| bits << 8 | u32::from(byte));
        Self { format, bits }
    }

    /// The type of the element.
    #[must_use]
    pub const fn format(self) -> FloatFormat {
        self.format
    }

    /// The bits of the element: 16 of them for the half types, 32 for
    /// `f32`.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    /// The value of the element.
    #[must_use]
    pub fn value(self) -> f32 {
        let bytes = self.bits.to_le_bytes();
        self.format.decode_one(&bytes[..self.format.dtype().size()])
    }
}

/// How many weights of a matrix are each of −1, 0 and +1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TernaryCounts {
    /// The weights that are −1.
    pub negative: u64,
    /// The weights that are 0.
    pub zero: u64,
    /// The weights that are +1.
    pub positive: u64,
}

impl TernaryCounts {
    /// The weights counted.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.negative + self.zero + self.positive
    }
}

/// Where a packed matrix holds the code 3, which stands for no weight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct InvalidCode {
    /// The byte, counted from the first of the matrix.
    pub(super) byte: usize,
    /// The weight's row in the matrix.
    pub(super) row: usize,
    /// Its column.
    pub(super) column: usize,
}

/// A matrix of ternary weights, packed as the file packs them, and its
/// scale.
///
/// A matrix of `rows` rows (a multiple of four) and `columns` columns is
/// held in `rows / 4` packed rows of `columns` bytes, row-major. Byte
/// `(r, c)` holds, in its bits `2k` and `2k + 1` counted from the least
/// significant, the weight of row `k · rows / 4 + r` and column `c`, for
/// `k` from 0 to 3: the four quarters of the matrix, one above the other,
/// share the bytes. Codes 0, 1 and 2 stand for −1, 0 and +1
/// ([`Ternary::code`]); 3 stands for none, and a matrix that holds it is
/// refused when read. The documentation of
/// [`bitnet`](super) gives the evidence for this layout.
///
/// The bytes stay those of the file; a weight is decoded when asked for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TernaryMatrix<'a> {
    rows: usize,
    columns: usize,
    packed: &'a [u8],
    scale: TernaryScale,
}

/// The weights of each code in every byte: `[−1, 0, +1, none]`.
const fn code_counts() -> [[u8; 4]; 256] {
    let mut table = [[0_u8; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut field = 0;
        while field < 4 {
            table[byte][(byte >> (2 * field)) & 3] += 1;
            field += 1;
        }
        byte += 1;
    }
    table
}

const CODE_COUNTS: [[u8; 4]; 256] = code_counts();

impl<'a> TernaryMatrix<'a> {
    /// The matrix of `rows` by `columns` packed in `packed`, scaled by
    /// `scale`, or where the first code 3 stands.
    ///
    /// # Panics
    ///
    /// Panics unless `rows` is a multiple of four and `packed` holds
    /// `rows / 4 · columns` bytes.
    pub(super) fn new(
        rows: usize,
        columns: usize,
        packed: &'a [u8],
        scale: TernaryScale,
    ) -> Result<Self, InvalidCode> {
        assert_eq!(rows % 4, 0, "four rows to a byte");
        assert_eq!(packed.len(), rows / 4 * columns, "a byte for four weights");
        // A byte holds a 3 where both bits of a field are set.
        if let Some(byte) = packed.iter().position(|&byte| byte & (byte >> 1) & 0x55 != 0) {
            let field = (0..4).find(|field| (packed[byte] >> (2 * field)) & 3 == 3).expect("a 3");
            let quarter = rows / 4;
            return Err(InvalidCode {
                byte,
                row: field * quarter + byte / columns,
                column: byte % columns,
            });
        }
        Ok(Self { rows, columns, packed, scale })
    }

    /// The rows of the matrix: four times those of the packed tensor.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The scale of the matrix.
    #[must_use]
    pub const fn scale(&self) -> TernaryScale {
        self.scale
    }

    /// The packed bytes, as the file has them.
    #[must_use]
    pub const fn packed(&self) -> &'a [u8] {
        self.packed
    }

    /// The weight of row `row` and column `column`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such weight.
    #[must_use]
    pub fn weight(&self, row: usize, column: usize) -> Ternary {
        assert!(row < self.rows && column < self.columns, "a weight of the matrix");
        let quarter = self.rows / 4;
        let byte = self.packed[(row % quarter) * self.columns + column];
        Ternary::from_code((byte >> (2 * (row / quarter))) & 3).expect("checked when read")
    }

    /// Decodes row `row` into `output`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such row, or `output` is not as long as a row.
    pub fn read_row(&self, row: usize, output: &mut [Ternary]) {
        assert!(row < self.rows, "a row of the matrix");
        assert_eq!(output.len(), self.columns, "a weight a column");
        let quarter = self.rows / 4;
        let shift = 2 * (row / quarter);
        let bytes = &self.packed[(row % quarter) * self.columns..][..self.columns];
        for (weight, &byte) in output.iter_mut().zip(bytes) {
            *weight = Ternary::from_code((byte >> shift) & 3).expect("checked when read");
        }
    }

    /// How many weights are each of −1, 0 and +1.
    #[must_use]
    pub fn counts(&self) -> TernaryCounts {
        let mut counts = [0_u64; 4];
        for &byte in self.packed {
            for (count, &add) in counts.iter_mut().zip(&CODE_COUNTS[usize::from(byte)]) {
                *count += u64::from(add);
            }
        }
        debug_assert_eq!(counts[3], 0, "checked when read");
        TernaryCounts { negative: counts[0], zero: counts[1], positive: counts[2] }
    }
}
