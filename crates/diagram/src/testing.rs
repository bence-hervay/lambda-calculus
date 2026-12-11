//! What the unit tests of more than one module need.

use std::io::{self, Write};

use proptest::prelude::*;

use crate::bitmap::{Bitmap, Pixel, PixelLimit};
use crate::geometry::{Column, Dimensions, Height, Line, Row, Width};

/// A size, from bare numbers.
pub(crate) fn dimensions(width: u32, height: u32) -> Dimensions {
    Dimensions::new(Width::new(width), Height::new(height))
}

/// A horizontal line, from bare numbers.
pub(crate) fn horizontal(row: u32, left: u32, right: u32) -> Line {
    Line::Horizontal { row: Row::new(row), left: Column::new(left), right: Column::new(right) }
}

/// A vertical line, from bare numbers.
pub(crate) fn vertical(column: u32, top: u32, bottom: u32) -> Line {
    Line::Vertical { column: Column::new(column), top: Row::new(top), bottom: Row::new(bottom) }
}

/// Builds a bitmap from rows of `#` (lit) and `.` characters.
pub(crate) fn bitmap_of(rows: &[&str]) -> Bitmap {
    let width = rows.first().map_or(0, |row| row.len());
    let size = dimensions(u32::try_from(width).unwrap(), u32::try_from(rows.len()).unwrap());
    let mut bitmap = Bitmap::new(size, PixelLimit::DEFAULT).unwrap();
    for (row, text) in (0..).zip(rows) {
        assert_eq!(text.len(), width, "all rows are equally wide");
        for (column, character) in (0..).zip(text.chars()) {
            let pixel = match character {
                '#' => Pixel::Lit,
                '.' => Pixel::Unlit,
                other => panic!("unexpected {other:?}"),
            };
            bitmap.set(Column::new(column), Row::new(row), pixel);
        }
    }
    bitmap
}

/// Random bitmaps up to the given size, including empty ones. Some are
/// nearly dark, some nearly all lit and some evenly mixed, so that whole
/// bytes of zeros and of ones occur as well as every pattern between.
pub(crate) fn arbitrary_bitmap(
    maximum_width: u32,
    maximum_height: u32,
) -> impl Strategy<Value = Bitmap> {
    let density = prop_oneof![Just(0.03), Just(0.5), Just(0.97)];
    (0..=maximum_width, 0..=maximum_height, density)
        .prop_flat_map(|(width, height, density)| {
            let pixel = proptest::bool::weighted(density);
            let pixels = proptest::collection::vec(pixel, (width * height) as usize);
            (Just(width), Just(height), pixels)
        })
        .prop_map(|(width, height, pixels)| {
            let mut bitmap = Bitmap::new(dimensions(width, height), PixelLimit::DEFAULT).unwrap();
            let mut pixels = pixels.into_iter();
            for row in 0..height {
                for column in 0..width {
                    let lit = pixels.next().expect("one value per pixel");
                    let pixel = if lit { Pixel::Lit } else { Pixel::Unlit };
                    bitmap.set(Column::new(column), Row::new(row), pixel);
                }
            }
            bitmap
        })
}

/// A writer that accepts a number of bytes and then reports a full disk.
pub(crate) struct FailingWriter {
    budget: usize,
}

impl FailingWriter {
    /// A writer that fails once more than `budget` bytes have been written.
    pub(crate) const fn after(budget: usize) -> Self {
        Self { budget }
    }
}

impl Write for FailingWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.budget == 0 && !bytes.is_empty() {
            return Err(io::Error::from(io::ErrorKind::StorageFull));
        }
        let accepted = bytes.len().min(self.budget);
        self.budget -= accepted;
        Ok(accepted)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
