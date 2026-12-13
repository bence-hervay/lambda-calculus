//! Frames exactly as defined, from the full bitmap.
//!
//! This is the definition the renderer is tested against, written for
//! obviousness: for every output pixel, the box of the picture it stands
//! for is found, every pixel of the picture that meets the box is visited,
//! and the cells of the lit ones that lie inside the box are added up. It
//! needs the bitmap of the whole picture, so use it on small terms only.

use super::coverage::Coverages;
use super::framing::Frame;
use crate::bitmap::{Bitmap, Pixel};
use crate::geometry::{Column, Row, ScaleRatio};

/// The exact coverage of every pixel of `frame` showing `bitmap`.
///
/// # Panics
///
/// Panics if the frame splits pixels more finely than 64-bit counts
/// follow, or if there is no memory for the coverages.
#[must_use]
pub fn coverages(bitmap: &Bitmap, frame: Frame) -> Coverages {
    let size = frame.dimensions;
    let picture = bitmap.dimensions();
    let area = frame.horizontal.denominator() * frame.vertical.denominator();
    let mut lit = Vec::with_capacity(size.pixel_count() as usize);
    let columns: Vec<_> = (0..size.width.get())
        .map(|output| {
            meeting(output, frame.origin.column.get(), frame.horizontal, picture.width.get())
        })
        .collect();
    for output_row in 0..size.height.get() {
        let rows =
            meeting(output_row, frame.origin.row.get(), frame.vertical, picture.height.get());
        for columns in &columns {
            let mut cells = 0_u128;
            for &(row, height) in &rows {
                for &(column, width) in columns {
                    let pixel = bitmap.get(Column::new(column), Row::new(row));
                    if pixel.is_some_and(Pixel::is_lit) {
                        cells += u128::from(width) * u128::from(height);
                    }
                }
            }
            lit.push(u64::try_from(cells).expect("a box holds at most its area"));
        }
    }
    Coverages::from_parts(size, area, lit)
}

/// The pixels of the picture, along one axis, that meet output pixel
/// `output`, each with the number of its cells inside the box of that
/// output pixel: the picture starts at output pixel `origin`, is `pixels`
/// long, and is drawn at `scale`.
fn meeting(output: u32, origin: u32, scale: ScaleRatio, pixels: u32) -> Vec<(u32, u64)> {
    let (numerator, denominator) = (i128::from(scale.numerator()), i128::from(scale.denominator()));
    // The box, in cells from where the picture starts.
    let box_start = (i128::from(output) - i128::from(origin)) * denominator;
    let box_end = box_start + denominator;
    (0..pixels)
        .filter_map(|pixel| {
            let start = i128::from(pixel) * numerator;
            let end = start + numerator;
            let inside = end.min(box_end) - start.max(box_start);
            (inside > 0).then(|| (pixel, u64::try_from(inside).expect("at most a box")))
        })
        .collect()
}
