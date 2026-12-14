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
/// An output pixel in the rows of band `k` stands for a box of the columns
/// of that band, from `k · width` up to `(k + 1) · width`, measured from
/// the left edge of the picture and from the top of the band; a pixel in
/// no band's rows stands for nothing. Both are measured as if the picture
/// had the empty columns and rows of the frame's lead before it, and
/// from as far into each band as the frame's skip says.
///
/// # Panics
///
/// Panics if the frame splits pixels more finely than 64-bit counts
/// follow, or if there is no memory for the coverages.
#[must_use]
pub fn coverages(bitmap: &Bitmap, frame: Frame) -> Coverages {
    let size = frame.dimensions;
    let picture = bitmap.dimensions();
    let lead = frame.lead;
    // The picture with its lead.
    let (width, height) = (
        u64::from(picture.width.get()) + lead.columns,
        u64::from(picture.height.get()) + lead.rows,
    );
    let bands = frame.bands;
    let area = frame.horizontal.denominator() * frame.vertical.denominator();
    let mut lit = Vec::with_capacity(size.pixel_count() as usize);
    for output_row in 0..size.height.get() {
        let origin = frame.origin.row.get();
        let Some(band) = bands.owning(origin, u64::from(output_row)) else {
            lit.extend((0..size.width.get()).map(|_| 0));
            continue;
        };
        let top = bands.top(origin, band);
        let rows = meeting(output_row, (top, frame.skip.rows), frame.vertical, height);
        // The columns of the band, from its first.
        let first = bands.first_column(band);
        let columns = width.saturating_sub(first).min(bands.width.get());
        for output in 0..size.width.get() {
            let origin = u64::from(frame.origin.column.get());
            let columns = meeting(output, (origin, frame.skip.columns), frame.horizontal, columns);
            let mut cells = 0_u128;
            for &(row, height) in &rows {
                for &(column, width) in &columns {
                    // The lead is empty.
                    let (Some(column), Some(row)) =
                        ((first + column).checked_sub(lead.columns), row.checked_sub(lead.rows))
                    else {
                        continue;
                    };
                    let column = u32::try_from(column).expect("a column of the bitmap");
                    let row = u32::try_from(row).expect("a row of the bitmap");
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
/// output pixel: the picture starts at output pixel `origin` less the
/// `skip` pixels left out, is `pixels` long, and is drawn at `scale`.
fn meeting(
    output: u32,
    (origin, skip): (u64, u64),
    scale: ScaleRatio,
    pixels: u64,
) -> Vec<(u64, u64)> {
    let (numerator, denominator) = (i128::from(scale.numerator()), i128::from(scale.denominator()));
    // The box, in cells from where the picture starts.
    let box_start =
        (i128::from(output) - i128::from(origin)) * denominator + i128::from(skip) * numerator;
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
