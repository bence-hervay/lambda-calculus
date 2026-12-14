//! A picture too large to draw whole, drawn through a frame: every pixel
//! of the layer gets the exact part of its box of the picture that lines
//! cover, counted on the term as a graph.

use lambda_diagram::{
    Bands, Column, Coverages, Dimensions, Error, Frame, Height, Layouter, Lead, PixelLimit,
    Position, Row, ScaleRatio, Skip, Width,
};
use lambda_term::{TermId, TermStore};

use crate::camera::View;
use crate::colour::Rgb;
use crate::raster::Accumulator;

/// `scale` as a ratio of whole numbers, to about one part in four
/// thousand: the numerator between 2¹² and 2¹³ for a scale below one, the
/// denominator 2¹² for a scale above.
fn ratio(scale: f64) -> ScaleRatio {
    const PRECISION: u32 = 12;
    let scale = scale.clamp(1e-15, 1e9);
    let (numerator, denominator) = if scale >= 1.0 {
        ((scale * f64::from(1u32 << PRECISION)).round() as u64, 1u64 << PRECISION)
    } else {
        // 2^power · scale lies in [2^12, 2^13).
        let power = (f64::from(PRECISION) - scale.log2().floor()) as u32;
        ((scale * 2f64.powi(power as i32)).round() as u64, 1u64 << power.min(62))
    };
    ScaleRatio::new(numerator.max(1), denominator).expect("both are at least one")
}

/// Where the picture starts on one axis: the pixels of the picture
/// skipped, and the output pixel the first one shown lies in. A view
/// that starts inside the picture skips to the first whole pixel inside
/// it, which lies at most one pixel of the picture in.
fn start(view_start: f64, scale: f64, output: u32) -> Option<(u64, u32)> {
    let (skip, offset) = if view_start <= 0.0 {
        (0, -view_start * scale)
    } else {
        let skip = view_start.ceil();
        (skip as u64, (skip - view_start) * scale)
    };
    let offset = offset.round();
    (offset < f64::from(output)).then_some((skip, offset as u32))
}

/// Adds the picture of `term`, as `view` shows it on a layer of `size`
/// pixels at `scales` pixels of the layer to one of the picture, to
/// `accumulator`: each of `marks`, a subterm and a colour, in its colour
/// wherever it occurs, the innermost where marks nest, and the rest in
/// `plain`.
///
/// # Errors
///
/// Fails if the diagram cannot be framed, or on more than eight marks.
pub(super) fn draw_framed(
    layouter: &mut Layouter,
    (store, term): (&TermStore, TermId),
    view: View,
    (size, scales): ((u32, u32), (f64, f64)),
    (plain, marks): (Rgb, &[(TermId, Rgb)]),
    accumulator: &mut Accumulator,
) -> Result<(), Error> {
    let (width, height) = size;
    let (across, down) = scales;
    let (Some((skip_columns, origin_column)), Some((skip_rows, origin_row))) =
        (start(view.left, across, width), start(view.top, down, height))
    else {
        return Ok(());
    };
    let frame = Frame {
        dimensions: Dimensions::new(Width::new(width), Height::new(height)),
        horizontal: ratio(across),
        vertical: ratio(down),
        origin: Position { column: Column::new(origin_column), row: Row::new(origin_row) },
        bands: Bands::ONE,
        lead: Lead::NONE,
        skip: Skip { columns: skip_columns, rows: skip_rows },
    };
    let mut add = |coverages: &Coverages, colour: Rgb| {
        for row in 0..height {
            for column in 0..width {
                let Some(coverage) = coverages.get(Column::new(column), Row::new(row)) else {
                    continue;
                };
                if coverage.lit() == 0 {
                    continue;
                }
                let cover = (coverage.lit() as f64 / coverage.area() as f64) as f32;
                accumulator.add_cover(column, row, colour, cover);
            }
        }
    };
    if marks.is_empty() {
        add(&layouter.frame_coverage(store, term, frame, PixelLimit::DEFAULT)?, plain);
        return Ok(());
    }
    let terms: Vec<TermId> = marks.iter().map(|&(term, _)| term).collect();
    let marked = layouter.frame_coverage_marked(store, term, frame, &terms, PixelLimit::DEFAULT)?;
    add(&marked.rest, plain);
    for (coverages, &(_, colour)) in marked.marks.iter().zip(marks) {
        add(coverages, colour);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_become_close_ratios() {
        for scale in [1e-9, 0.001, 0.37, 1.0, 2.5, 117.3] {
            let ratio = ratio(scale);
            let value = ratio.numerator() as f64 / ratio.denominator() as f64;
            assert!((value / scale - 1.0).abs() < 1e-3, "{scale}: {ratio:?}");
        }
    }

    #[test]
    fn a_view_starts_at_the_first_whole_pixel_inside_it() {
        assert_eq!(start(-10.0, 2.0, 100), Some((0, 20)));
        assert_eq!(start(3.25, 4.0, 100), Some((4, 3)));
        assert_eq!(start(5.0, 0.5, 100), Some((5, 0)));
        assert_eq!(start(-60.0, 2.0, 100), None);
    }
}
