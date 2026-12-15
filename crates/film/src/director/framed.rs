//! A picture too large to draw whole, drawn through a frame: every pixel
//! of the layer gets the exact part of its box of the picture that lines
//! cover, counted on the term as a graph.

use lambda_diagram::{
    Bands, Column, Coverage, Coverages, Dimensions, Error, Frame, Height, Layouter, Lead,
    PixelLimit, Position, Row, ScaleRatio, Skip, Width,
};
use lambda_term::{TermId, TermStore};

use crate::camera::View;
use crate::colour::Rgb;
use crate::raster::Accumulator;
use crate::storyboard::Tone;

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

/// How a picture is coloured: each of `marks`, a subterm, in its colour
/// wherever it occurs, the innermost where marks nest, and the rest in
/// `plain`.
pub(super) struct Colouring<'a> {
    pub plain: Rgb,
    pub marks: &'a [(TermId, Rgb)],
}

/// The most subterms the diagram's framing marks in one pass over the
/// term: lambda-diagram's own limit on `frame_coverage_marked`, which it
/// does not export.
const MARKS_AT_ONCE: usize = 8;

/// Adds the picture of `term`, as `view` shows it on a layer of `size`
/// pixels at `scales` pixels of the layer to one of the picture, to
/// `accumulator`, coloured as `colouring` says: each pixel's light the
/// share of it that the lines of each colour cover, counted on the term as
/// a graph, through `tone`.
///
/// Marks past the first eight are framed in further passes, each as long
/// as the first, and what they cover is taken from the rest; so marks of
/// different passes are best not nested.
///
/// # Errors
///
/// Fails if the diagram cannot be framed.
pub(super) fn draw_framed(
    layouter: &mut Layouter,
    (store, term): (&TermStore, TermId),
    view: View,
    (size, scales): ((u32, u32), (f64, f64)),
    colouring: &Colouring<'_>,
    tone: Tone,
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
    let Colouring { plain, marks } = *colouring;
    // Adds what `coverages` covers in `colour`, less what each of `taken`
    // covers.
    let mut add = |coverages: &Coverages, colour: Rgb, taken: &[&Coverages]| {
        for row in 0..height {
            for column in 0..width {
                let (column, row) = (Column::new(column), Row::new(row));
                let Some(coverage) = coverages.get(column, row) else {
                    continue;
                };
                let lit = taken.iter().fold(coverage.lit(), |lit, other| {
                    lit.saturating_sub(other.get(column, row).map_or(0, Coverage::lit))
                });
                if lit == 0 {
                    continue;
                }
                let cover = (lit as f64 / coverage.area() as f64) as f32;
                accumulator.add_cover(column.get(), row.get(), colour, tone.light(cover));
            }
        }
    };
    if marks.is_empty() {
        add(&layouter.frame_coverage(store, term, frame, PixelLimit::DEFAULT)?, plain, &[]);
        return Ok(());
    }
    let mut passes = Vec::new();
    for batch in marks.chunks(MARKS_AT_ONCE) {
        let terms: Vec<TermId> = batch.iter().map(|&(term, _)| term).collect();
        passes.push(layouter.frame_coverage_marked(
            store,
            term,
            frame,
            &terms,
            PixelLimit::DEFAULT,
        )?);
    }
    let later: Vec<&Coverages> = passes[1..].iter().flat_map(|pass| &pass.marks).collect();
    add(&passes[0].rest, plain, &later);
    for (pass, batch) in passes.iter().zip(marks.chunks(MARKS_AT_ONCE)) {
        for (coverages, &(_, colour)) in pass.marks.iter().zip(batch) {
            add(coverages, colour, &[]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pixel_is_coloured_by_the_marks_that_light_it_however_many_they_are() {
        // Ten closed terms side by side, each marked in a colour of its
        // own: two passes, the second's taken from the rest of the first.
        let mut store = TermStore::new();
        let numerals: Vec<String> = (1..=10)
            .map(|count| format!("(λf x. {}x{})", "f (".repeat(count), ")".repeat(count)))
            .collect();
        let text = format!("(λa. a) {}", numerals.join(" "));
        let term = lambda_syntax::named::parse(&text, &mut store).unwrap();
        let marks: Vec<(TermId, Rgb)> = numerals
            .iter()
            .enumerate()
            .map(|(index, numeral)| {
                let numeral = lambda_syntax::named::parse(numeral, &mut store).unwrap();
                let hue = crate::colour::Hue::new(index as f32 * 36.0).unwrap();
                (numeral, Rgb::of_hue(hue))
            })
            .collect();
        let plain = Rgb::grey(0.5);
        let mut layouter = Layouter::new(lambda_diagram::Style::Standard);
        let extent = layouter.extent(&store, term);
        let size = (extent.width as u32, extent.height as u32);
        let view =
            View { left: 0.0, top: 0.0, width: f64::from(size.0), height: f64::from(size.1) };
        let draw = |marks: &[(TermId, Rgb)], layouter: &mut Layouter| {
            let mut accumulator = Accumulator::new(size.0, size.1);
            let colouring = Colouring { plain, marks };
            let shape = (size, (1.0, 1.0));
            draw_framed(
                layouter,
                (&store, term),
                view,
                shape,
                &colouring,
                Tone::LINEAR,
                &mut accumulator,
            )
            .unwrap();
            accumulator
        };
        let all = draw(&marks, &mut layouter);
        let bare = draw(&[], &mut layouter);
        // Every lit pixel of the picture in one colour: its mark's, found
        // marking that alone, or plain.
        let alone: Vec<Accumulator> =
            marks.iter().map(|mark| draw(std::slice::from_ref(mark), &mut layouter)).collect();
        let mut marked = 0;
        for row in 0..size.1 {
            for column in 0..size.0 {
                let (_, cover) = bare.pixel(column, row);
                let (light, seen) = all.pixel(column, row);
                assert_eq!(seen, cover, "{column}, {row}");
                if cover == 0.0 {
                    continue;
                }
                let owner = marks.iter().zip(&alone).find_map(|(&(_, colour), alone)| {
                    let (light, _) = alone.pixel(column, row);
                    (light == [colour.red, colour.green, colour.blue]).then_some(colour)
                });
                marked += usize::from(owner.is_some());
                let colour = owner.unwrap_or(plain);
                assert_eq!(light, [colour.red, colour.green, colour.blue], "{column}, {row}");
            }
        }
        assert!(marked > 0);
    }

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
