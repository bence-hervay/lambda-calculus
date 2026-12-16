//! A picture too large to draw whole, drawn through a frame: the lines in
//! boxes of the picture counted on the term as a graph, each box drawn
//! on the layer as the share of it the lines light.
//!
//! The lines of a diagram in the standard style lie on cells four
//! columns wide and two rows high from its corner: a variable takes four
//! columns and a binder two rows. Where a pixel of the layer shows more
//! than a pixel of the picture, the boxes are whole cells, as many as
//! cover a pixel of the layer at least, counted from the picture's
//! corner, wherever the view starts; so a box holds the same lines
//! however the camera moves, and a part of the picture whose cells are
//! alike shows the same light on every frame, where boxes that start
//! wherever a pixel of the layer does would count more lines or fewer as
//! the view's phase changes, and shimmer. Where a pixel of the layer
//! shows a pixel of the picture or less, the boxes are pixels of the
//! picture.

use lambda_diagram::{
    Bands, Column, Coverage, Coverages, Dimensions, Error, Frame, Height, Layouter, Lead,
    MarkedCoverages, PixelLimit, Position, Row, ScaleRatio, Skip, Width,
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

/// The columns of a cell of the standard layout's lines, and its rows.
const CELL: (u64, u64) = (4, 2);

/// The side of a box on an axis on which a pixel of the layer shows
/// `footprint` pixels of the picture, and whose cells are `cell` pixels:
/// a pixel of the picture where the footprint is one at most, and
/// otherwise as many whole cells as cover the footprint.
fn box_side(footprint: f64, cell: u64) -> u64 {
    if footprint <= 1.0 {
        1
    } else {
        let cells = (footprint / cell as f64).ceil().min(1e15) as u64;
        cells.max(1) * cell
    }
}

/// The boxes of `side` pixels of the picture, counted from its corner,
/// that a view starting at `view_start` and `length` pixels of the picture
/// long touches: the first, which may lie before the picture, and how
/// many.
fn boxes(view_start: f64, length: f64, side: u64) -> (i64, u64) {
    let side = side as f64;
    let first = (view_start / side).floor();
    let last = ((view_start + length) / side).ceil();
    (first as i64, (last - first).max(0.0) as u64)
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

/// The most marks the diagram's framing takes in one pass over the term,
/// each a set of subterms: lambda-diagram's own limit on
/// `frame_coverage_marked_sets`, which it does not export.
const MARKS_AT_ONCE: usize = 8;

/// Adds the picture of `term`, as `view` shows it on a layer of `size`
/// pixels at `scales` pixels of the layer to one of the picture, to
/// `accumulator`, coloured as `colouring` says: each box of the picture
/// drawn where the layer shows it, its light the share of it that the
/// lines of each colour cover, a whole count of pixels taken on the term
/// as a graph, through `tone`. Where a pixel of the layer shows more than
/// one of the picture, the boxes are whole cells of the layout, counted
/// from the picture's corner, so that what a box counts does not change
/// as the view moves.
///
/// The marks of one colour are one mark of the diagram's, so that a pass
/// over the term frames eight colours, however many subterms each has;
/// where two subterms of a colour share a box, its light is the share of
/// it their lines cover together. Colours past the first eight are framed
/// in further passes, each as long as the first, and what they cover is
/// taken from the rest; so marks of different passes are best not nested.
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
    let sides = (box_side(1.0 / across, CELL.0), box_side(1.0 / down, CELL.1));
    if sides == (1, 1) {
        return draw_pixels(
            layouter,
            (store, term),
            view,
            (size, scales),
            colouring,
            (tone, accumulator),
        );
    }
    // The boxes the view touches, counted from the picture's corner.
    let (first_column, columns) = boxes(view.left, view.width, sides.0);
    let (first_row, rows) = boxes(view.top, view.height, sides.1);
    let limit = u64::from(u32::MAX);
    let (Ok(columns), Ok(rows)) =
        (u32::try_from(columns.min(limit)), u32::try_from(rows.min(limit)))
    else {
        return Ok(());
    };
    if columns == 0 || rows == 0 {
        return Ok(());
    }
    // Boxes before the picture are empty: the frame starts where the
    // picture does, that many boxes in, or skips whole boxes of it.
    let place = |first: i64, side: u64| {
        if first < 0 {
            (0, u32::try_from(first.unsigned_abs()).unwrap_or(u32::MAX))
        } else {
            (first.unsigned_abs() * side, 0)
        }
    };
    let (skip_columns, origin_column) = place(first_column, sides.0);
    let (skip_rows, origin_row) = place(first_row, sides.1);
    let frame = Frame {
        dimensions: Dimensions::new(Width::new(columns), Height::new(rows)),
        horizontal: ScaleRatio::new(1, sides.0).expect("a box has a side"),
        vertical: ScaleRatio::new(1, sides.1).expect("a box has a side"),
        origin: Position { column: Column::new(origin_column), row: Row::new(origin_row) },
        bands: Bands::ONE,
        lead: Lead::NONE,
        skip: Skip { columns: skip_columns, rows: skip_rows },
    };
    // Each box, where the layer shows it.
    let (box_width, box_height) = (sides.0 as f64 * across, sides.1 as f64 * down);
    let layer = (f64::from(width), f64::from(height));
    let corner = |column: u32, row: u32| {
        let left =
            ((first_column + i64::from(column)) as f64 * sides.0 as f64 - view.left) * across;
        let top = ((first_row + i64::from(row)) as f64 * sides.1 as f64 - view.top) * down;
        (left, top)
    };
    let draw = |coverages: &Coverages,
                colour: Rgb,
                taken: &[&Coverages],
                accumulator: &mut Accumulator| {
        for row in 0..rows {
            for column in 0..columns {
                let (left, top) = corner(column, row);
                if left >= layer.0
                    || top >= layer.1
                    || left + box_width <= 0.0
                    || top + box_height <= 0.0
                {
                    continue;
                }
                let at = (Column::new(column), Row::new(row));
                let Some(coverage) = coverages.get(at.0, at.1) else { continue };
                let lit = taken.iter().fold(coverage.lit(), |lit, other| {
                    lit.saturating_sub(other.get(at.0, at.1).map_or(0, Coverage::lit))
                });
                if lit == 0 {
                    continue;
                }
                let cover = (lit as f64 / coverage.area() as f64) as f32;
                let to = (left + box_width, top + box_height);
                accumulator.add_rectangle((left, top), to, colour, tone.light(cover));
            }
        }
    };
    let Colouring { plain, marks } = *colouring;
    if marks.is_empty() {
        let coverages = layouter.frame_coverage(store, term, frame, PixelLimit::DEFAULT)?;
        draw(&coverages, plain, &[], accumulator);
        return Ok(());
    }
    let groups = by_colour(marks);
    let passes = marked_passes(layouter, (store, term), frame, &groups)?;
    let later: Vec<&Coverages> = passes[1..].iter().flat_map(|pass| &pass.marks).collect();
    draw(&passes[0].rest, plain, &later, accumulator);
    for (pass, batch) in passes.iter().zip(groups.chunks(MARKS_AT_ONCE)) {
        for (coverages, (_, colour)) in pass.marks.iter().zip(batch) {
            draw(coverages, *colour, &[], accumulator);
        }
    }
    Ok(())
}

/// `marks` grouped by colour: the subterms of each colour, in the order
/// the colours first come.
fn by_colour(marks: &[(TermId, Rgb)]) -> Vec<(Vec<TermId>, Rgb)> {
    let mut groups: Vec<(Vec<TermId>, Rgb)> = Vec::new();
    for &(term, colour) in marks {
        match groups.iter_mut().find(|(_, known)| *known == colour) {
            Some((terms, _)) => terms.push(term),
            None => groups.push((vec![term], colour)),
        }
    }
    groups
}

/// The passes of the framing that mark `groups`, each a colour's
/// subterms, eight colours at a time.
fn marked_passes(
    layouter: &mut Layouter,
    (store, term): (&TermStore, TermId),
    frame: Frame,
    groups: &[(Vec<TermId>, Rgb)],
) -> Result<Vec<MarkedCoverages>, Error> {
    groups
        .chunks(MARKS_AT_ONCE)
        .map(|batch| {
            let sets: Vec<&[TermId]> = batch.iter().map(|(terms, _)| terms.as_slice()).collect();
            layouter.frame_coverage_marked_sets(store, term, frame, &sets, PixelLimit::DEFAULT)
        })
        .collect()
}

/// Adds the picture as [`draw_framed`] does where a pixel of the layer
/// shows a pixel of the picture or less: every pixel of the layer gets
/// the exact part of its box of the picture that lines cover.
fn draw_pixels(
    layouter: &mut Layouter,
    (store, term): (&TermStore, TermId),
    view: View,
    (size, scales): ((u32, u32), (f64, f64)),
    colouring: &Colouring<'_>,
    (tone, accumulator): (Tone, &mut Accumulator),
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
    let groups = by_colour(marks);
    let passes = marked_passes(layouter, (store, term), frame, &groups)?;
    let later: Vec<&Coverages> = passes[1..].iter().flat_map(|pass| &pass.marks).collect();
    add(&passes[0].rest, plain, &later);
    for (pass, batch) in passes.iter().zip(groups.chunks(MARKS_AT_ONCE)) {
        for (coverages, (_, colour)) in pass.marks.iter().zip(batch) {
            add(coverages, *colour, &[]);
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
        pixels_are_coloured_by_their_marks(10);
        // And in two colours, every other one alike: one pass.
        pixels_are_coloured_by_their_marks(2);
    }

    #[test]
    fn the_marks_of_one_colour_are_one_mark_of_the_diagram_s() {
        let (red, blue, green) = (Rgb::grey(0.2), Rgb::grey(0.4), Rgb::grey(0.6));
        let mut store = TermStore::new();
        let terms: Vec<TermId> = ["λx. x", "λx y. x", "λx y. y", "λf x. f x", "λf x. f (f x)"]
            .iter()
            .map(|text| lambda_syntax::named::parse(text, &mut store).unwrap())
            .collect();
        let marks = [
            (terms[0], red),
            (terms[1], blue),
            (terms[2], red),
            (terms[3], green),
            (terms[4], blue),
        ];
        assert_eq!(
            by_colour(&marks),
            [
                (vec![terms[0], terms[2]], red),
                (vec![terms[1], terms[4]], blue),
                (vec![terms[3]], green)
            ]
        );
        assert!(by_colour(&[]).is_empty());
    }

    /// Checks that ten closed terms side by side, marked in `colours`
    /// colours in turn, colour every lit pixel of the picture as each
    /// marked alone does, or plain.
    fn pixels_are_coloured_by_their_marks(colours: usize) {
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
                let hue = crate::colour::Hue::new((index % colours) as f32 * 36.0).unwrap();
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

    /// The layer `size` pixels shows of `term` through a view of its
    /// picture from `(left, top)`, `scale` pixels of the layer to one of
    /// the picture.
    fn framed(
        store: &TermStore,
        term: TermId,
        (left, top): (f64, f64),
        scale: f64,
        size: (u32, u32),
    ) -> Accumulator {
        let mut layouter = Layouter::new(lambda_diagram::Style::Standard);
        let mut accumulator = Accumulator::new(size.0, size.1);
        let view =
            View { left, top, width: f64::from(size.0) / scale, height: f64::from(size.1) / scale };
        let colouring = Colouring { plain: Rgb::WHITE, marks: &[] };
        draw_framed(
            &mut layouter,
            (store, term),
            view,
            (size, (scale, scale)),
            &colouring,
            Tone::LINEAR,
            &mut accumulator,
        )
        .unwrap();
        accumulator
    }

    #[test]
    fn a_frame_drawn_twice_is_the_same_pixel_for_pixel() {
        let mut store = TermStore::new();
        let term = lambda_syntax::named::parse("λf x. f (f (f (f x)))", &mut store).unwrap();
        for scale in [0.37, 1.0, 1.447] {
            let (one, other) = (
                framed(&store, term, (1.3, 0.6), scale, (40, 30)),
                framed(&store, term, (1.3, 0.6), scale, (40, 30)),
            );
            for row in 0..30 {
                for column in 0..40 {
                    assert_eq!(one.pixel(column, row), other.pixel(column, row), "{scale}");
                }
            }
        }
    }

    #[test]
    fn a_camera_panning_over_lines_alike_everywhere_shows_them_alike_on_every_frame() {
        // Forty binders over forty uses of the outermost: below the first
        // and right of the first use, every cell of four columns and two
        // rows holds a binder's line and a use's line down, five pixels of
        // eight.
        let mut store = TermStore::new();
        let binders: String = (0..40).map(|index| format!("λa{index}. ")).collect();
        let uses = vec!["a0"; 40].join(" ");
        let term = lambda_syntax::named::parse(&format!("{binders}{uses}"), &mut store).unwrap();
        for scale in [0.37, 0.61, 0.23] {
            let mut seen = None;
            // A pan across a cell and a bit, a fraction of a pixel of the
            // picture at a time, and down.
            for frame in 0..24 {
                let start = (8.0 + 0.23 * f64::from(frame), 4.0 + 0.11 * f64::from(frame));
                let layer = framed(&store, term, start, scale, (12, 8));
                for row in 1..7 {
                    for column in 1..11 {
                        let (light, cover) = layer.pixel(column, row);
                        let value = (light[0], cover);
                        let first = *seen.get_or_insert(value);
                        assert!(
                            (value.0 - first.0).abs() < 1e-5 && (value.1 - first.1).abs() < 1e-5,
                            "{scale}: frame {frame} at {column},{row}: {value:?} after {first:?}"
                        );
                    }
                }
            }
            let (light, _) = seen.unwrap();
            assert!((light - 5.0 / 8.0).abs() < 1e-5, "{scale}: {light}");
        }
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
