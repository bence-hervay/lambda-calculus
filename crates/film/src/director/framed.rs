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
use crate::picture::PictureBox;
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

/// A region a column of a layer meets: the share of the column's width it
/// covers, its rows of the picture and its colour.
#[derive(Clone, Copy)]
struct Met {
    share: f32,
    rows: (f64, f64),
    colour: Rgb,
}

/// How a picture is coloured: each of `marks`, a subterm, in its colour;
/// the rest in the colour of the region it lies in, of `regions`, boxes
/// of the picture side by side; and in `plain` outside them.
pub(super) struct Colouring<'a> {
    pub plain: Rgb,
    pub marks: &'a [(TermId, Rgb)],
    pub regions: &'a [(PictureBox, Rgb)],
}

/// The colours of the regions of a picture, column by column of a layer:
/// for each column the regions it meets, each with the share of the
/// column's width it covers.
struct RegionColours {
    columns: Vec<Vec<Met>>,
    plain: Rgb,
    top: f64,
    down: f64,
}

impl RegionColours {
    /// The regions, boxes of the picture side by side, as `view` shows
    /// them on `width` columns at `across` and `down` pixels to one of the
    /// picture.
    fn new(
        regions: &[(PictureBox, Rgb)],
        plain: Rgb,
        view: View,
        width: u32,
        scales: (f64, f64),
    ) -> Self {
        let (across, down) = scales;
        let mut sorted: Vec<&(PictureBox, Rgb)> = regions.iter().collect();
        sorted.sort_by(|first, second| first.0.left.total_cmp(&second.0.left));
        let columns = (0..width)
            .map(|column| {
                let start = view.left + f64::from(column) / across;
                let end = view.left + f64::from(column + 1) / across;
                let first = sorted.partition_point(|(area, _)| area.right <= start);
                sorted[first..]
                    .iter()
                    .take_while(|(area, _)| area.left < end)
                    .filter_map(|(area, colour)| {
                        let share = (area.right.min(end) - area.left.max(start)) / (end - start);
                        (share > 0.0).then_some(Met {
                            share: share as f32,
                            rows: (area.top, area.bottom),
                            colour: *colour,
                        })
                    })
                    .collect()
            })
            .collect();
        Self { columns, plain, top: view.top, down }
    }

    /// The colour of the lines in a pixel: of the regions the pixel lies
    /// in, by the share of it each covers, and plain for the rest.
    fn at(&self, column: u32, row: u32) -> Rgb {
        let regions = &self.columns[column as usize];
        if regions.is_empty() {
            return self.plain;
        }
        let middle = self.top + (f64::from(row) + 0.5) / self.down;
        let mut colour = Rgb::BLACK;
        let mut rest = 1.0;
        for &Met { share, rows: (top, bottom), colour: region } in regions {
            if (top..bottom).contains(&middle) {
                colour = Rgb {
                    red: colour.red + region.red * share,
                    green: colour.green + region.green * share,
                    blue: colour.blue + region.blue * share,
                };
                rest -= share;
            }
        }
        let rest = rest.max(0.0);
        Rgb {
            red: colour.red + self.plain.red * rest,
            green: colour.green + self.plain.green * rest,
            blue: colour.blue + self.plain.blue * rest,
        }
    }
}

/// Adds the picture of `term`, as `view` shows it on a layer of `size`
/// pixels at `scales` pixels of the layer to one of the picture, to
/// `accumulator`: each of `marks`, a subterm and a colour, in its colour
/// wherever it occurs, the innermost where marks nest; the rest in the
/// colour of the region it lies in, of `regions`, boxes of the picture
/// side by side, and in `plain` outside them; each pixel's light the share
/// its lines cover, through `tone`.
///
/// # Errors
///
/// Fails if the diagram cannot be framed, or on more than eight marks.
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
    let Colouring { plain, marks, regions } = *colouring;
    let regions =
        (!regions.is_empty()).then(|| RegionColours::new(regions, plain, view, width, scales));
    let mut add = |coverages: &Coverages, colour: Option<Rgb>| {
        for row in 0..height {
            for column in 0..width {
                let Some(coverage) = coverages.get(Column::new(column), Row::new(row)) else {
                    continue;
                };
                if coverage.lit() == 0 {
                    continue;
                }
                let cover = (coverage.lit() as f64 / coverage.area() as f64) as f32;
                let colour = match (colour, &regions) {
                    (Some(colour), _) => colour,
                    (None, Some(regions)) => regions.at(column, row),
                    (None, None) => plain,
                };
                accumulator.add_cover(column, row, colour, tone.light(cover));
            }
        }
    };
    if marks.is_empty() {
        add(&layouter.frame_coverage(store, term, frame, PixelLimit::DEFAULT)?, None);
        return Ok(());
    }
    let terms: Vec<TermId> = marks.iter().map(|&(term, _)| term).collect();
    let marked = layouter.frame_coverage_marked(store, term, frame, &terms, PixelLimit::DEFAULT)?;
    add(&marked.rest, None);
    for (coverages, &(_, colour)) in marked.marks.iter().zip(marks) {
        add(coverages, Some(colour));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pixel_takes_the_colours_of_the_regions_it_lies_in_by_their_share() {
        let (plain, red) = (Rgb::grey(0.5), Rgb::of_hue(crate::colour::Hue::new(0.0).unwrap()));
        let regions = [(PictureBox { left: 0.0, top: 0.0, right: 1.0, bottom: 10.0 }, red)];
        let view = View { left: 0.0, top: 0.0, width: 4.0, height: 20.0 };
        // Two pixels across, each two columns of the picture; the region
        // covers half of the first.
        let colours = RegionColours::new(&regions, plain, view, 2, (0.5, 1.0));
        let half = colours.at(0, 0);
        assert!((half.red - (red.red + plain.red) / 2.0).abs() < 1e-6);
        assert!((half.green - (red.green + plain.green) / 2.0).abs() < 1e-6);
        // Below the region, and beside it, the plain colour.
        assert_eq!(colours.at(0, 15), plain);
        assert_eq!(colours.at(1, 0), plain);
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
