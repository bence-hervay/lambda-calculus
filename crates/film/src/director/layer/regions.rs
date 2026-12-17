//! The regions of a run's term a camera frames and a card flies to.

use crate::camera::View;
use crate::motion::Mapping;
use crate::picture::PictureBox;

/// The places at most at which a region of a run's term is found.
pub(super) const REGION_OCCURRENCES: u32 = 4;

/// Of `pieces`, boxes in the picture, the widest in the picture, seen
/// on a layer of `size` pixels through `mapping`, in the layer's pixels:
/// the part of it on the layer, or if none is, the edge or corner of the
/// layer nearest it; and whether it is in view. Widest in the picture, not
/// on the layer, so that whatever flies to it while the camera moves keeps
/// to one piece; and every side kept to the layer, not cut off, so that
/// where it is seen moves as the camera does, from the edge it comes in
/// at onto it. None if there are no pieces.
pub(super) fn widest_on_layer(
    pieces: impl Iterator<Item = PictureBox>,
    mapping: Mapping,
    (width, height): (u32, u32),
) -> Option<(PictureBox, bool)> {
    let (width, height) = (f64::from(width), f64::from(height));
    let piece = pieces.max_by(|first, second| {
        (first.right - first.left).total_cmp(&(second.right - second.left))
    })?;
    let seen = PictureBox {
        left: ((piece.left - mapping.left) * mapping.across).clamp(0.0, width),
        top: ((piece.top - mapping.top) * mapping.down).clamp(0.0, height),
        right: ((piece.right - mapping.left) * mapping.across).clamp(0.0, width),
        bottom: ((piece.bottom - mapping.top) * mapping.down).clamp(0.0, height),
    };
    Some((seen, seen.right > seen.left && seen.bottom > seen.top))
}

/// The band of `regions` a camera on them frames. The regions, each
/// counted only to four times the height most of them have, so that one
/// deep region neither flattens the rest nor bridges two bands, are grouped
/// by their rows, a region joining the band above it if it starts less than
/// that band's height below it. Of the bands that hold at least a quarter
/// of the width the widest holds, the one whose middle row is nearest
/// `held`, the middle of the band framed last, is framed, so that the
/// camera stays on one band while parts move between bands; with nothing
/// held, the widest.
pub(super) fn widest_band(regions: &[PictureBox], held: Option<f64>) -> Option<PictureBox> {
    let mut heights: Vec<f64> = regions.iter().map(|area| area.bottom - area.top).collect();
    heights.sort_by(f64::total_cmp);
    let most = 4.0 * heights.get(heights.len() / 2)?;
    let mut areas: Vec<PictureBox> = regions
        .iter()
        .map(|&area| PictureBox { bottom: area.bottom.min(area.top + most), ..area })
        .collect();
    areas.sort_by(|first, second| first.top.total_cmp(&second.top));
    // Each band: the box around it and the width it holds.
    let mut bands: Vec<(PictureBox, f64)> = Vec::new();
    for area in areas {
        let width = area.right - area.left;
        match bands.last_mut() {
            Some((band, holds)) if area.top < band.bottom + (band.bottom - band.top) => {
                *band = band.union(area);
                *holds += width;
            }
            _ => bands.push((area, width)),
        }
    }
    let widest = bands.iter().map(|&(_, holds)| holds).fold(0.0, f64::max);
    let chosen = match held {
        Some(middle) => bands.iter().filter(|&&(_, holds)| 4.0 * holds >= widest).min_by(
            |(first, _), (second, _)| {
                let distance = |band: &PictureBox| ((band.top + band.bottom) / 2.0 - middle).abs();
                distance(first).total_cmp(&distance(second))
            },
        ),
        None => bands.iter().max_by(|first, second| first.1.total_cmp(&second.1)),
    };
    chosen.map(|&(band, _)| band)
}

/// The part of `area` that `view` shows, or all of it if the view shows
/// none of it.
pub(super) fn in_view(area: PictureBox, view: View) -> PictureBox {
    let shown = PictureBox {
        left: area.left.max(view.left),
        top: area.top.max(view.top),
        right: area.right.min(view.left + view.width),
        bottom: area.bottom.min(view.top + view.height),
    };
    if shown.left < shown.right && shown.top < shown.bottom { shown } else { area }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(left: f64, top: f64, right: f64, bottom: f64) -> PictureBox {
        PictureBox { left, top, right, bottom }
    }

    #[test]
    fn a_camera_on_regions_frames_the_band_that_holds_most_of_them() {
        let regions = [
            area(0.0, 0.0, 10.0, 2.0),
            area(10.0, 0.0, 20.0, 3.0),
            area(0.0, 100.0, 100.0, 104.0),
            area(100.0, 102.0, 150.0, 110.0),
        ];
        // The band at the top holds 20 columns, the one below 150.
        assert_eq!(widest_band(&regions, None), Some(area(0.0, 100.0, 150.0, 110.0)));
        // A region starting within a band's height below it joins it.
        let near = [area(0.0, 0.0, 10.0, 4.0), area(10.0, 6.0, 20.0, 12.0)];
        assert_eq!(widest_band(&near, None), Some(area(0.0, 0.0, 20.0, 12.0)));
        // One deep region counts to four times the band's usual height.
        let deep =
            [area(0.0, 0.0, 10.0, 2.0), area(10.0, 0.0, 20.0, 2.0), area(20.0, 0.0, 30.0, 100.0)];
        assert_eq!(widest_band(&deep, None), Some(area(0.0, 0.0, 30.0, 8.0)));
        // Nor does it bridge two bands.
        let bridge =
            [area(0.0, 0.0, 10.0, 2.0), area(10.0, 0.0, 20.0, 100.0), area(0.0, 90.0, 30.0, 92.0)];
        assert_eq!(widest_band(&bridge, None), Some(area(0.0, 90.0, 30.0, 92.0)));
        assert_eq!(widest_band(&[], None), None);
    }

    #[test]
    fn a_camera_on_regions_keeps_the_band_nearest_its_last_while_it_holds_a_quarter() {
        // The band near the last holds 10 columns, the other 30: kept,
        // though it has moved.
        let kept = [area(0.0, 20.0, 10.0, 22.0), area(0.0, 90.0, 30.0, 92.0)];
        assert_eq!(widest_band(&kept, Some(1.0)), Some(area(0.0, 20.0, 10.0, 22.0)));
        // The band near the last holds 10 columns, the other 50: left.
        let left = [area(0.0, 0.0, 10.0, 2.0), area(0.0, 90.0, 50.0, 92.0)];
        assert_eq!(widest_band(&left, Some(1.0)), Some(area(0.0, 90.0, 50.0, 92.0)));
    }

    #[test]
    fn a_card_flies_to_its_region_s_widest_piece_or_the_edge_it_comes_in_at() {
        let area = |left, top, right, bottom| PictureBox { left, top, right, bottom };
        // A view of columns 100 to 200 and rows 0 to 50 on 200 by 100 pixels.
        let mapping = Mapping { left: 100.0, top: 0.0, across: 2.0, down: 2.0 };
        let pieces = [
            area(0.0, 0.0, 90.0, 10.0),
            area(150.0, 10.0, 165.0, 20.0),
            area(180.0, 40.0, 400.0, 80.0),
        ];
        let seen = widest_on_layer(pieces.into_iter(), mapping, (200, 100));
        assert_eq!(seen, Some((area(160.0, 80.0, 200.0, 100.0), true)));
        // A piece out of view is seen at the edge of the layer nearest it,
        // on the rows it would be on.
        let seen = widest_on_layer(pieces[..1].iter().copied(), mapping, (200, 100));
        assert_eq!(seen, Some((area(0.0, 0.0, 0.0, 20.0), false)));
        // A wider piece out of view is not given up for one in view, which
        // would show wider only until the camera moved.
        let wider = [pieces[1], area(300.0, 0.0, 900.0, 10.0)];
        let seen = widest_on_layer(wider.into_iter(), mapping, (200, 100));
        assert_eq!(seen, Some((area(200.0, 0.0, 200.0, 20.0), false)));
        assert_eq!(widest_on_layer(std::iter::empty(), mapping, (200, 100)), None);
    }
}
