//! Lines drawn into an accumulator, each pixel the exact area they cover.

use super::segments::Segment;
use super::tween::Ink;
use crate::colour::Rgb;
use crate::picture::PictureBox;
use crate::raster::Accumulator;

/// How the picture maps onto the accumulator: a pixel of the picture at
/// `(left, top)` of the view is `across` by `down` pixels of the frame.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mapping {
    /// The column of the picture at the left edge of the frame.
    pub left: f64,
    /// The row of the picture at the top edge of the frame.
    pub top: f64,
    /// Frame pixels to a picture pixel, across.
    pub across: f64,
    /// Frame pixels to a picture pixel, down.
    pub down: f64,
}

impl Mapping {
    fn point(self, (x, y): (f64, f64)) -> (f64, f64) {
        ((x - self.left) * self.across, (y - self.top) * self.down)
    }

    fn corners(self, rectangle: PictureBox) -> ((f64, f64), (f64, f64)) {
        (
            self.point((rectangle.left, rectangle.top)),
            self.point((rectangle.right, rectangle.bottom)),
        )
    }
}

fn overlap(first: PictureBox, second: PictureBox) -> Option<PictureBox> {
    let common = PictureBox {
        left: first.left.max(second.left),
        top: first.top.max(second.top),
        right: first.right.min(second.right),
        bottom: first.bottom.min(second.bottom),
    };
    (common.left < common.right && common.top < common.bottom).then_some(common)
}

/// Draws every ink into `accumulator`.
///
/// The inks that stay put are added first, so that each pixel gathers the
/// exact area of the picture that they cover, and their colour; where a
/// line that runs down crosses one that runs across, the two are counted
/// once: the one across is taken away under the other, in the share the
/// other covers. So a picture that stands still is drawn exactly as the
/// union of its lines. Once a pixel of the frame holds more than a pixel
/// of the picture the crossings are left counted twice, which a pixel's
/// cover, taken at most whole, hides. The inks that move are then laid
/// over them, one after another in the order given, each covering what
/// is under it. What lies outside the accumulator is passed over.
pub fn paint(inks: &[Ink], mapping: Mapping, accumulator: &mut Accumulator) {
    let (width, height) = (f64::from(accumulator.width()), f64::from(accumulator.height()));
    let in_view = |rectangle: PictureBox| {
        let ((left, top), (right, bottom)) = mapping.corners(rectangle);
        right > 0.0 && bottom > 0.0 && left < width && top < height
    };
    let still: Vec<(&Ink, PictureBox)> = inks
        .iter()
        .filter(|ink| !ink.moving)
        .filter_map(|ink| ink.segment.rectangle().map(|rectangle| (ink, rectangle)))
        .filter(|&(_, rectangle)| in_view(rectangle))
        .collect();
    for &(ink, rectangle) in &still {
        let (from, to) = mapping.corners(rectangle);
        accumulator.add_rectangle(from, to, ink.colour, ink.opacity);
    }
    if mapping.across >= 1.0 && mapping.down >= 1.0 {
        let mut across: Vec<&(&Ink, PictureBox)> =
            still.iter().filter(|(ink, _)| !ink.segment.vertical()).collect();
        across.sort_by(|first, second| first.1.top.total_cmp(&second.1.top));
        let thickest = across.iter().map(|(_, line)| line.bottom - line.top).fold(0.0, f64::max);
        for (down, line) in still.iter().filter(|(ink, _)| ink.segment.vertical()) {
            let reach = line.top - thickest;
            let first = across.partition_point(|(_, other)| other.top <= reach);
            for (ink, other) in &across[first..] {
                if other.top >= line.bottom {
                    break;
                }
                if let Some(common) = overlap(*other, *line) {
                    let (from, to) = mapping.corners(common);
                    accumulator.add_rectangle(from, to, ink.colour, -ink.opacity * down.opacity);
                }
            }
        }
    }
    for ink in inks.iter().filter(|ink| ink.moving) {
        if in_view(ink.segment.bounds()) {
            lay(ink.segment, mapping, (ink.colour, ink.opacity), accumulator);
        }
    }
}

/// Lays `segment`, a line one picture pixel thick, over what `accumulator`
/// holds: as a rectangle if it runs straight down or across, and
/// otherwise as slices one frame pixel long along the way it runs most,
/// each as thick across that way as the slanted line is.
fn lay(
    segment: Segment,
    mapping: Mapping,
    (colour, opacity): (Rgb, f32),
    accumulator: &mut Accumulator,
) {
    if let Some(rectangle) = segment.rectangle() {
        let (from, to) = mapping.corners(rectangle);
        accumulator.over_rectangle(from, to, colour, opacity);
        return;
    }
    let ((x0, y0), (x1, y1)) = (mapping.point(segment.start), mapping.point(segment.end));
    let (across, down) = (segment.end.0 - segment.start.0, segment.end.1 - segment.start.1);
    let length = across.hypot(down);
    if down.abs() >= across.abs() {
        let half = mapping.across * length / down.abs() / 2.0;
        // Only the slices within the accumulator are laid.
        let (top, bottom) = (y0.min(y1).max(0.0), y0.max(y1).min(f64::from(accumulator.height())));
        let mut row = top;
        while row < bottom {
            let next = (row.floor() + 1.0).min(bottom);
            let x = x0 + (x1 - x0) * ((row + next) / 2.0 - y0) / (y1 - y0);
            accumulator.over_rectangle((x - half, row), (x + half, next), colour, opacity);
            row = next;
        }
    } else {
        let half = mapping.down * length / across.abs() / 2.0;
        let (left, right) = (x0.min(x1).max(0.0), x0.max(x1).min(f64::from(accumulator.width())));
        let mut column = left;
        while column < right {
            let next = (column.floor() + 1.0).min(right);
            let y = y0 + (y1 - y0) * ((column + next) / 2.0 - x0) / (x1 - x0);
            accumulator.over_rectangle((column, y - half), (next, y + half), colour, opacity);
            column = next;
        }
    }
}
