//! Lines drawn into an accumulator, each pixel the exact area they cover.

use super::tween::Ink;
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

/// How many pixels of the frame an emphasised line is at least thick
/// across the way it runs.
pub const EMPHASISED_THICKNESS: f64 = 2.0;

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
/// is under it, and last the emphasised inks, in the order given, each
/// at least [`EMPHASISED_THICKNESS`] pixels of the frame thick across the
/// way it runs, about its middle, so that it shows however far out the
/// view is. What lies
/// outside the accumulator is passed over.
pub fn paint(inks: &[Ink], mapping: Mapping, accumulator: &mut Accumulator) {
    let (width, height) = (f64::from(accumulator.width()), f64::from(accumulator.height()));
    let in_view = |rectangle: PictureBox| {
        let ((left, top), (right, bottom)) = mapping.corners(rectangle);
        right > 0.0 && bottom > 0.0 && left < width && top < height
    };
    let still: Vec<(&Ink, PictureBox)> = inks
        .iter()
        .filter(|ink| !ink.moving && !ink.emphasised)
        .map(|ink| (ink, ink.segment.rectangle()))
        .filter(|&(_, rectangle)| in_view(rectangle))
        .collect();
    for &(ink, rectangle) in &still {
        let (from, to) = mapping.corners(rectangle);
        accumulator.add_rectangle(from, to, ink.colour, ink.opacity);
    }
    if mapping.across >= 1.0 && mapping.down >= 1.0 {
        let mut across: Vec<&(&Ink, PictureBox)> =
            still.iter().filter(|(ink, _)| !ink.segment.is_down()).collect();
        across.sort_by(|first, second| first.1.top.total_cmp(&second.1.top));
        let thickest = across.iter().map(|(_, line)| line.bottom - line.top).fold(0.0, f64::max);
        for (down, line) in still.iter().filter(|(ink, _)| ink.segment.is_down()) {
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
    for ink in inks.iter().filter(|ink| ink.moving && !ink.emphasised) {
        let rectangle = ink.segment.rectangle();
        if in_view(rectangle) {
            let (from, to) = mapping.corners(rectangle);
            accumulator.over_rectangle(from, to, ink.colour, ink.opacity);
        }
    }
    for ink in inks.iter().filter(|ink| ink.emphasised) {
        let rectangle = ink.segment.rectangle();
        if in_view(rectangle) {
            let ((mut left, mut top), (mut right, mut bottom)) = mapping.corners(rectangle);
            let widen = |from: &mut f64, to: &mut f64| {
                let missing = EMPHASISED_THICKNESS - (*to - *from);
                if missing > 0.0 {
                    *from -= missing / 2.0;
                    *to += missing / 2.0;
                }
            };
            if ink.segment.is_down() {
                widen(&mut left, &mut right);
            } else {
                widen(&mut top, &mut bottom);
            }
            accumulator.over_rectangle((left, top), (right, bottom), ink.colour, ink.opacity);
        }
    }
}
