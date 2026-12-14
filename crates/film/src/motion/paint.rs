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
    fn corners(self, rectangle: PictureBox) -> ((f64, f64), (f64, f64)) {
        (
            ((rectangle.left - self.left) * self.across, (rectangle.top - self.top) * self.down),
            (
                (rectangle.right - self.left) * self.across,
                (rectangle.bottom - self.top) * self.down,
            ),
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

/// Adds every ink to `accumulator`, so that each pixel gathers the exact
/// area of the picture that lines cover in it, and their colour.
///
/// Where a line that runs down crosses one that runs across, the two are
/// counted once: the one across is taken away under the other, in the
/// share the other covers. So a picture that stands still is drawn exactly
/// as the union of its lines.
pub fn paint(inks: &[Ink], mapping: Mapping, accumulator: &mut Accumulator) {
    for ink in inks {
        let (from, to) = mapping.corners(ink.rectangle);
        accumulator.add_rectangle(from, to, ink.colour, ink.opacity);
    }
    let mut across: Vec<&Ink> = inks.iter().filter(|ink| !ink.vertical).collect();
    across.sort_by(|first, second| first.rectangle.top.total_cmp(&second.rectangle.top));
    let thickest =
        across.iter().map(|ink| ink.rectangle.bottom - ink.rectangle.top).fold(0.0, f64::max);
    for down in inks.iter().filter(|ink| ink.vertical) {
        let reach = down.rectangle.top - thickest;
        let first = across.partition_point(|ink| ink.rectangle.top <= reach);
        for ink in &across[first..] {
            if ink.rectangle.top >= down.rectangle.bottom {
                break;
            }
            if let Some(common) = overlap(ink.rectangle, down.rectangle) {
                let (from, to) = mapping.corners(common);
                accumulator.add_rectangle(from, to, ink.colour, -ink.opacity * down.opacity);
            }
        }
    }
}
