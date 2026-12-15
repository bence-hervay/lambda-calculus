//! Lines drawn into an accumulator, each pixel the exact area they cover.

use super::crossings::{Crossing, crossings};
use super::occlusion::paint_occluded;
use super::segments::Segment;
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

    pub(super) fn corners(self, rectangle: PictureBox) -> ((f64, f64), (f64, f64)) {
        (
            self.point((rectangle.left, rectangle.top)),
            self.point((rectangle.right, rectangle.bottom)),
        )
    }

    /// The corners of `rectangle` on the frame, each on the edge of a
    /// pixel: the nearest to where the picture's grid, scaled, puts it,
    /// less the whole pixels the view is moved by. So the lines of a
    /// picture keep their places among themselves as the view moves, and
    /// the whole moves by whole pixels.
    pub(super) fn snapped(self, rectangle: PictureBox) -> ((f64, f64), (f64, f64)) {
        let (left, top) = ((self.left * self.across).round(), (self.top * self.down).round());
        let column = |x: f64| (x * self.across).round() - left;
        let row = |y: f64| (y * self.down).round() - top;
        (
            (column(rectangle.left), row(rectangle.top)),
            (column(rectangle.right), row(rectangle.bottom)),
        )
    }
}

/// How many pixels of the frame an emphasised line is at least thick
/// across the way it runs.
pub const EMPHASISED_THICKNESS: f64 = 2.0;

/// Draws every ink into `accumulator`.
///
/// Where a pixel of the picture is at least a pixel of the frame, every
/// line rests on whole pixels of the frame and moves between its rests,
/// and every part of a pixel shows the lines over it laid one over
/// another in the order given, and last the emphasised ones in the order
/// given: so a picture at rest is drawn in its colours alone, a line laid
/// exactly over another hides it whole, and lines that meet leave no seam.
///
/// Further out, the inks that stay put are added, so that each pixel
/// gathers the exact area of the picture that they cover, and their
/// colour: where two of them cross, the pixel they share counted once, in
/// the later one's colour. The inks that move are then laid over them, one
/// after another in the order given, each covering what is under it, and
/// last the emphasised inks, in the order given.
///
/// An emphasised ink is at least [`EMPHASISED_THICKNESS`] pixels of the
/// frame thick across the way it runs, about its middle, so that it shows
/// however far out the view is. What lies outside the accumulator is
/// passed over.
pub fn paint(inks: &[Ink], mapping: Mapping, accumulator: &mut Accumulator) {
    if mapping.across >= 1.0 && mapping.down >= 1.0 {
        paint_occluded(inks, mapping, accumulator);
        return;
    }
    let (width, height) = (f64::from(accumulator.width()), f64::from(accumulator.height()));
    let in_view = |rectangle: PictureBox| {
        let ((left, top), (right, bottom)) = mapping.corners(rectangle);
        right > 0.0 && bottom > 0.0 && left < width && top < height
    };
    let resting: Vec<&Ink> = inks.iter().filter(|ink| !ink.moving() && !ink.emphasised).collect();
    for ink in &resting {
        let rectangle = ink.segment().rectangle();
        if in_view(rectangle) {
            let (from, to) = mapping.corners(rectangle);
            accumulator.add_rectangle(from, to, ink.colour, ink.opacity);
        }
    }
    // Where two of them cross, the picture has one pixel, the later
    // line's: what the earlier added there is taken back, as much as the
    // later covers it.
    let segments: Vec<Segment> = resting.iter().map(|ink| ink.segment()).collect();
    for Crossing { under, over, shared } in crossings(&segments) {
        let (under, over) = (resting[under], resting[over]);
        if in_view(shared) {
            let (from, to) = mapping.corners(shared);
            let taken = under.opacity.min(1.0) * over.opacity.min(1.0);
            accumulator.add_rectangle(from, to, under.colour, -taken);
        }
    }
    for ink in inks.iter().filter(|ink| ink.moving() && !ink.emphasised) {
        let rectangle = ink.segment().rectangle();
        if in_view(rectangle) {
            let (from, to) = mapping.corners(rectangle);
            accumulator.over_rectangle(from, to, ink.colour, ink.opacity);
        }
    }
    for ink in inks.iter().filter(|ink| ink.emphasised) {
        let segment = ink.segment();
        let rectangle = segment.rectangle();
        if in_view(rectangle) {
            let ((mut left, mut top), (mut right, mut bottom)) = mapping.corners(rectangle);
            if segment.is_down() {
                widened(&mut left, &mut right);
            } else {
                widened(&mut top, &mut bottom);
            }
            accumulator.over_rectangle((left, top), (right, bottom), ink.colour, ink.opacity);
        }
    }
}

/// Widens the span from `from` to `to` about its middle to at least
/// [`EMPHASISED_THICKNESS`].
pub(super) fn widened(from: &mut f64, to: &mut f64) {
    let missing = EMPHASISED_THICKNESS - (*to - *from);
    if missing > 0.0 {
        *from -= missing / 2.0;
        *to += missing / 2.0;
    }
}
