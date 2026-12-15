//! A view to check a step by: every line that does more than move as it
//! is, framed, with its middle drawn along it where its length changes.

use super::occlusion::rectangle;
use super::paint::Mapping;
use super::tween::Ink;
use crate::colour::Rgb;
use crate::raster::Accumulator;

/// How many pixels of the frame thick a frame and a middle are.
pub const OUTLINE_THICKNESS: f64 = 1.0;

/// Draws, over what `accumulator` holds, a frame in `colour` around every
/// ink of `inks` that is [`changing`](Ink::changing), as `mapping` places
/// it, as opaque as the ink, and, where its length changes in the step, a
/// line through its middle along it: down a line that runs down, across
/// one that runs across. A line too thin to frame is filled.
pub fn outline(inks: &[Ink], colour: Rgb, mapping: Mapping, accumulator: &mut Accumulator) {
    let thick = OUTLINE_THICKNESS;
    for ink in inks.iter().filter(|ink| ink.changing && ink.opacity > 0.0) {
        let ((left, top), (right, bottom)) = if mapping.across >= 1.0 && mapping.down >= 1.0 {
            rectangle(ink, mapping)
        } else {
            mapping.corners(ink.segment().rectangle())
        };
        let mut lay = |from: (f64, f64), to: (f64, f64)| {
            accumulator.over_rectangle(from, to, colour, ink.opacity);
        };
        if right - left <= 2.0 * thick || bottom - top <= 2.0 * thick {
            lay((left, top), (right, bottom));
            continue;
        }
        lay((left, top), (right, top + thick));
        lay((left, bottom - thick), (right, bottom));
        lay((left, top + thick), (left + thick, bottom - thick));
        lay((right - thick, top + thick), (right, bottom - thick));
        if ink.from.length() != ink.to.length() {
            if ink.from.is_down() {
                let middle = (left + right) / 2.0;
                lay((middle - thick / 2.0, top + thick), (middle + thick / 2.0, bottom - thick));
            } else {
                let middle = (top + bottom) / 2.0;
                lay((left + thick, middle - thick / 2.0), (right - thick, middle + thick / 2.0));
            }
        }
    }
}
