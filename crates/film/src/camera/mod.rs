//! Cameras: which part of a picture a layer shows, and how that changes.
//!
//! A [`View`] is a box of the picture, in its pixels; the layer shows it
//! stretched to its own rectangle, with a scale of its own on each axis.
//! [`fit`] finds the view that shows a target with a margin, keeping its
//! proportions or squeezing it; [`centred`] the view that shows a target
//! as large as fits in a room, at one scale across and down unless that
//! leaves it a thread, in its middle; [`glide`] moves from one view to
//! another keeping a point of the picture on a straight path across the
//! screen; [`between`] moves from one view to
//! another as a zoom about the point that stays put, so that a target
//! deep inside a view grows where it is instead of sliding out of the
//! frame; [`follow`] eases a view towards a target that moves.

mod framing;
mod moving;

pub use self::framing::{LARGEST_PIXEL, LEAST_ACROSS, LEAST_DOWN, actual, centred, fit, top};
pub use self::moving::{FOLLOWED_AT_ONCE, between, follow, glide, settled};
use crate::raster::ScreenRect;

/// The part of a picture a layer shows, in pixels of the picture.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct View {
    /// The left edge.
    pub left: f64,
    /// The top edge.
    pub top: f64,
    /// The width, more than 0.
    pub width: f64,
    /// The height, more than 0.
    pub height: f64,
}

impl View {
    /// The view of `outer` that shows on its part `inner` what this view
    /// shows on all of `inner`, at the same scales: a picture fitted to a
    /// part of a layer, the rest of the layer showing what is around it.
    #[must_use]
    pub fn extended(self, inner: ScreenRect, outer: ScreenRect) -> Self {
        let (across, down) = self.scales(inner);
        Self {
            left: self.left - (inner.left - outer.left) / across,
            top: self.top - (inner.top - outer.top) / down,
            width: outer.width / across,
            height: outer.height / down,
        }
    }

    /// The pixels of the layer to a pixel of the picture, across and down.
    #[must_use]
    pub fn scales(self, screen: ScreenRect) -> (f64, f64) {
        (screen.width / self.width, screen.height / self.height)
    }

    fn centre(self) -> (f64, f64) {
        (self.left + self.width / 2.0, self.top + self.height / 2.0)
    }

    fn centred(centre: (f64, f64), width: f64, height: f64) -> Self {
        Self { left: centre.0 - width / 2.0, top: centre.1 - height / 2.0, width, height }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const SCREEN: ScreenRect =
        ScreenRect { left: 0.0, top: 0.0, width: 1920.0, height: 1080.0 };

    pub(super) fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn an_extended_view_keeps_its_scales_and_puts_the_picture_on_its_part() {
        let outer = ScreenRect { left: 100.0, top: 50.0, width: 400.0, height: 300.0 };
        let inner = ScreenRect { left: 100.0, top: 50.0, width: 400.0, height: 240.0 };
        let view = View { left: 10.0, top: 20.0, width: 200.0, height: 120.0 };
        let extended = view.extended(inner, outer);
        assert_eq!(extended.scales(outer), view.scales(inner));
        assert_eq!((extended.left, extended.top), (10.0, 20.0));
        assert_eq!(extended.height, 150.0);
        let lower = ScreenRect { top: 110.0, ..inner };
        assert_eq!(view.extended(lower, outer).top, 20.0 - 60.0 / 2.0);
    }
}
