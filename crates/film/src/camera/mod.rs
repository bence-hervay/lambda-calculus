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

use crate::picture::PictureBox;
use crate::raster::ScreenRect;
use crate::storyboard::Fit;
use crate::time::Easing;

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

/// The largest scale a fit uses unless told otherwise: a pixel of the
/// picture at most this part of the height of the layer.
pub const LARGEST_PIXEL: f64 = 1.0 / 24.0;

/// The view in which `target` fills `screen` less `margin` of it on each
/// side, as `fit` says: with its proportions kept, or squeezed along one
/// axis by at most the factor given, so that a picture far wider than high
/// fills more of the layer. A pixel of the picture is drawn at most
/// [`LARGEST_PIXEL`] of the layer's height. At its actual size, see
/// [`actual`].
#[must_use]
pub fn fit(target: PictureBox, screen: ScreenRect, fit: Fit, margin: f64) -> View {
    let width = (target.right - target.left).max(1.0);
    let height = (target.bottom - target.top).max(1.0);
    let room = 1.0 - 2.0 * margin;
    let across = screen.width * room / width;
    let down = screen.height * room / height;
    let largest = screen.height * LARGEST_PIXEL;
    let (across, down) = match fit {
        Fit::Actual => return actual(target, screen, margin),
        Fit::Top(part) => return top(target, screen, part, margin),
        Fit::Keep => {
            let scale = across.min(down).min(largest);
            (scale, scale)
        }
        Fit::Squeeze(at_most) => {
            let (across, down) = (across.min(largest), down.min(largest));
            if across > down * at_most {
                (down * at_most, down)
            } else if down > across * at_most {
                (across, across * at_most)
            } else {
                (across, down)
            }
        }
    };
    let centre = ((target.left + target.right) / 2.0, (target.top + target.bottom) / 2.0);
    View::centred(centre, screen.width / across, screen.height / down)
}

/// The view in which `part` of the height of `target`, from its top,
/// fills the height of `screen` within `margin` of it, top and bottom, its
/// proportions kept, and the target's left stands that margin of the
/// screen's height in from the screen's left.
#[must_use]
pub fn top(target: PictureBox, screen: ScreenRect, part: f64, margin: f64) -> View {
    let height = ((target.bottom - target.top) * part).max(1.0);
    let room = screen.height * margin;
    let scale = (screen.height - 2.0 * room) / height;
    View {
        left: target.left - room / scale,
        top: target.top - room / scale,
        width: screen.width / scale,
        height: screen.height / scale,
    }
}

/// The view in which a pixel of the picture is a pixel of `screen`: along
/// each axis, the middle of `target` on the screen's if the target fits
/// within `margin` of the screen on either side, and otherwise its start,
/// its left or its top, that margin in from the screen's, so that what it
/// shows first is in view. The view starts a whole number of pixels from
/// the target, so that a target on whole pixels is drawn on whole pixels.
#[must_use]
pub fn actual(target: PictureBox, screen: ScreenRect, margin: f64) -> View {
    let start = |(from, to): (f64, f64), length: f64| {
        let room = length * (1.0 - 2.0 * margin);
        let inset = if to - from <= room { (length - (to - from)) / 2.0 } else { length * margin };
        from - inset.round()
    };
    View {
        left: start((target.left, target.right), screen.width),
        top: start((target.top, target.bottom), screen.height),
        width: screen.width,
        height: screen.height,
    }
}

/// One axis of a view: where it starts and how long it is.
fn axis_between(from: (f64, f64), to: (f64, f64), amount: f64) -> (f64, f64) {
    let (from_start, from_length) = from;
    let (to_start, to_length) = to;
    let ratio = to_length / from_length;
    let length = from_length * ratio.powf(amount);
    if (ratio.ln()).abs() < 1e-6 {
        return (from_start + (to_start - from_start) * amount, length);
    }
    // The point at the same place in both views stays put: a zoom about it.
    let fixed = (from_start * to_length - to_start * from_length) / (to_length - from_length);
    let start = fixed - (fixed - from_start) * length / from_length;
    (start, length)
}

/// The view `amount` of the way from `from` to `to`, from 0 to 1: on each
/// axis a zoom about the point that is at the same place in both, its
/// length changing as a power, so that a zoom by a million takes as long
/// for each factor of ten.
#[must_use]
pub fn between(from: View, to: View, amount: f64) -> View {
    let amount = amount.clamp(0.0, 1.0);
    let (left, width) = axis_between((from.left, from.width), (to.left, to.width), amount);
    let (top, height) = axis_between((from.top, from.height), (to.top, to.height), amount);
    View { left, top, width, height }
}

/// The view `amount` of the way from `from` to `to`, from 0 to 1, that
/// keeps `focus`, a point of the picture, on a straight path across the
/// screen from where `from` shows it to where `to` does, as its width and
/// its height each change as a power: its scales across and down change
/// each by its own factor, the same in every equal part of the way.
#[must_use]
pub fn glide(from: View, to: View, focus: (f64, f64), amount: f64) -> View {
    let amount = amount.clamp(0.0, 1.0);
    let width = from.width * (to.width / from.width).powf(amount);
    let height = from.height * (to.height / from.height).powf(amount);
    // Where the focus is across and down the view, as a part of it.
    let part = |start: f64, length: f64, at: f64| (at - start) / length;
    let across = part(from.left, from.width, focus.0)
        + (part(to.left, to.width, focus.0) - part(from.left, from.width, focus.0)) * amount;
    let down = part(from.top, from.height, focus.1)
        + (part(to.top, to.height, focus.1) - part(from.top, from.height, focus.1)) * amount;
    View { left: focus.0 - across * width, top: focus.1 - down * height, width, height }
}

/// The view `current` becomes after `elapsed` seconds of following
/// `target` with the time constant `constant`: what is left of the way, in
/// the centre and in the logarithm of the size, shrinks by `e` every
/// `constant` seconds. A target apart from the view, neither holding its
/// middle nor having its own middle in it, is cut to, not swept to through
/// all that lies between: a picture that grows on one side carries what
/// the camera looks at away in a frame. A target that has grown around the
/// view, or shrunk within it, is followed.
#[must_use]
pub fn follow(current: View, target: View, elapsed: f64, constant: f64) -> View {
    let (from, to) = (current.centre(), target.centre());
    let holds = |view: View, (x, y): (f64, f64)| {
        (view.left..=view.left + view.width).contains(&x)
            && (view.top..=view.top + view.height).contains(&y)
    };
    if constant <= 0.0 || !(holds(current, to) || holds(target, from)) {
        return target;
    }
    let amount = 1.0 - (-elapsed / constant).exp();
    let centre = (from.0 + (to.0 - from.0) * amount, from.1 + (to.1 - from.1) * amount);
    let width = current.width * (target.width / current.width).powf(amount);
    let height = current.height * (target.height / current.height).powf(amount);
    View::centred(centre, width, height)
}

/// The least part of its room's width that [`centred`] fills.
pub const LEAST_ACROSS: f64 = 1.0 / 8.0;

/// The least part of its room's height that [`centred`] fills.
pub const LEAST_DOWN: f64 = 1.0 / 4.0;

/// The view that draws `wanted`, a box of the picture, as large as fits in
/// `room`, a part of `screen`, at one scale across and down, but a pixel of
/// the picture no larger than `largest` of the height of `screen`; then
/// stretched across if it fills less than [`LEAST_ACROSS`] of the room's
/// width, and down if it fills less than [`LEAST_DOWN`] of its height, to
/// fill that much, a pixel still no larger, so that a picture far wider
/// than high, or higher than wide, is not drawn as a thread, while any
/// other keeps its proportions; with its middle on the middle of `room`.
/// The view, and its scales across and down: screen pixels to a pixel of
/// the picture.
#[must_use]
pub fn centred(
    wanted: PictureBox,
    (room, screen): (ScreenRect, ScreenRect),
    largest: f64,
) -> (View, (f64, f64)) {
    let size = ((wanted.right - wanted.left).max(1.0), (wanted.bottom - wanted.top).max(1.0));
    let largest = screen.height * largest;
    let scale = (room.width / size.0).min(room.height / size.1).min(largest);
    let across = scale.max(room.width * LEAST_ACROSS / size.0).min(largest);
    let down = scale.max(room.height * LEAST_DOWN / size.1).min(largest);
    let middle =
        (room.left + room.width / 2.0 - screen.left, room.top + room.height / 2.0 - screen.top);
    let centre = ((wanted.left + wanted.right) / 2.0, (wanted.top + wanted.bottom) / 2.0);
    let view = View {
        left: centre.0 - middle.0 / across,
        top: centre.1 - middle.1 / down,
        width: screen.width / across,
        height: screen.height / down,
    };
    (view, (across, down))
}

/// The most by which a camera that settles lets the size it fits change
/// at once, from one frame to the next, as a factor: a picture whose size
/// changes by no more is fitted as it is on every frame, and only what a
/// change goes beyond it by is eased. A run's term changes its height by
/// up to about fourteen times from one frame to the next many times a
/// second as it is reduced, its shape staying much the same; filled on
/// every frame, its shape stays steady on the screen, where a camera that
/// eased those changes would hold it small after each and grow it back.
pub const FOLLOWED_AT_ONCE: f64 = 16.0;

/// The size a camera fits on a frame of a picture whose size can change
/// at once from one frame to the next, so that its view never jumps by
/// more than [`FOLLOWED_AT_ONCE`]: on each axis, the largest, over the
/// frames `around` it, each given by how many frames away it is and its
/// size, of `own`, the frame's own size, times what that frame's size is
/// greater than `own` by beyond [`FOLLOWED_AT_ONCE`], as a ratio, to the
/// power of a smootherstep of how near it is, none at `window` frames and
/// beyond. Never less than `own`, so that nothing of the picture is cut
/// off: after the size shrinks at once by more than that, the camera
/// follows that much at once and settles on the rest over the window;
/// before it grows by more, the camera starts to widen a window ahead.
#[must_use]
pub fn settled(own: (f64, f64), around: &[(u32, (f64, f64))], window: u32) -> (f64, f64) {
    if window == 0 {
        return own;
    }
    let blended = |own: f64, other: f64, distance: u32| {
        let near = 1.0 - Easing::Smoother.apply(f64::from(distance) / f64::from(window));
        let beyond = (other.max(1.0) / own.max(1.0) / FOLLOWED_AT_ONCE).max(1.0);
        own.max(1.0) * beyond.powf(near)
    };
    around.iter().fold(own, |(width, height), &(distance, (across, down))| {
        (width.max(blended(own.0, across, distance)), height.max(blended(own.1, down, distance)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: ScreenRect = ScreenRect { left: 0.0, top: 0.0, width: 1920.0, height: 1080.0 };

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn a_squeezed_picture_is_squeezed_by_its_factor_at_most() {
        // 40000 wide and 40 high: squeezed 40 times it fills the width and
        // a few rows.
        let wide = PictureBox { left: 0.0, top: 0.0, right: 40_000.0, bottom: 40.0 };
        let (across, down) = fit(wide, SCREEN, Fit::Squeeze(40.0), 0.0).scales(SCREEN);
        assert!(close(40_000.0 * across, SCREEN.width) && close(down, 40.0 * across));
        // Nor past its largest pixel.
        let small = PictureBox { left: 0.0, top: 0.0, right: 100.0, bottom: 1.0 };
        let view = fit(small, SCREEN, Fit::Squeeze(4.0), 0.0);
        assert!(close(view.scales(SCREEN).1, SCREEN.height * LARGEST_PIXEL));
    }

    #[test]
    fn a_glide_keeps_its_focus_on_a_straight_path_as_each_scale_changes_by_its_own_factor() {
        // From the whole of a picture a million wide and a thousand high,
        // stretched, to a box of it 300 × 100 in the middle of the screen.
        let from = View { left: 0.0, top: 0.0, width: 1_000_000.0, height: 1000.0 };
        let to = View { left: 600_000.0, top: 400.0, width: 400.0, height: 225.0 };
        let focus = (600_200.0, 512.5);
        assert_eq!(glide(from, to, focus, 0.0), from);
        let end = glide(from, to, focus, 1.0);
        assert!(close(end.left, to.left) && close(end.top, to.top));
        assert!(close(end.width, to.width) && close(end.height, to.height));
        let screen =
            |view: View| ((focus.0 - view.left) / view.width, (focus.1 - view.top) / view.height);
        let (start, finish) = (screen(from), screen(to));
        for amount in [0.25, 0.5, 0.75] {
            let view = glide(from, to, focus, amount);
            // The focus a straight part of the way across the screen.
            let (x, y) = screen(view);
            assert!(close(x, start.0 + (finish.0 - start.0) * amount), "{amount}");
            assert!(close(y, start.1 + (finish.1 - start.1) * amount), "{amount}");
            // Each scale as far by its logarithm.
            assert!(close(view.width, from.width * (to.width / from.width).powf(amount)));
            assert!(close(view.height, from.height * (to.height / from.height).powf(amount)));
        }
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

    /// Whether `view`, shown on `screen`, puts `wanted` within `room`.
    fn shows_within(view: View, wanted: PictureBox, room: ScreenRect) -> bool {
        let (across, down) = view.scales(SCREEN);
        let (left, top) = ((wanted.left - view.left) * across, (wanted.top - view.top) * down);
        let (right, bottom) =
            ((wanted.right - view.left) * across, (wanted.bottom - view.top) * down);
        let slack = 1e-6;
        left >= room.left - slack
            && top >= room.top - slack
            && right <= room.left + room.width + slack
            && bottom <= room.top + room.height + slack
    }

    #[test]
    fn a_centred_view_fits_its_target_at_one_scale_in_the_middle_of_its_room() {
        let room = ScreenRect { left: 100.0, top: 200.0, width: 1600.0, height: 600.0 };
        let middle = |view: View, wanted: PictureBox| {
            let (across, down) = view.scales(SCREEN);
            let centre = ((wanted.left + wanted.right) / 2.0, (wanted.top + wanted.bottom) / 2.0);
            ((centre.0 - view.left) * across, (centre.1 - view.top) * down)
        };
        // A wide one fits the room's width, a tall one its height; a
        // small one stops at the largest pixel.
        for (wanted, fitted) in [
            (PictureBox { left: 0.0, top: 0.0, right: 400.0, bottom: 50.0 }, 4.0),
            (PictureBox { left: 40.0, top: 10.0, right: 240.0, bottom: 310.0 }, 2.0),
            (PictureBox { left: -3.0, top: 2.0, right: 0.0, bottom: 5.0 }, 1080.0 / 24.0),
        ] {
            let (view, (across, down)) = centred(wanted, (room, SCREEN), LARGEST_PIXEL);
            assert!(close(across, fitted) && close(down, fitted), "{wanted:?}: {across} {down}");
            assert!(close(view.scales(SCREEN).0, across) && close(view.scales(SCREEN).1, down));
            let (x, y) = middle(view, wanted);
            assert!(close(x, 900.0) && close(y, 500.0), "{wanted:?}: {x} {y}");
            assert!(shows_within(view, wanted, room), "{wanted:?}");
        }
    }

    #[test]
    fn a_top_fit_fills_the_height_with_the_top_of_its_target_from_its_left() {
        // The grid of a display two lines of nine rows of pixels high, 76
        // pixels of the picture a side: its first line fills the height
        // but for 45 pixels top and bottom, a pixel of the display 110 of
        // the screen, its left 45 pixels in.
        let grid = PictureBox { left: 500.0, top: 30.0, right: 500.0 + 24_928.0, bottom: 1398.0 };
        let view = fit(grid, SCREEN, Fit::Top(0.5), 45.0 / 1080.0);
        let (across, down) = view.scales(SCREEN);
        assert!((across - down).abs() < 1e-12);
        assert!((76.0 * across - 110.0).abs() < 1e-9, "{across}");
        let place = |(x, y): (f64, f64)| ((x - view.left) * across, (y - view.top) * down);
        let (left, top) = place((500.0, 30.0));
        assert!((left - 45.0).abs() < 1e-9 && (top - 45.0).abs() < 1e-9, "{left} {top}");
        let (_, bottom) = place((500.0, 30.0 + 9.0 * 76.0));
        assert!((bottom - 1035.0).abs() < 1e-9, "{bottom}");
    }

    #[test]
    fn an_actual_fit_shows_a_target_s_middle_or_its_start_a_pixel_on_a_pixel() {
        // Far smaller than the screen: its middle on the screen's, to the
        // nearest pixel.
        let small = PictureBox { left: 10.0, top: 10.0, right: 15.0, bottom: 12.0 };
        let view = fit(small, SCREEN, Fit::Actual, 0.25);
        assert_eq!(view.scales(SCREEN), (1.0, 1.0));
        assert_eq!((view.left, view.top), (10.0 - 958.0, 10.0 - 539.0));
        // Far larger: its top left corner the margin in, to the nearest
        // pixel.
        let large = PictureBox { left: 1000.0, top: 20.0, right: 25_000.0, bottom: 1400.0 };
        let view = fit(large, SCREEN, Fit::Actual, 0.04);
        assert_eq!(view.scales(SCREEN), (1.0, 1.0));
        assert_eq!((view.left, view.top), (1000.0 - 77.0, 20.0 - 43.0));
        // Wider than the room but not higher: its start across, its middle
        // down.
        let wide = PictureBox { left: 0.0, top: 0.0, right: 1900.0, bottom: 100.0 };
        let view = fit(wide, SCREEN, Fit::Actual, 0.04);
        assert_eq!((view.left, view.top), (-77.0, -490.0));
    }

    #[test]
    fn a_centred_view_stretches_a_thin_target_to_an_eighth_across_and_a_quarter_down() {
        let room = ScreenRect { left: 100.0, top: 200.0, width: 1600.0, height: 600.0 };
        // A line of a term 8000 wide and 20 high: at one scale, 0.2, it
        // would be 4 pixels high; it is stretched down to fill a quarter of
        // the room's height, and still fills its width.
        let thin = PictureBox { left: 0.0, top: 0.0, right: 8000.0, bottom: 20.0 };
        let (view, (across, down)) = centred(thin, (room, SCREEN), LARGEST_PIXEL);
        assert!(close(across, 0.2) && close(20.0 * down, 600.0 / 4.0), "{across} {down}");
        assert!(shows_within(view, thin, room));
        // One far higher than wide is stretched across to an eighth of the
        // room's width.
        let tall = PictureBox { left: 0.0, top: 0.0, right: 6.0, bottom: 6000.0 };
        let (_, (across, down)) = centred(tall, (room, SCREEN), LARGEST_PIXEL);
        assert!(close(down, 0.1) && close(6.0 * across, 1600.0 / 8.0), "{across} {down}");
        // One more than an eighth of the room's width at one scale keeps
        // it.
        let narrow = PictureBox { left: 0.0, top: 0.0, right: 120.0, bottom: 300.0 };
        let (_, (across, down)) = centred(narrow, (room, SCREEN), LARGEST_PIXEL);
        assert!(close(across, 2.0) && close(down, 2.0), "{across} {down}");
        // A small one keeps its proportions at the largest pixel.
        let small = PictureBox { left: 0.0, top: 0.0, right: 3.0, bottom: 2.0 };
        let (_, (across, down)) = centred(small, (room, SCREEN), LARGEST_PIXEL);
        assert!(close(across, 1080.0 / 24.0) && close(down, 1080.0 / 24.0), "{across} {down}");
        // A balanced one keeps one scale.
        let balanced = PictureBox { left: 0.0, top: 0.0, right: 300.0, bottom: 200.0 };
        let (_, (across, down)) = centred(balanced, (room, SCREEN), LARGEST_PIXEL);
        assert!(close(across, 3.0) && close(down, 3.0), "{across} {down}");
    }

    #[test]
    fn a_kept_fit_has_one_scale_and_holds_the_target() {
        let target = PictureBox { left: 0.0, top: 0.0, right: 4000.0, bottom: 100.0 };
        let view = fit(target, SCREEN, Fit::Keep, 0.0);
        let (across, down) = view.scales(SCREEN);
        assert!(close(across, down));
        assert!(close(across, 1920.0 / 4000.0));
        assert!(view.left <= 0.0 && view.left + view.width >= 4000.0);
    }

    #[test]
    fn a_squeeze_fills_both_axes_within_its_factor() {
        let target = PictureBox { left: 0.0, top: 0.0, right: 4000.0, bottom: 100.0 };
        let full = fit(target, SCREEN, Fit::Squeeze(f64::INFINITY), 0.0);
        assert!(close(full.width, 4000.0) && close(full.height, 100.0));
        let some = fit(target, SCREEN, Fit::Squeeze(2.0), 0.0);
        let (across, down) = some.scales(SCREEN);
        assert!(close(down / across, 2.0));
        assert!(close(some.width, 4000.0));
    }

    #[test]
    fn a_tiny_target_is_drawn_at_most_a_twenty_fourth_of_the_height_a_pixel() {
        let target = PictureBox { left: 0.0, top: 0.0, right: 3.0, bottom: 5.0 };
        let view = fit(target, SCREEN, Fit::Keep, 0.1);
        assert!(close(view.scales(SCREEN).1, 1080.0 / 24.0));
    }

    #[test]
    fn a_zoom_into_a_point_keeps_it_where_it_is() {
        let from = View { left: 0.0, top: 0.0, width: 1000.0, height: 1000.0 };
        let to = View { left: 700.0, top: 200.0, width: 10.0, height: 10.0 };
        // The point at the same place in both views.
        let fixed_x = 700.0 / (1.0 - 10.0 / 1000.0);
        for step in 0..=10 {
            let view = between(from, to, f64::from(step) / 10.0);
            let place = (fixed_x - view.left) / view.width;
            assert!(close(place, fixed_x / 1000.0), "{step}: {place}");
        }
        let end = between(from, to, 1.0);
        assert!(close(end.left, 700.0) && close(end.width, 10.0) && close(end.top, 200.0));
        assert_eq!(between(from, to, 0.0), from);
    }

    #[test]
    fn a_pan_without_a_zoom_moves_straight() {
        let from = View { left: 0.0, top: 0.0, width: 10.0, height: 10.0 };
        let to = View { left: 100.0, top: 50.0, width: 10.0, height: 10.0 };
        let half = between(from, to, 0.5);
        assert!(close(half.left, 50.0) && close(half.top, 25.0));
    }

    #[test]
    fn following_closes_the_gap_by_e_each_time_constant() {
        let current = View { left: 0.0, top: 0.0, width: 10.0, height: 10.0 };
        let target = View { left: 4.0, top: 0.0, width: 10.0, height: 10.0 };
        let after = follow(current, target, 0.5, 0.5);
        assert!(close(after.left, 4.0 * (1.0 - (-1f64).exp())));
        assert_eq!(follow(current, target, 0.1, 0.0), target);
    }

    #[test]
    fn a_target_apart_from_the_view_is_cut_to() {
        let current = View { left: 0.0, top: 0.0, width: 10.0, height: 10.0 };
        // Just past the right edge, as a picture that grew on its left
        // leaves it, and far below.
        let beside = View { left: 6.0, top: 0.0, width: 10.0, height: 10.0 };
        let below = View { left: 0.0, top: 100.0, width: 10.0, height: 10.0 };
        assert_eq!(follow(current, beside, 0.01, 0.5), beside);
        assert_eq!(follow(current, below, 0.01, 0.5), below);
        // A target around the view, or within it, is followed.
        let large = View { left: -45.0, top: -45.0, width: 100.0, height: 100.0 };
        assert_ne!(follow(current, large, 0.01, 0.5), large);
        let within = View { left: 2.0, top: 3.0, width: 4.0, height: 4.0 };
        assert_ne!(follow(current, within, 0.01, 0.5), within);
        // A picture three times as wide from the same left edge: its
        // middle is out of the view, but it holds the view's.
        let wider = View { left: 0.0, top: 0.0, width: 30.0, height: 10.0 };
        assert_ne!(follow(current, wider, 0.01, 0.5), wider);
    }

    /// The settled sizes of the frames `frames` of a picture whose size at
    /// frame `frame` is `size(frame)`, known at every `stride`-th frame and
    /// at the frame itself, settled over `window` frames.
    fn settling(
        size: impl Fn(i64) -> (f64, f64),
        frames: std::ops::RangeInclusive<i64>,
        (window, stride): (u32, i64),
    ) -> Vec<(f64, f64)> {
        frames
            .map(|frame| {
                let reach = i64::from(window);
                let around: Vec<(u32, (f64, f64))> = (frame - reach..=frame + reach)
                    .filter(|other| *other != frame && other.rem_euclid(stride) == 0)
                    .map(|other| (u32::try_from((other - frame).abs()).unwrap(), size(other)))
                    .collect();
                settled(size(frame), &around, window)
            })
            .collect()
    }

    #[test]
    fn a_settled_size_follows_a_change_within_its_factor_at_once_and_settles_on_the_rest() {
        // As wide and 16 times its factor wide, and 4 times its factor
        // high, until frame 0.
        let at_once = FOLLOWED_AT_ONCE;
        let before = (100.0 * 16.0 * at_once, 100.0 * 4.0 * at_once);
        let size = |frame: i64| if frame < 0 { before } else { (100.0, 100.0) };
        for stride in [1, 3, 7] {
            let window = 60;
            let sizes = settling(size, -120..=120, (window, stride));
            // As the picture is, before it shrinks and a window after.
            assert!(sizes[..120].iter().all(|&shown| shown == before), "{stride}");
            assert!(sizes[180..].iter().all(|&shown| shown == (100.0, 100.0)), "{stride}");
            // As it shrinks, by its factor at once, and by little more as
            // the last frame known before it is a stride back at most.
            let first = sizes[120];
            let lag = 1.0 - Easing::Smoother.apply(stride as f64 / f64::from(window));
            for (whole, eased, shown) in [(16.0_f64, before.0, first.0), (4.0, before.1, first.1)] {
                let most = at_once * whole.powf(1.0 - lag);
                assert!(eased / shown <= most + 1e-9, "{stride}: {shown}");
                assert!(eased / shown >= at_once - 1e-9, "{stride}: {shown}");
            }
            for (frame, pair) in (1..=120).zip(sizes[120..].windows(2)) {
                let (earlier, later) = (pair[0], pair[1]);
                // Never less than the picture, and never growing.
                let own = size(frame);
                assert!(later.0 >= own.0 && later.1 >= own.1, "{stride}: {frame}");
                assert!(later.0 <= earlier.0 && later.1 <= earlier.1, "{stride}: {frame}");
                // From frame to frame by no more than the steepest part of
                // a smootherstep over the window allows, by a ratio.
                for (ratio, step) in [(16.0_f64, earlier.0 / later.0), (4.0, earlier.1 / later.1)] {
                    let steepest = 1.875 / f64::from(window) * ratio.ln();
                    assert!(step.ln() <= steepest + 1e-9, "{stride}: {frame}: {step}");
                }
            }
            // On the way, as the last frame known before it shrank says:
            // what is beyond the factor, by a constant ratio, a
            // smootherstep of the way there.
            for frame in [10_i32, 30, 50] {
                let distance = f64::from(frame) + stride as f64;
                let near = 1.0 - Easing::Smoother.apply(distance / f64::from(window));
                let shown = sizes[usize::try_from(frame + 120).unwrap()];
                let wanted = (100.0 * 16.0_f64.powf(near), 100.0 * 4.0_f64.powf(near));
                assert!((shown.0 - wanted.0).abs() < 1e-6, "{stride}: {frame}: {shown:?}");
                assert!((shown.1 - wanted.1).abs() < 1e-6, "{stride}: {frame}: {shown:?}");
            }
        }
    }

    #[test]
    fn a_settled_size_widens_over_its_window_before_the_picture_grows_beyond_its_factor() {
        let after = 9.0 * FOLLOWED_AT_ONCE * 100.0;
        let size = |frame: i64| if frame < 0 { (100.0, 100.0) } else { (100.0, after) };
        let window = 45;
        let sizes = settling(size, -90..=90, (window, 1));
        assert!(sizes[..45].iter().all(|&shown| shown == (100.0, 100.0)));
        assert!(sizes[90..].iter().all(|&shown| shown == (100.0, after)));
        for (frame, pair) in (-89..=90).zip(sizes.windows(2)) {
            assert!(pair[1].1 >= pair[0].1 && pair[1].0 == 100.0);
            // Smoothly, but for the factor followed at once as it grows.
            let steepest = 1.875 / f64::from(window) * 9.0_f64.ln();
            let most = if frame == 0 { FOLLOWED_AT_ONCE.ln() + steepest } else { steepest } + 1e-9;
            assert!((pair[1].1 / pair[0].1).ln() <= most, "{frame}");
        }
        // With no window, the picture's own size on every frame.
        assert_eq!(settled((10.0, 20.0), &[(1, (500.0, 500.0))], 0), (10.0, 20.0));
    }

    #[test]
    fn a_settled_size_is_the_picture_s_own_while_it_changes_within_its_factor() {
        // A height that rises and falls by up to fourteen times from one
        // frame to the next, as a run's term does, and a width that drifts.
        let size = |frame: i64| {
            let height = [5.0e4, 7.0e5, 1.2e5, 3.0e5, 5.5e4, 6.0e5][frame.rem_euclid(6) as usize];
            (4.0e7 + 1.0e5 * frame as f64, height)
        };
        let sizes = settling(size, 0..=120, (54, 6));
        for (frame, shown) in (0..=120).zip(sizes) {
            assert_eq!(shown, size(frame), "{frame}");
        }
    }
}
