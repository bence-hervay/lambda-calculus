//! Cameras: which part of a picture a layer shows, and how that changes.
//!
//! A [`View`] is a box of the picture, in its pixels; the layer shows it
//! stretched to its own rectangle, with a scale of its own on each axis.
//! [`fit`] finds the view that shows a target with a margin, keeping its
//! proportions or squeezing it; [`between`] moves from one view to
//! another as a zoom about the point that stays put, so that a target
//! deep inside a view grows where it is instead of sliding out of the
//! frame; [`follow`] eases a view towards a target that moves.

use crate::picture::PictureBox;
use crate::raster::ScreenRect;
use crate::storyboard::Fit;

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

/// How a picture is fitted to a layer, besides the [`Fit`] a storyboard
/// chooses.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FitOptions {
    /// The part of the layer left empty on each side.
    pub margin: f64,
    /// The largest a pixel of the picture is drawn, as a part of the
    /// layer's height, on either axis.
    pub largest_pixel: f64,
    /// The least part of the layer, less its margins, that a squeezed
    /// picture fills along its short side: squeezed further than its
    /// factor allows if it must be, as far as its largest pixel allows.
    pub filled: f64,
}

impl FitOptions {
    /// A margin of `margin`, a pixel of the picture at most
    /// [`LARGEST_PIXEL`] of the layer's height, and a squeeze held to its
    /// factor.
    #[must_use]
    pub const fn margin(margin: f64) -> Self {
        Self { margin, largest_pixel: LARGEST_PIXEL, filled: 0.0 }
    }
}

/// The view in which `target` fills `screen` less `margin` of it on each
/// side, as `fit` says: with its proportions kept, or squeezed along one
/// axis by at most the factor given, so that a picture far wider than high
/// fills more of the layer. A pixel of the picture is drawn at most
/// [`LARGEST_PIXEL`] of the layer's height.
#[must_use]
pub fn fit(target: PictureBox, screen: ScreenRect, fit: Fit, margin: f64) -> View {
    fit_with(target, screen, fit, FitOptions::margin(margin))
}

/// The view in which `target` fills `screen` as `fit` and `options` say:
/// less the margin on each side; with its proportions kept, or squeezed
/// along one axis by at most the factor given, and further if it must be
/// to fill as much of its short side as the options ask; a pixel of the
/// picture drawn at most as large as they allow.
#[must_use]
pub fn fit_with(target: PictureBox, screen: ScreenRect, fit: Fit, options: FitOptions) -> View {
    let width = (target.right - target.left).max(1.0);
    let height = (target.bottom - target.top).max(1.0);
    let room = 1.0 - 2.0 * options.margin;
    let across = screen.width * room / width;
    let down = screen.height * room / height;
    let largest = screen.height * options.largest_pixel;
    let (across, down) = match fit {
        Fit::Keep => {
            let scale = across.min(down).min(largest);
            (scale, scale)
        }
        Fit::Squeeze(at_most) => {
            // What filling as much of the short side as asked takes.
            let least =
                ((across * options.filled).min(largest), (down * options.filled).min(largest));
            let (across, down) = (across.min(largest), down.min(largest));
            if across > down * at_most {
                ((down * at_most).max(least.0).min(across), down)
            } else if down > across * at_most {
                (across, (across * at_most).max(least.1).min(down))
            } else {
                (across, down)
            }
        }
    };
    let centre = ((target.left + target.right) / 2.0, (target.top + target.bottom) / 2.0);
    View::centred(centre, screen.width / across, screen.height / down)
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

/// `view`, which `screen` shows, changed as little as it must be for the
/// part of it that `room`, a part of `screen`, shows to hold `wanted`:
/// moved, if `wanted` fits in it, by no more than it sticks out; and if
/// it does not fit, widened about the middle of `wanted` by one factor on
/// both axes, the least that holds it. A camera that eases after a
/// picture that grows or moves faster than it does keeps the whole of it
/// in sight this way.
#[must_use]
pub fn held_in(view: View, wanted: PictureBox, screen: ScreenRect, room: ScreenRect) -> View {
    let (across, down) = view.scales(screen);
    let mut inner = View {
        left: view.left + (room.left - screen.left) / across,
        top: view.top + (room.top - screen.top) / down,
        width: room.width / across,
        height: room.height / down,
    };
    let (width, height) = (wanted.right - wanted.left, wanted.bottom - wanted.top);
    let factor = (width / inner.width).max(height / inner.height);
    if factor > 1.0 {
        let middle = ((wanted.left + wanted.right) / 2.0, (wanted.top + wanted.bottom) / 2.0);
        inner = View::centred(middle, inner.width * factor, inner.height * factor);
    } else {
        // Moved by what sticks out, on each axis.
        let moved = |start: f64, length: f64, low: f64, high: f64| {
            if low < start {
                low - start
            } else if high > start + length {
                high - (start + length)
            } else {
                0.0
            }
        };
        let (right, down) = (
            moved(inner.left, inner.width, wanted.left, wanted.right),
            moved(inner.top, inner.height, wanted.top, wanted.bottom),
        );
        if right == 0.0 && down == 0.0 {
            return view;
        }
        inner.left += right;
        inner.top += down;
    }
    inner.extended(room, screen)
}

/// `view`, which `screen` shows, zoomed in about the middle of `wanted`,
/// which stays where it is on the screen, as far as it must be for
/// `wanted` to fill at least `share` of `room`, a part of `screen`, on the
/// axis it fills most of; but no further than a pixel of the picture
/// drawn `largest` of the height of `screen` on either axis.
#[must_use]
pub fn kept_large(
    view: View,
    wanted: PictureBox,
    screen: ScreenRect,
    room: ScreenRect,
    (share, largest): (f64, f64),
) -> View {
    let (across, down) = view.scales(screen);
    let filled = ((wanted.right - wanted.left) * across / room.width)
        .max((wanted.bottom - wanted.top) * down / room.height);
    if filled >= share || filled <= 0.0 {
        return view;
    }
    let most = screen.height * largest;
    let factor = (filled / share).max(across / most).max(down / most);
    if factor >= 1.0 {
        return view;
    }
    let middle = ((wanted.left + wanted.right) / 2.0, (wanted.top + wanted.bottom) / 2.0);
    View {
        left: middle.0 - (middle.0 - view.left) * factor,
        top: middle.1 - (middle.1 - view.top) * factor,
        width: view.width * factor,
        height: view.height * factor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: ScreenRect = ScreenRect { left: 0.0, top: 0.0, width: 1920.0, height: 1080.0 };

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn a_squeezed_picture_fills_as_much_of_its_short_side_as_asked() {
        // 40000 wide and 40 high: squeezed 40 times it fills the width and
        // a few rows; asked to fill half the height, it is squeezed more.
        let wide = PictureBox { left: 0.0, top: 0.0, right: 40_000.0, bottom: 40.0 };
        let filled = |options: FitOptions| {
            let view = fit_with(wide, SCREEN, Fit::Squeeze(40.0), options);
            let (across, down) = view.scales(SCREEN);
            (40_000.0 * across / SCREEN.width, 40.0 * down / SCREEN.height)
        };
        let (width, height) = filled(FitOptions::margin(0.0));
        assert!(close(width, 1.0) && height < 0.1, "{width} {height}");
        let (width, height) = filled(FitOptions { filled: 0.5, ..FitOptions::margin(0.0) });
        assert!(close(width, 1.0) && close(height, 0.5), "{width} {height}");
        // A picture that fills as much by its factor is not squeezed more;
        // nor past its largest pixel.
        let squat = PictureBox { left: 0.0, top: 0.0, right: 300.0, bottom: 100.0 };
        let options = FitOptions { filled: 0.5, ..FitOptions::margin(0.0) };
        assert_eq!(
            fit_with(squat, SCREEN, Fit::Squeeze(40.0), options),
            fit(squat, SCREEN, Fit::Squeeze(40.0), 0.0)
        );
        let small = PictureBox { left: 0.0, top: 0.0, right: 100.0, bottom: 1.0 };
        let view = fit_with(small, SCREEN, Fit::Squeeze(4.0), options);
        assert!(close(view.scales(SCREEN).1, SCREEN.height * LARGEST_PIXEL));
    }

    #[test]
    fn a_fit_draws_pixels_as_large_as_it_is_allowed() {
        // Two rows of forty-one cells, two pixels a side: the largest pixel
        // keeps it a strip; without it, it fills the screen.
        let display = PictureBox { left: 0.0, top: 0.0, right: 82.0, bottom: 4.0 };
        let strip = fit(display, SCREEN, Fit::Squeeze(f64::INFINITY), 0.0);
        assert!(close(strip.scales(SCREEN).1, SCREEN.height * LARGEST_PIXEL));
        let options = FitOptions { largest_pixel: f64::INFINITY, ..FitOptions::margin(0.0) };
        let whole = fit_with(display, SCREEN, Fit::Squeeze(f64::INFINITY), options);
        assert!(close(whole.width, 82.0) && close(whole.height, 4.0), "{whole:?}");
    }

    #[test]
    fn a_view_is_zoomed_in_until_what_it_wants_fills_its_share_of_the_room() {
        let room = ScreenRect { left: 100.0, top: 100.0, width: 800.0, height: 400.0 };
        // A picture pixel to a screen pixel: 100 by 20 fills an eighth of
        // the room across and a twentieth down.
        let view = View { left: 0.0, top: 0.0, width: 1920.0, height: 1080.0 };
        let wanted = PictureBox { left: 300.0, top: 200.0, right: 400.0, bottom: 220.0 };
        let zoomed = kept_large(view, wanted, SCREEN, room, (0.5, LARGEST_PIXEL));
        let (across, down) = zoomed.scales(SCREEN);
        assert!(close(100.0 * across / room.width, 0.5), "{zoomed:?}");
        assert!(close(across, down));
        // Its middle stays where it was on the screen.
        let middle = |view: View| {
            let (across, down) = view.scales(SCREEN);
            ((350.0 - view.left) * across, (210.0 - view.top) * down)
        };
        let (before, after) = (middle(view), middle(zoomed));
        assert!(close(before.0, after.0) && close(before.1, after.1));
        // What fills its share already, or a view at its largest pixel,
        // stays as it is.
        let large = PictureBox { left: 0.0, top: 0.0, right: 500.0, bottom: 20.0 };
        assert_eq!(kept_large(view, large, SCREEN, room, (0.5, LARGEST_PIXEL)), view);
        let tiny = PictureBox { left: 0.0, top: 0.0, right: 2.0, bottom: 1.0 };
        let zoomed = kept_large(view, tiny, SCREEN, room, (0.5, LARGEST_PIXEL));
        assert!(close(zoomed.scales(SCREEN).0, SCREEN.height * LARGEST_PIXEL));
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
    fn a_held_view_is_left_alone_moved_or_widened_and_holds_what_it_must() {
        let room = ScreenRect { left: 100.0, top: 200.0, width: 1720.0, height: 600.0 };
        let view = View { left: 0.0, top: 0.0, width: 192.0, height: 108.0 };
        // Ten pixels of the picture to one of the screen: the room shows
        // columns 10 to 182 and rows 20 to 80.
        let inside = PictureBox { left: 20.0, top: 30.0, right: 100.0, bottom: 70.0 };
        assert_eq!(held_in(view, inside, SCREEN, room), view);
        // Sticking out on the right: moved by as much, at the same scales.
        let out = PictureBox { left: 120.0, top: 30.0, right: 190.0, bottom: 70.0 };
        let moved = held_in(view, out, SCREEN, room);
        assert_eq!(moved.scales(SCREEN), view.scales(SCREEN));
        assert!(close(moved.left, 8.0) && close(moved.top, 0.0));
        assert!(shows_within(moved, out, room));
        // Too tall: widened by one factor, about its middle.
        let tall = PictureBox { left: 50.0, top: 0.0, right: 60.0, bottom: 120.0 };
        let widened = held_in(view, tall, SCREEN, room);
        let (across, down) = widened.scales(SCREEN);
        assert!(close(across / down, 1.0) && close(down, 5.0));
        assert!(shows_within(widened, tall, room));
    }

    #[test]
    fn a_camera_easing_after_a_picture_that_grows_fast_holds_it_when_held() {
        let room = ScreenRect { left: 0.0, top: 100.0, width: 1920.0, height: 880.0 };
        let target = |frame: u32| {
            // Ten times as large every tenth of a second, and moving.
            let size = 10.0 * 10f64.powf(f64::from(frame) / 6.0);
            let left = f64::from(frame) * 3.0;
            PictureBox { left, top: 0.0, right: left + size, bottom: size / 3.0 }
        };
        for held in [false, true] {
            let mut view = fit(target(0), room, Fit::Keep, 0.1).extended(room, SCREEN);
            let mut cut = false;
            for frame in 1..30 {
                let wanted = target(frame);
                let aim = fit(wanted, room, Fit::Keep, 0.1).extended(room, SCREEN);
                view = follow(view, aim, 1.0 / 60.0, 0.25);
                if held {
                    view = held_in(view, wanted, SCREEN, room);
                }
                cut |= !shows_within(view, wanted, room);
            }
            assert_eq!(cut, !held);
        }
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
}
