//! Which view shows a target: fitted with a margin, keeping its
//! proportions or squeezing it, its top filling the height, at its actual
//! size, or as large as fits in the middle of a room.

use super::View;
use crate::picture::PictureBox;
use crate::raster::ScreenRect;
use crate::storyboard::Fit;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::tests::{SCREEN, close};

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
}
