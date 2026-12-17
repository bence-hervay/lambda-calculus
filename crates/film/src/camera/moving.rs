//! How a view changes: from one view to another as a zoom or a glide, by
//! following a target that moves, and the size a camera that settles
//! fits.

use super::View;
use crate::time::Easing;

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
    use crate::camera::tests::close;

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
