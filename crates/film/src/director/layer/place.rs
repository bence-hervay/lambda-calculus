//! Where a layer is on the frame: its place, its moves from one place to
//! another, and its flight onto a region of a run's term.

use super::{FONT_LINE, LayerState};
use crate::raster::ScreenRect;
use crate::storyboard::{Corner, Layer, Place, ShotIndex, Storyboard};
use crate::time::{Easing, Seconds, progress};

impl LayerState {
    /// The rectangle of the frame the layer is in at `local`, from the
    /// start of the shot: at its place, or on its way to the next.
    pub(in crate::director) fn rectangle(
        layer: &Layer,
        storyboard: &Storyboard,
        local: Seconds,
    ) -> ScreenRect {
        let mut place = layer.place;
        for step in &layer.moves {
            if local.get() < step.at.get() {
                break;
            }
            let tempo = storyboard.film.tempo;
            let amount = progress(local, step.at, step.over, tempo.easing);
            if amount < 1.0 {
                let from = Self::placed(place, storyboard, layer.shot);
                return flown_to(from, Self::placed(step.to, storyboard, layer.shot), amount);
            }
            place = step.to;
        }
        Self::placed(place, storyboard, layer.shot)
    }
}

impl LayerState {
    /// The rectangle of the frame `place` is in shot `shot`.
    pub(super) fn placed(place: Place, storyboard: &Storyboard, shot: ShotIndex) -> ScreenRect {
        let size = storyboard.film.size;
        let (width, height) = (f64::from(size.width), f64::from(size.height));
        match place {
            Place::Full => ScreenRect { left: 0.0, top: 0.0, width, height },
            Place::Inset { corner, fraction, height: part } => {
                let inset_width = (width * fraction).round();
                let inset_height = match part {
                    Some(part) => (height * part).round(),
                    None => (inset_width * height / width).round(),
                };
                let margin = (height / 30.0).round();
                let left = match corner {
                    Corner::TopLeft | Corner::BottomLeft => margin,
                    Corner::TopRight | Corner::BottomRight => width - margin - inset_width,
                };
                let top = match corner {
                    Corner::TopLeft | Corner::TopRight => margin,
                    Corner::BottomLeft | Corner::BottomRight => height - margin - inset_height,
                };
                ScreenRect { left, top, width: inset_width, height: inset_height }
            }
            Place::Cell { column, row, columns, rows } => {
                let margin = (height / 30.0).round();
                let gap = (height / 45.0).round();
                let cell_width =
                    (width - 2.0 * margin - gap * f64::from(columns - 1)) / f64::from(columns);
                // Room for the film's counter, if the shot shows one, on the
                // side of its corner: its two lines, the half line between
                // them and a gap; its margin at least.
                let (above, below) = match storyboard.counter_in(shot) {
                    None => (margin, margin),
                    Some(counter) => {
                        let band = margin + 2.5 * f64::from(FONT_LINE * counter.scale) + gap;
                        match counter.corner {
                            Corner::TopLeft | Corner::TopRight => (band, margin),
                            Corner::BottomLeft | Corner::BottomRight => (margin, band),
                        }
                    }
                };
                let cell_height =
                    (height - above - below - gap * f64::from(rows - 1)) / f64::from(rows);
                ScreenRect {
                    left: (margin + f64::from(column) * (cell_width + gap)).round(),
                    top: (above + f64::from(row) * (cell_height + gap)).round(),
                    width: cell_width.floor(),
                    height: cell_height.floor(),
                }
            }
        }
    }
}

/// The rectangle `amount` of the way, from 0 to 1, from `from` to `to`:
/// its middle on the straight line between theirs, its sides changing by
/// a constant ratio, so that it shrinks as fast at the end as at the start.
pub(super) fn flown_to(from: ScreenRect, to: ScreenRect, amount: f64) -> ScreenRect {
    let side = |from: f64, to: f64| from.max(1.0) * (to.max(1.0) / from.max(1.0)).powf(amount);
    let (width, height) = (side(from.width, to.width), side(from.height, to.height));
    let middle = |start: f64, length: f64, to_start: f64, to_length: f64| {
        let (from, to) = (start + length / 2.0, to_start + to_length / 2.0);
        from + (to - from) * amount
    };
    ScreenRect {
        left: middle(from.left, from.width, to.left, to.width) - width / 2.0,
        top: middle(from.top, from.height, to.top, to.height) - height / 2.0,
        width,
        height,
    }
}

/// How much of a flying layer shows `amount` of the way through its
/// flight: all of it until the last quarter, in which it fades as it
/// lands, on a smootherstep.
pub(super) fn landed(amount: f64) -> f32 {
    let left = ((1.0 - amount) / 0.25).clamp(0.0, 1.0);
    Easing::Smoother.apply(left) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_moves_from_its_place_to_the_next_and_stays() {
        let storyboard = crate::storyboard::read(
            "film 1920x1080 60fps\nshot a 10s\nlayer a/b\n    source term \"x\"\n    \
             place cell 1,1 of 1x2\n    move at 2s over 1s to cell 3,4 of 3x4\n",
        )
        .unwrap();
        let layer = &storyboard.layers[0];
        let at = |time: f64| LayerState::rectangle(layer, &storyboard, Seconds::new(time).unwrap());
        let (from, to) = (layer.place, layer.moves[0].to);
        let placed = |place| LayerState::placed(place, &storyboard, layer.shot);
        assert_eq!(at(0.0), placed(from));
        assert_eq!(at(2.0), placed(from));
        assert_eq!(at(3.0), placed(to));
        assert_eq!(at(9.0), placed(to));
        let half = at(2.5);
        let (start, end) = (at(2.0), at(3.0));
        assert!(half.width < start.width && half.width > end.width);
        assert!(half.left > start.left && half.left < end.left);
    }

    #[test]
    fn a_flying_layer_moves_onto_its_region_and_fades_as_it_lands() {
        let from = ScreenRect { left: 0.0, top: 0.0, width: 400.0, height: 100.0 };
        let to = ScreenRect { left: 1000.0, top: 500.0, width: 4.0, height: 100.0 };
        assert_eq!(flown_to(from, to, 0.0), from);
        let landed_on = flown_to(from, to, 1.0);
        assert!(
            (landed_on.left - to.left).abs() < 1e-9 && (landed_on.width - to.width).abs() < 1e-9
        );
        // Half way: the middle half way, the width shrunk by the root of
        // the ratio.
        let half = flown_to(from, to, 0.5);
        assert!((half.width - 40.0).abs() < 1e-9 && (half.height - 100.0).abs() < 1e-9);
        assert!((half.left + half.width / 2.0 - 601.0).abs() < 1e-9);
        assert_eq!(landed(0.0), 1.0);
        assert_eq!(landed(0.75), 1.0);
        assert!(landed(0.875) > 0.0 && landed(0.875) < 1.0);
        assert_eq!(landed(1.0), 0.0);
    }
}
