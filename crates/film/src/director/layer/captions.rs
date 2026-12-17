//! The captions written over a layer's regions, each clear of the
//! counter and of one another.

use super::LayerState;
use super::draw::Laid;
use super::frame::Frame;
use crate::colour::Rgb;
use crate::director::card::{Layout, Widest};
use crate::director::presence;
use crate::picture::PictureBox;
use crate::raster::{Canvas, ScreenRect, TextWriter};
use crate::storyboard::{CaptionPosition, Layer};
use crate::time::Seconds;

/// A caption on a region, waiting for its place on the frame: the caption
/// `caption` of the layer `layer`, where it would stand, from its top left,
/// how large it is, how far apart it keeps from what it keeps clear of,
/// how low it may go, and how much of it shows.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(in crate::director) struct PendingCaption {
    pub(in crate::director) layer: usize,
    pub(in crate::director) caption: usize,
    pub(in crate::director) place: (i64, i64),
    pub(in crate::director) size: (i64, i64),
    pub(in crate::director) gap: i64,
    pub(in crate::director) lowest: i64,
    pub(in crate::director) amount: f32,
}

/// The tops of `captions`, in order, each where it would stand unless it
/// meets one of `kept_clear`, each a rectangle from its top left to its
/// bottom right, or a caption placed before it, and then straight below
/// what it meets, at the same left, as [`stacked`] places it.
pub(in crate::director) fn caption_tops(
    captions: &[PendingCaption],
    kept_clear: &[(i64, i64, i64, i64)],
) -> Vec<i64> {
    let mut written = kept_clear.to_vec();
    captions
        .iter()
        .map(|caption| {
            let top = stacked(&written, caption.place, caption.size, caption.gap, caption.lowest);
            let (left, (width, height)) = (caption.place.0, caption.size);
            written.push((left, top, left + width, top + height));
            top
        })
        .collect()
}

impl LayerState {
    /// The part of `rectangle` the layer's captions, `text_height` pixels
    /// high, leave free.
    pub(super) fn free_of_captions(
        layer: &Layer,
        rectangle: ScreenRect,
        text_height: i64,
        widest: Widest,
    ) -> ScreenRect {
        if let Some(card) = &layer.card {
            let layout = Layout::new(card, (rectangle.width, rectangle.height), widest);
            let height = rectangle.height - layout.top - layout.bottom;
            return ScreenRect { top: rectangle.top + layout.top, height, ..rectangle };
        }
        let gap = (rectangle.height / 18.0).floor();
        let band = gap * 1.5 + text_height as f64;
        let at = |position| {
            layer
                .captions
                .iter()
                .any(|caption| caption.on.is_none() && caption.position == position)
        };
        let (top, bottom) = (at(CaptionPosition::Top), at(CaptionPosition::Bottom));
        let top_band = if top { band } else { 0.0 };
        let bottom_band = if bottom { band } else { 0.0 };
        let height = rectangle.height - top_band - bottom_band;
        if height < rectangle.height / 3.0 {
            return rectangle;
        }
        ScreenRect { top: rectangle.top + top_band, height, ..rectangle }
    }

    /// Writes the captions of `layer` at `frame` that are not on a region,
    /// each where it says, over the layer `laid` as it is; those on a
    /// region wait in `pending` for the director, which places them clear
    /// of the counter and of one another.
    pub(super) fn write_captions(
        &self,
        layer: &Layer,
        frame: &Frame,
        laid: Laid,
        (canvas, text): (&mut Canvas, &TextWriter),
        pending: &mut Vec<PendingCaption>,
    ) {
        let (film, rectangle) = (frame.film, frame.place.rectangle);
        let (corner, (width, height)) = (laid.corner, laid.size);
        for (index, caption) in layer.captions.iter().enumerate() {
            let fade = Seconds::new(0.35).expect("a time");
            let leave = Seconds::new((caption.to.get() - fade.get()).max(caption.from.get()));
            let amount = presence(frame.time.real, (caption.from, leave), fade, film.tempo.easing)
                * laid.opacity;
            if amount <= 0.0 {
                continue;
            }
            let scale = film.text_scale;
            let text_width = text.width(&caption.text, scale);
            let Some(region) = caption.on else {
                let left = corner.0 + (i64::from(width) - text_width) / 2;
                let gap = i64::from(height) / 18;
                let top = match caption.position {
                    CaptionPosition::Top => corner.1 + gap,
                    CaptionPosition::Bottom => {
                        corner.1 + i64::from(height) - gap - text.height(scale)
                    }
                };
                let colours = (Rgb::WHITE, film.background);
                text.write(canvas, &caption.text, (left, top), scale, colours, amount);
                continue;
            };
            let seen = self.seen_regions.iter().find(|&&(name, _, _)| name == region);
            let Some(&(_, seen, true)) = seen else {
                continue;
            };
            let piece = PictureBox {
                left: seen.left - rectangle.left,
                top: seen.top - rectangle.top,
                right: seen.left - rectangle.left + seen.width,
                bottom: seen.top - rectangle.top + seen.height,
            };
            let gap = i64::from(scale) * 3;
            let left = ((piece.left + piece.right) / 2.0).round() as i64 - text_width / 2;
            let most = (i64::from(width) - text_width - gap).max(gap);
            let lowest = (i64::from(height) - text.height(scale) - gap).max(gap);
            let top = (piece.top.round() as i64 + gap).clamp(gap, lowest);
            pending.push(PendingCaption {
                layer: self.index,
                caption: index,
                place: (corner.0 + left.clamp(gap, most), corner.1 + top),
                size: (text_width, text.height(scale) + i64::from(scale)),
                gap,
                lowest: corner.1 + lowest,
                amount,
            });
        }
    }
}

/// The top at which a caption `size` wide and high, its left at `left`,
/// stands clear of every caption `written` before it, each a rectangle from
/// its top left to its bottom right, by `gap`: from `top` down, below each
/// it would meet, but no lower than `lowest`.
fn stacked(
    written: &[(i64, i64, i64, i64)],
    (left, top): (i64, i64),
    (width, height): (i64, i64),
    gap: i64,
    lowest: i64,
) -> i64 {
    let mut top = top;
    loop {
        let met = written
            .iter()
            .filter(|&&(near, high, far, low)| {
                near < left + width + gap
                    && left < far + gap
                    && high < top + height + gap
                    && top < low + gap
            })
            .map(|&(.., low)| low + gap)
            .max();
        match met {
            Some(below) if below <= lowest => top = below,
            Some(_) | None => return top,
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::random::Xorshift;

    use super::*;
    use crate::raster::TextWriter;

    #[test]
    fn a_caption_on_a_region_stands_below_those_it_would_cover() {
        // Captions 100 wide and 20 high, 6 apart, under none lower than 200.
        let size = (100, 20);
        assert_eq!(stacked(&[], (50, 10), size, 6, 200), 10);
        // Below one in its way, and below the next that is then in its way.
        let written = [(0, 10, 100, 30), (120, 36, 220, 56)];
        assert_eq!(stacked(&written, (60, 10), size, 6, 200), 62);
        // Clear of them across, or by more than the gap, it stays.
        assert_eq!(stacked(&written, (230, 10), size, 6, 200), 10);
        assert_eq!(stacked(&written[..1], (60, 60), size, 6, 200), 60);
        // Never below the lowest it may stand at.
        assert_eq!(stacked(&written, (60, 10), size, 6, 50), 36);
    }

    /// Whether two rectangles, each from its top left to its bottom right,
    /// share a pixel.
    fn meet(one: (i64, i64, i64, i64), other: (i64, i64, i64, i64)) -> bool {
        one.0 < other.2 && other.0 < one.2 && one.1 < other.3 && other.1 < one.3
    }

    #[test]
    fn a_caption_that_would_cover_the_counter_goes_straight_below_it() {
        let caption = |left: i64, top: i64| PendingCaption {
            layer: 0,
            caption: 0,
            place: (left, top),
            size: (100, 20),
            gap: 6,
            lowest: 1000,
            amount: 1.0,
        };
        // The counter's two lines in the top right of a frame 1920 wide.
        let counter = [(1500, 36, 1884, 68), (1400, 84, 1884, 116)];
        let captions = [caption(100, 40), caption(1600, 40), caption(1620, 50), caption(1600, 8)];
        let tops = caption_tops(&captions, &counter);
        // One clear of it stays; one on it goes below both its lines, at
        // its left, and the next below that one; one above it by the gap
        // stays.
        assert_eq!(tops, [40, 122, 148, 8]);
    }

    #[test]
    fn no_caption_on_a_region_covers_the_counter_or_another_caption() {
        // The run shot's captions at the film's scale, in every place across
        // the top of the frame and every order, under a counter in the top
        // right as wide as any count of steps and bits it shows.
        let text = TextWriter::unscii_8();
        let (width, height, scale) = (1920i64, 1080i64, 2u32);
        let counter_scale = 4;
        let margin = height / 30;
        let words = ["embedding", "attention", "MLP", "classifier"];
        let gap = i64::from(scale) * 3;
        let line = text.height(counter_scale);
        let mut draws = Xorshift::new(0x2545_f491_4f6c_dd1d);
        let mut next = |below: i64| (draws.next_u64() % below.unsigned_abs()) as i64;
        let mut checked = 0;
        for digits in 1..=12 {
            let steps = format!("{} β-reductions", "9".repeat(digits));
            let bits = format!("{} BLC bits", "9".repeat(digits + 2));
            let right = width - margin;
            let counter = [
                (right - text.width(&steps, counter_scale), margin, right, margin + line),
                (
                    right - text.width(&bits, counter_scale),
                    margin + line + line / 2,
                    right,
                    margin + 2 * line + line / 2,
                ),
            ];
            for _ in 0..500 {
                let captions: Vec<PendingCaption> = words
                    .iter()
                    .enumerate()
                    .map(|(index, word)| {
                        let size = (text.width(word, scale), text.height(scale) + i64::from(scale));
                        let left = gap + next(width - size.0 - 2 * gap);
                        let top = gap + next(height / 4);
                        PendingCaption {
                            layer: 0,
                            caption: index,
                            place: (left, top),
                            size,
                            gap,
                            lowest: height - text.height(scale) - gap,
                            amount: 1.0,
                        }
                    })
                    .collect();
                let tops = caption_tops(&captions, &counter);
                let boxes: Vec<(i64, i64, i64, i64)> = captions
                    .iter()
                    .zip(&tops)
                    .map(|(caption, &top)| {
                        let (left, (across, down)) = (caption.place.0, caption.size);
                        (left, top, left + across, top + down)
                    })
                    .collect();
                for (index, (caption, &placed)) in captions.iter().zip(&boxes).enumerate() {
                    assert!(counter.iter().all(|&line| !meet(placed, line)), "{placed:?}");
                    assert!(boxes[..index].iter().all(|&other| !meet(placed, other)));
                    // It moves only down, and only if something was in its way.
                    assert_eq!(placed.0, caption.place.0);
                    assert!(placed.1 >= caption.place.1);
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 6000);
    }
}
