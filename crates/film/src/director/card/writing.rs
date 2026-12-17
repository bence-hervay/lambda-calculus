//! Writing a card's texts at a moment: its title, its counts, its example
//! as its words move, and its result.

use super::layout::{Counts, GLYPH, Layout, Widest, mix, scaled};
use crate::colour::Rgb;
use crate::director::counter::Columns;
use crate::director::notation::{Laid, Mark};
use crate::picture::PictureBox;
use crate::raster::{Accumulator, Canvas, ScreenRect, TextWriter};
use crate::storyboard::{Card, Tempo};
use crate::time::{Seconds, progress};

/// Which of a card's texts are written: those under its term, still or
/// moving, or the result, which moves over it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::director) enum Lettering {
    /// The title, the example, its words apart and in the caption, the
    /// `=` and the counts: under the term, which no text covers.
    Under,
    /// The result, moving from over the term to the caption.
    Over,
}

/// What a card's texts need to be written.
pub(in crate::director) struct Writing<'a> {
    pub(in crate::director) canvas: &'a mut Canvas,
    pub(in crate::director) scratch: &'a mut Accumulator,
    pub(in crate::director) text: &'a TextWriter,
    pub(in crate::director) tempo: Tempo,
    /// The layer's rectangle on the frame.
    pub(in crate::director) rectangle: ScreenRect,
    /// How much of the layer shows, and of what it shows inside its frame
    /// and title.
    pub(in crate::director) opacity: (f32, f32),
    /// What the card counts now, if it counts.
    pub(in crate::director) counts: Option<Counts>,
    /// The widest writing of the film's cards.
    pub(in crate::director) widest: Widest,
    /// The colour every text turns to, and how far, from 0 to 1.
    pub(in crate::director) tint: (Rgb, f32),
    /// The box on the layer of the term once its reduction has finished.
    pub(in crate::director) finished: Option<PictureBox>,
    /// The grey the words of the counts are written in.
    pub(in crate::director) plain: Rgb,
}

/// Writes `laid` with its top left at `(left, top)` on the frame, a
/// character `scale` times the font's size, in `colour`.
fn write_laid(
    (canvas, scratch, text): (&mut Canvas, &mut Accumulator, &TextWriter),
    laid: &Laid,
    (left, top): (f64, f64),
    scale: f64,
    (colour, opacity): (Rgb, f32),
) {
    if opacity <= 0.0 {
        return;
    }
    let unit = GLYPH * scale;
    for mark in &laid.marks {
        match mark {
            Mark::Text { text: words, at, scale: size } => {
                let place = (left + at.0 * unit, top + at.1 * unit);
                text.write_scaled(
                    (canvas, scratch),
                    &[(words, colour)],
                    place,
                    scale * size,
                    opacity,
                );
            }
            Mark::Block { from, to, opacity: strength } => {
                // At least a pixel each way, however small it is drawn.
                let corner = |x: f64, y: f64| (x.round() as i64, y.round() as i64);
                let (mut near, mut far) = (
                    corner(left + from.0 * unit, top + from.1 * unit),
                    corner(left + to.0 * unit, top + to.1 * unit),
                );
                far.0 = far.0.max(near.0 + 1);
                far.1 = far.1.max(near.1 + 1);
                near.0 = near.0.min(far.0 - 1);
                near.1 = near.1.min(far.1 - 1);
                canvas.blend_rectangle(near, far, colour, opacity * strength);
            }
        }
    }
}

/// Writes the texts of `card` in `lettering` as they are at `local`, from
/// the start of the shot: under its term, the title, the example, its
/// words apart and in the caption, which slide as the result lands so that
/// the whole caption ends in the middle, the `=` and the counts in the
/// corner; over it, the result, moving from over the term to the end of
/// the caption.
pub(in crate::director) fn write_texts(
    card: &Card,
    local: Seconds,
    lettering: Lettering,
    writing: Writing<'_>,
) {
    let Writing {
        canvas,
        scratch,
        text,
        tempo,
        rectangle,
        opacity,
        counts,
        widest,
        tint,
        finished,
        plain,
    } = writing;
    let (opacity, inside) = (opacity.0, opacity.0 * opacity.1);
    let tinted = |colour: Rgb| colour.blended(tint.0, tint.1);
    let (width, height) = (rectangle.width, rectangle.height);
    let layout = Layout::new(card, (width, height), widest);
    let lines = &layout.lines;
    let at = |(left, top): (f64, f64)| (rectangle.left + left, rectangle.top + top);
    let fade = |from: Seconds| progress(local, from, tempo.short, tempo.easing) as f32;
    let moved = |from: Seconds| progress(local, from, tempo.long, tempo.easing);
    let Some(beats) = card.example else {
        if let (Lettering::Under, Some((title, from))) = (lettering, &card.title) {
            let parts = [(title.as_str(), tinted(Rgb::WHITE))];
            let place = at(layout.title_at());
            text.write_scaled(
                (canvas, scratch),
                &parts,
                place,
                layout.title,
                fade(*from) * opacity,
            );
        }
        return;
    };
    let landed = card.result.as_ref().map_or(0.0, |outcome| moved(outcome.lands));
    let in_caption = |left: f64, down: f64| layout.in_caption(left, down, height, landed);
    if lettering == Lettering::Over {
        if let (Some(outcome), Some(result)) = (&card.result, &lines.result) {
            // The words move and shrink from over the term to their place
            // at the end of the caption, fading in as they set off, over
            // everything else on the card.
            let over = finished.unwrap_or_else(|| {
                let (top, bottom) = (layout.top, height - layout.bottom);
                PictureBox { left: 0.0, top, right: width, bottom }
            });
            let (place, scale, shown) = layout
                .result_shown(over, height, (outcome.lands, tempo), local)
                .expect("a result is laid");
            let colour = tinted(outcome.colour);
            write_laid((canvas, scratch, text), result, at(place), scale, (colour, shown * inside));
        }
        return;
    }
    if let Some((title, from)) = &card.title {
        let parts = [(title.as_str(), tinted(Rgb::WHITE))];
        let place = at(layout.title_at());
        text.write_scaled((canvas, scratch), &parts, place, layout.title, fade(*from) * opacity);
    }
    let shown = fade(beats.appears) * inside;
    let (spreads, gathers) = (moved(beats.spreads), moved(beats.gathers));
    let white = moved(beats.whitens) as f32;
    let large = layout.large(&lines.example, layout.example, height);
    let unit_large = GLYPH * layout.example;
    for (index, ((said, part), start)) in
        card.said.iter().zip(&lines.parts).zip(&lines.starts).enumerate()
    {
        let down = (lines.example.height - part.height) / 2.0;
        let written = (large.0 + start * unit_large, large.1 + down * unit_large);
        let apart = layout.apart(index, height);
        let gathered = in_caption(*start, part.height);
        let (place, scale) = if gathers > 0.0 {
            (
                (mix(apart.0, gathered.0, gathers), mix(apart.1, gathered.1, gathers)),
                scaled(layout.spread, layout.caption, gathers),
            )
        } else {
            (
                (mix(written.0, apart.0, spreads), mix(written.1, apart.1, spreads)),
                scaled(layout.example, layout.spread, spreads),
            )
        };
        let colour = tinted(said.colour.blended(Rgb::WHITE, white));
        write_laid((canvas, scratch, text), part, at(place), scale, (colour, shown));
    }
    if let Some(now) = counts {
        // The counts stand in the card's top right corner once everything
        // has turned white, their words still as the numbers grow: the
        // steps, and below them the bits of the term the steps reach, each
        // its number in white and its words in grey, the numbers ending at
        // one column.
        let shown = fade(beats.whitens) * inside * lines.counting as f32;
        let written = now.written();
        let columns = Columns::of(&written);
        for (line, count) in written.iter().enumerate().filter(|_| lines.counts.is_some()) {
            let parts = count.parts(plain);
            let parts: Vec<(&str, Rgb)> =
                parts.iter().map(|(words, colour)| (words.as_str(), tinted(*colour))).collect();
            let place = at(layout.count_at(columns, count, line));
            text.write_scaled((canvas, scratch), &parts, place, layout.count, shown);
        }
    }
    if card.result.is_some() {
        // The `=` fades in with the result, after the example.
        let equals = at(in_caption(lines.example.width + 1.0, 1.0));
        let parts = [("=", tinted(Rgb::WHITE))];
        let shown = landed as f32 * inside;
        text.write_scaled((canvas, scratch), &parts, equals, layout.caption, shown);
    }
}
