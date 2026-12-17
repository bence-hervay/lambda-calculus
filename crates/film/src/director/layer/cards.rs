//! What a layer does for a card: the parts of its term its words stand
//! for, the display its term becomes, unfolded or averaged into blocks,
//! and its term rising from its words.

use lambda_diagram::Layouter;

use super::display::{contrasted, lay_blocks, lit_pixels};
use super::frame::Frame;
use super::{Drawing, LayerState, Pass, Slot};
use crate::colour::Rgb;
use crate::director::FilmError;
use crate::director::card::{draw_parts, risen_boxes, said_boxes, said_parts, word_boxes};
use crate::motion::Mapping;
use crate::raster::Accumulator;
use crate::source::{BlockPlace, Blocks, Reduction};
use crate::storyboard::{Layer, Outcome};
use crate::time::progress;

impl LayerState {
    /// Learns, once each is known, the parts of a card's first state its
    /// words stand for, the pixels lit of the display its term becomes,
    /// and the blocks that display is averaged over, at `state`.
    pub(super) fn prepare_card(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        (state, pass): (u64, Pass),
        layouter: &mut Layouter,
    ) -> Result<(), FilmError> {
        // A card's words stand for parts of its term, whose colours are
        // carried through every step, shown in motion however quick.
        if let (Some(card), Reduction::Stepped(stepped), None) =
            (&layer.card, &slot.reduction, &self.said)
            && !card.said.is_empty()
            && let Ok(tree) = slot.motions.tree(stepped, slot.base, layouter)
        {
            let parts = said_parts(tree, slot.arguments, &card.said);
            self.said_boxes = said_boxes(tree, &parts, card.said.len());
            // Reduced, it is white, and each step lights up and goes back
            // to white.
            self.step_colours.carried = Some(vec![Rgb::WHITE; parts.len()]);
            self.said = Some(parts);
        }
        // A card's term that has become a display unfolds into its screen,
        // its unlit pixels left out.
        if let (Some(Outcome { unfolds: Some(_), .. }), Some(ribbon), None, Some(steps)) = (
            layer.card.as_ref().and_then(|card| card.result.as_ref()),
            slot.screen,
            &self.lit,
            self.steps,
        ) && state >= slot.base + steps
        {
            let term = slot.reduction.state(state);
            self.lit = lit_pixels(slot.reduction.store(), term, ribbon);
        }
        // A card's term that has become an interleaved display is counted
        // in blocks, to be averaged.
        if let (Some(_), Some(layout), None, Some(steps)) =
            (layer.average, slot.interleaved, &self.averaged, self.steps)
            && state >= slot.base + steps
            && pass == Pass::Draw
        {
            let term = slot.reduction.state(state);
            let blocks =
                Blocks::of(layouter, slot.reduction.store(), term, layout).map_err(|error| {
                    FilmError::Frame { layer: layer.name.clone(), error: Box::new(error) }
                })?;
            self.averaged = Some(blocks);
        }
        Ok(())
    }

    /// What is drawn of `drawing` at `frame` on a card: nothing yet before
    /// its term rises, and its parts drawn apart, from their words, until
    /// its first state turns white; and how much of it shows, which for a
    /// term whose parts are not known fades in as they gather.
    pub(super) fn card_drawing(
        &self,
        (layer, slot): (&Layer, &Slot),
        frame: &Frame,
        drawing: Drawing,
        (mapping, size): (Mapping, (f64, f64)),
        accumulator: &mut Accumulator,
    ) -> (Option<Drawing>, f32) {
        let (film, local) = (frame.film, frame.time.local);
        // A card's term rises from the words of its example, part by part,
        // and is put together as they gather; one whose parts are not known
        // fades in as they gather.
        let widest = frame.time.widest;
        let (risen, words) = match (&layer.card, &self.said) {
            (Some(card), Some(_)) => (
                risen_boxes((card, widest), size, &self.said_boxes, mapping),
                word_boxes((card, widest), size),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        match (&layer.card, &self.said) {
            (Some(card), said) if card.example.is_some() => {
                let beats = card.example.expect("matched");
                let gathered = progress(local, beats.gathers, film.tempo.long, film.tempo.easing);
                match said {
                    _ if local < beats.rises => (None, 1.0),
                    // Until the first state has turned white, a part's
                    // piece is drawn apart from the white base under it.
                    Some(parts)
                        if frame.time.state == slot.base
                            && local < beats.whitens.plus(film.tempo.long) =>
                    {
                        let said = (self.inks.as_slice(), parts.as_slice(), &*self.said_boxes);
                        let timing = (beats, film.tempo);
                        draw_parts(timing, said, (mapping, &risen, &words), local, accumulator);
                        (None, 1.0)
                    }
                    Some(_) => (Some(drawing), 1.0),
                    None => (Some(drawing), gathered as f32),
                }
            }
            _ => (Some(drawing), 1.0),
        }
    }

    /// Lays the blocks of the display a card's term has become over it,
    /// once it has, in `plain` or the colour of its result.
    ///
    /// Its lines fade as the blocks come in, each as bright as the share
    /// of it its lines light, and then stretched to the display's
    /// calibration, but for those above its grid and right of it, which
    /// are black, so that only its pixels and the band beneath them show,
    /// and no line beside them; as it turns to the colour of its result,
    /// the band fades to black too, leaving the grid's blocks alone, its
    /// pixels as square tiles.
    pub(super) fn draw_averaged(
        &self,
        (layer, slot): (&Layer, &Slot),
        frame: &Frame,
        (mapping, plain): (Mapping, Rgb),
        accumulator: &mut Accumulator,
    ) {
        let (Some(blocks), Some(average), Some(layout), Some(steps)) =
            (&self.averaged, layer.average, slot.interleaved, self.steps)
        else {
            return;
        };
        if frame.time.state < slot.base + steps {
            return;
        }
        let local = frame.time.local;
        let averaged = progress(local, average.at, average.over, average.easing) as f32;
        let stretched = layer
            .stretch
            .map_or(1.0, |stretch| progress(local, stretch.at, stretch.over, stretch.easing));
        let contrasted = contrasted(layer, local);
        let tempo = frame.film.tempo;
        let result = layer.card.as_ref().and_then(|card| card.result.as_ref());
        let (hue, turned) = result.map_or((plain, 0.0), |result| {
            let turned = progress(local, result.turns, tempo.long, tempo.easing) as f32;
            (plain.blended(result.colour, turned), turned)
        });
        let around = hue.scaled(1.0 - turned);
        let hue = |place: BlockPlace| match place {
            BlockPlace::Grid(_) => hue,
            BlockPlace::Below => around,
            BlockPlace::Around => Rgb::BLACK,
        };
        let origin = layout.display_origin();
        let origin = (f64::from(origin.column.get()), f64::from(origin.row.get()));
        let levels = (stretched, contrasted, averaged);
        accumulator.fade(averaged);
        lay_blocks(blocks, (mapping, origin), levels, hue, accumulator);
    }
}
