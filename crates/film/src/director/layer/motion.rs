//! A step shown in motion: counted as it would move, or its lines made,
//! coloured as a card's words and result say, and where the camera looks
//! at them.

use lambda_diagram::Layouter;

use super::frame::Frame;
use super::{LayerState, Pass, Slot, parts_of};
use crate::director::FilmError;
use crate::director::card::part_colour;
use crate::director::moving::Unmoving;
use crate::director::unfolding::unfold;
use crate::motion::Timing;
use crate::picture::PictureBox;
use crate::source::Reduction;
use crate::storyboard::Layer;
use crate::time::progress;

/// What a step in motion showed: where the camera looks, and whether its
/// lines have landed.
pub(super) struct Moved {
    /// What the camera looks at.
    pub(super) wanted: PictureBox,
    /// Whether the step's lines have landed on the state after it.
    pub(super) landed: bool,
}

impl LayerState {
    /// The steps a layer only counted at `frame` has shown, as its motion
    /// would without making it.
    pub(super) fn counted_only(
        &self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        layouter: &mut Layouter,
    ) -> Result<u64, FilmError> {
        let (moment, motion, watchable) = (&frame.time.moment, frame.motion, frame.watchable);
        let moves = match (motion, &slot.reduction) {
            (Some(_), Reduction::Stepped(stepped)) => {
                let colours = &self.step_colours;
                slot.motions
                    .moves(stepped, (frame.time.state, watchable), colours, layouter)
                    .map_err(|error| FilmError::Motion { layer: layer.name.clone(), error })?
            }
            _ => false,
        };
        Ok(match motion {
            Some(motion) if moves => {
                let landed = watchable && f64::from(moment.within) >= Timing::new(motion).landing();
                moment.state + u64::from(landed)
            }
            _ => moment.counted(),
        })
    }

    /// The step at `frame` in motion, if it is shown in one and its tree
    /// is not too large to follow: its lines made, coloured as a card's
    /// words and result say, and what the camera looks at; and, once a
    /// card's reduction has finished, the box of its term.
    pub(super) fn moved(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        frame: &Frame,
        layouter: &mut Layouter,
    ) -> Result<(Option<Moved>, Option<PictureBox>), FilmError> {
        let (Some(motion), Reduction::Stepped(stepped)) = (frame.motion, &slot.reduction) else {
            return Ok((None, None));
        };
        let (state, watchable) = (frame.time.state, frame.watchable);
        let shown = slot.motions.tween(
            stepped,
            (self.index, state, watchable),
            &self.step_colours,
            layouter,
        );
        let tween = match shown {
            Ok(tween) => tween,
            Err(Unmoving::TooLarge) => return Ok((None, None)),
            Err(Unmoving::Failed(error)) => {
                return Err(FilmError::Motion { layer: layer.name.clone(), error });
            }
        };
        let timing = Timing::new(motion);
        let within = if watchable { f64::from(frame.time.moment.within) } else { 0.0 };
        let mark = frame.place.mark;
        let mut wanted = mark
            .and_then(|mark| tween.bounds_of(parts_of(&self.marks[mark].0)))
            .unwrap_or_else(|| tween.bounds_at(within, &timing));
        self.inks.clear();
        // A card's camera, like a close-up's, looks at the step's two
        // diagrams as its lines go from one to the other, so that it
        // settles on the last state as the last step lands, and holds
        // still; it looks at the lines on every frame, drawn or not, where
        // a display unfolds from them, so that it follows the same way
        // however the film is cut into parts.
        if frame.pass == Pass::Draw || layer.card.is_some() {
            tween.inks(within, &timing, &mut self.inks);
        }
        let finished = self.colour_card(layer, slot, frame, &mut wanted);
        let landed = watchable && within >= timing.landing();
        Ok((Some(Moved { wanted, landed }), finished))
    }

    /// Colours the lines of a card's step at `frame`: its first state in
    /// the colours of the words of its parts until it turns white, and its
    /// last turning to the colour of its result, unfolding into its screen
    /// if it says so, `wanted` with it; and, at its last state, the box of
    /// its term.
    fn colour_card(
        &mut self,
        layer: &Layer,
        slot: &Slot,
        frame: &Frame,
        wanted: &mut PictureBox,
    ) -> Option<PictureBox> {
        let card = layer.card.as_ref()?;
        let (state, local, tempo) = (frame.time.state, frame.time.local, frame.film.tempo);
        if let (Some(parts), Some(beats), false) = (&self.said, card.example, frame.watchable)
            && state == slot.base
            && local.get() < beats.whitens.get() + tempo.long.get()
        {
            for (ink, part) in self.inks.iter_mut().zip(parts) {
                ink.colour = part_colour(card, *part, local, tempo);
            }
        }
        let last = self.steps.is_some_and(|steps| state >= slot.base + steps);
        let (Some(result), true) = (&card.result, last) else {
            return None;
        };
        let turned = progress(local, result.turns, tempo.long, tempo.easing) as f32;
        for ink in &mut self.inks {
            ink.colour = ink.colour.blended(result.colour, turned);
        }
        if let (Some(unfolds), Some(ribbon), Some(lit)) = (result.unfolds, slot.screen, &self.lit) {
            let amount = progress(local, unfolds, tempo.long, tempo.easing);
            if amount > 0.0 {
                let folded = std::mem::take(&mut self.inks);
                let cells = unfold(&folded, (ribbon, lit), amount, &mut self.inks);
                // The camera goes from the whole diagram to the screen.
                *wanted = wanted.mixed(cells, amount);
            }
        }
        Some(*wanted)
    }
}
