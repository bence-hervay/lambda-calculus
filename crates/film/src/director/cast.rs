//! What a director makes before the first frame: the reduction each
//! layer shows, from its term, its exhibit or its run, in the slot it is
//! read from, the terms its marks name, and the widest writing of the
//! film's cards, at whose scales every card writes.

use std::rc::Rc;

use lambda_library::{Library, StandardLibrary};
use lambda_term::{TermId, TermStore};

use super::card::{Counts, Widest};
use super::layer::{LayerState, Slot, most_bits};
use super::{DirectorOptions, FilmError};
use crate::motion::TreeLimit;
use crate::source::exhibit::exhibit;
use crate::source::{
    MachineSourceOptions, MachineTerm, RecordOptions, RecordedRun, Reduction, RunPage, RunTerm,
    RunTermOptions, SourceError, StepLimit, SteppedTerm, read_term,
};
use crate::storyboard::{
    CopyTint, Engine, Layer, LayerIndex, MarkRule, RunIndex, RunView, SourceSpec, StepStyle,
    Storyboard,
};
use crate::time::Seconds;

/// The most positions a state of a card's reduction may have to be shown
/// in motion, its colours carried.
const CARD_TREE_LIMIT: TreeLimit = TreeLimit::positions(1 << 22);

/// How the reader that samples a run's term around each frame reads it: a
/// frame's term as large as the frame's reader allows, in a store let go
/// at a quarter of its size, as it only measures the terms it reads.
const SAMPLER_OPTIONS: RunTermOptions =
    RunTermOptions { store: RunTermOptions::DEFAULT.store / 4, ..RunTermOptions::DEFAULT };

/// What a director makes before the first frame.
pub(super) struct Cast {
    /// The runs its layers show, as they were made, in the order the
    /// storyboard writes them.
    pub(super) runs: Vec<Rc<RecordedRun>>,
    /// The reductions, each shown by one layer or more.
    pub(super) slots: Vec<Slot>,
    /// Each layer as it starts.
    pub(super) layers: Vec<LayerState>,
}

impl Cast {
    /// The cast of `storyboard`: every term read, every exhibit linked,
    /// every run a layer shows made once, as `options` says, every mark's
    /// term found, and every card reduced to its end.
    pub(super) fn new(
        storyboard: &Storyboard,
        options: DirectorOptions<'_>,
    ) -> Result<Self, FilmError> {
        let record = RecordOptions { saved_runs: options.saved_runs, models: options.models };
        let needs_library = storyboard.layers.iter().any(|layer| {
            matches!(layer.source, SourceSpec::Term { .. } | SourceSpec::Exhibit { .. })
        });
        let mut standard = needs_library.then(StandardLibrary::new);
        // Each run is made once, when the first layer that shows it needs it.
        let mut runs: Vec<Option<Rc<RecordedRun>>> = vec![None; storyboard.runs.len()];
        let mut slots = Vec::new();
        let mut layers: Vec<LayerState> = Vec::new();
        for (index, layer) in storyboard.layers.iter().enumerate() {
            let made = slot_of(layer, storyboard, standard.as_mut(), (&mut runs, record))?;
            let slot = match (made, &layer.source) {
                (Some(made), _) => {
                    slots.push(made);
                    slots.len() - 1
                }
                (None, SourceSpec::Same(LayerIndex(other))) => layers[*other].slot,
                (None, _) => unreachable!("every other source makes a reduction"),
            };
            let library = standard.as_ref().map(|standard| &standard.library);
            let marks = marks(layer, &mut slots[slot], library)?;
            let colours = layer.marks.iter().map(|mark| mark.colour).collect();
            let plain = layer.tint.unwrap_or(storyboard.film.plain);
            let copies = match layer.style {
                StepStyle::Move(motion) => motion.copies,
                StepStyle::Fade => CopyTint::Keep,
            };
            layers.push(LayerState::new(index, slot, marks, colours, (plain, copies)));
        }
        let mut cast = Self { runs: runs.into_iter().flatten().collect(), slots, layers };
        cast.count_cards(storyboard)?;
        Ok(cast)
    }

    /// Gives every layer the widest writing of the film's cards: every
    /// card writes its title and counts at the scales at which the widest
    /// fit side by side, so each card is reduced to its end first.
    fn count_cards(&mut self, storyboard: &Storyboard) -> Result<(), FilmError> {
        let mut counted = Vec::new();
        for (layer, state) in storyboard.layers.iter().zip(&self.layers) {
            let Some(card) = &layer.card else { continue };
            let failed = |error| FilmError::Source { layer: layer.name.clone(), error };
            let slot = &mut self.slots[state.slot];
            let steps = slot.reduction.total().map_err(failed)?;
            let bits = most_bits(slot).map_err(failed)?;
            counted.push((card, Some(Counts { steps, bits })));
        }
        let widest = Widest::of(counted);
        for state in &mut self.layers {
            state.widest = widest;
        }
        Ok(())
    }
}

/// The reduction of `term` in `store` by `engine`.
pub(super) fn reduction(
    store: TermStore,
    term: TermId,
    engine: Engine,
) -> Result<Reduction, SourceError> {
    Ok(match engine {
        Engine::Stepper(strategy) => {
            Reduction::Stepped(Box::new(SteppedTerm::of(store, term, strategy, StepLimit::DEFAULT)))
        }
        Engine::Machine(copied_values) => {
            let options = MachineSourceOptions { copied_values, ..MachineSourceOptions::DEFAULT };
            let machine = MachineTerm::new(store, term, options)?;
            Reduction::Machine(Box::new(machine))
        }
    })
}

/// The slot of the reduction `layer` makes, or none for a layer that
/// shows another's: its term read in the `standard` library, its exhibit
/// linked there and applied, with how many arguments it takes, the screen
/// it unfolds into and the display it draws on; or its run, made once in
/// `runs`, as `record` says, when the first layer that shows it needs it,
/// shown as its term or its page.
fn slot_of(
    layer: &Layer,
    storyboard: &Storyboard,
    standard: Option<&mut StandardLibrary>,
    (runs, record): (&mut [Option<Rc<RecordedRun>>], RecordOptions<'_>),
) -> Result<Option<Slot>, FilmError> {
    let failed = |error| FilmError::Source { layer: layer.name.clone(), error };
    // How many arguments the component of the term is applied to, if it
    // is known.
    let mut arguments = None;
    // The display its term reduces to, if it unfolds into its screen, and
    // the interleaved display, if it draws on one.
    let mut screen = None;
    let mut interleaved = None;
    // A second reader of its run's term, if its camera settles.
    let mut sampler = None;
    let reduction = match &layer.source {
        SourceSpec::Term { text, engine } => {
            let library = &standard.expect("loaded for a term").library;
            let mut store = library.store().clone();
            let term = read_term(text, &mut store, library).map_err(failed)?;
            reduction(store, term, *engine).map_err(failed)?
        }
        SourceSpec::Exhibit { name, engine } => {
            let StandardLibrary { library, components } = standard.expect("loaded for an exhibit");
            let exhibit = exhibit(name).expect("the storyboard names exhibits that exist");
            let applied = exhibit.linked(components, library);
            arguments = Some(applied.arguments);
            screen = exhibit.screen();
            interleaved = exhibit.interleaved();
            reduction(library.store().clone(), applied.term, *engine).map_err(failed)?
        }
        SourceSpec::Same(_) => return Ok(None),
        SourceSpec::Run { run: RunIndex(run), view } => {
            let recorded = match &runs[*run] {
                Some(recorded) => Rc::clone(recorded),
                None => {
                    let recorded = Rc::new(
                        RecordedRun::new_with(&storyboard.runs[*run], record).map_err(failed)?,
                    );
                    runs[*run] = Some(Rc::clone(&recorded));
                    recorded
                }
            };
            // A camera that settles on the run's term reads it at the
            // frames around each, ahead of the frame, with a reader of its
            // own, so that each reads forward.
            if layer.settle > Seconds::ZERO {
                let sampled = RunTerm::new(Rc::clone(&recorded), SAMPLER_OPTIONS);
                sampler = Some(Box::new(sampled.map_err(failed)?));
            }
            match view {
                RunView::Term => Reduction::Run(Box::new(
                    RunTerm::new(recorded, RunTermOptions::DEFAULT).map_err(failed)?,
                )),
                RunView::Page => Reduction::Page(Box::new(RunPage::new(recorded).map_err(failed)?)),
            }
        }
    };
    // A card carries its colours through states larger than a step is
    // otherwise followed in.
    let limit = if layer.card.as_ref().is_some_and(|card| !card.said.is_empty()) {
        CARD_TREE_LIMIT
    } else {
        TreeLimit::DEFAULT
    };
    let mut slot = Slot::new(reduction, (arguments, screen, interleaved), limit);
    slot.sampler = sampler;
    Ok(Some(slot))
}

/// The marks of `layer`, each with the term it names, if it names one,
/// read in `library` against the reduction of `slot`.
fn marks(
    layer: &Layer,
    slot: &mut Slot,
    library: Option<&Library>,
) -> Result<Vec<(MarkRule, Option<TermId>)>, FilmError> {
    let mut marks = Vec::new();
    for mark in &layer.marks {
        let term = match &mark.rule {
            MarkRule::Term(text) => {
                let library = library.expect("loaded for a term");
                let read = slot.reduction.read(text, library);
                Some(read.map_err(|error| FilmError::Source { layer: layer.name.clone(), error })?)
            }
            _ => None,
        };
        marks.push((mark.rule.clone(), term));
    }
    Ok(marks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::director::Director;

    #[test]
    fn a_run_whose_model_is_not_under_the_models_directory_says_where_it_was_looked_for() {
        let storyboard = crate::storyboard::read(
            "film 64x36 10fps\nrun stories\n    model stories260K/stories260K.bin\n    \
             tokenizer stories260K/tok512.bin\nshot a 1s\nlayer a/run\n    source run stories\n",
        )
        .unwrap();
        let models = std::env::temp_dir().join("lambda-film-no-models-here");
        let options = DirectorOptions { models: Some(&models), ..DirectorOptions::default() };
        let Err(FilmError::Source { error, .. }) = Director::new_with(storyboard, options) else {
            panic!("the run has no files");
        };
        assert_eq!(
            error,
            SourceError::MissingFile {
                run: "stories".into(),
                file: crate::source::RunFile::Model,
                written: "stories260K/stories260K.bin".into(),
                looked_at: models.join("stories260K/stories260K.bin"),
            }
        );
    }
}
