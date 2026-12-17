//! What a layer's directives say, and the layer they make once each is
//! checked against the others.

use lambda_syntax::Span;

use crate::colour::Rgb;
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{
    Appearance, Average, Beat, CameraKey, CameraTarget, Caption, Card, Contrast, Engine, Fade, Fit,
    Flight, Ground, Layer, MarkSpec, Motion, Move, Newest, Place, Replay, RunRegion, RunView,
    ShotIndex, SourceSpec, StepStyle, StepsSpec, Stretch, Tone, Turn,
};
use crate::storyboard::read::error;
use crate::time::{Easing, Seconds};

/// What a layer's directives say before they are put together.
pub(in crate::storyboard::read) struct LayerParts {
    pub(super) source: Option<(SourceSpec, Span)>,
    pub(super) engine: Option<(Engine, Span)>,
    pub(super) steps: Option<(StepsSpec, Span)>,
    pub(super) beats: Vec<Beat>,
    pub(super) fade: Fade,
    pub(super) tint: Option<Rgb>,
    pub(super) border: Option<Rgb>,
    pub(super) ground: Option<(Ground, Span)>,
    pub(super) regions: Vec<(RunRegion, Rgb)>,
    pub(super) tone: Option<(Tone, Span)>,
    pub(super) whitens: Option<Seconds>,
    pub(super) style: Option<StepStyle>,
    pub(super) marks: Vec<MarkSpec>,
    pub(super) cameras: Vec<CameraKey>,
    pub(super) follow: Seconds,
    pub(super) settle: Option<(Seconds, Span)>,
    pub(super) place: Place,
    pub(super) appearance: Appearance,
    pub(super) captions: Vec<Caption>,
    pub(super) fly: Option<(Flight, Span)>,
    pub(super) moves: Vec<Move>,
    pub(super) average: Option<(Average, Span)>,
    pub(super) stretch: Option<(Stretch, Span)>,
    /// When the display rises to full contrast, the span of the directive
    /// and that of its time.
    pub(super) contrast: Option<(Contrast, Span, Span)>,
    pub(super) turn: Option<(Turn, Span)>,
    pub(super) newest: Option<(Newest, Span)>,
    /// Where a card's result is said to unfold into a screen, if it is.
    pub(super) screen: Option<Span>,
    /// Where a camera first looks at a display, if one does.
    pub(super) display_camera: Option<Span>,
    pub(super) card: Card,
    /// When a card starts to replay what it shows, if it does, as written
    /// and where.
    pub(super) replay: Option<(Seconds, String, Span)>,
}

impl LayerParts {
    /// What a layer is before its directives say otherwise.
    pub(in crate::storyboard::read) fn new() -> LayerParts {
        LayerParts {
            source: None,
            engine: None,
            steps: None,
            beats: Vec::new(),
            fade: Fade { length: Seconds::ZERO, easing: Easing::Smoother },
            tint: None,
            border: None,
            ground: None,
            regions: Vec::new(),
            tone: None,
            whitens: None,
            style: None,
            marks: Vec::new(),
            cameras: Vec::new(),
            follow: Seconds::new(0.3).expect("a time"),
            settle: None,
            place: Place::Full,
            appearance: Appearance { enter: Seconds::ZERO, leave: None, fade: Seconds::ZERO },
            captions: Vec::new(),
            fly: None,
            moves: Vec::new(),
            average: None,
            stretch: None,
            contrast: None,
            turn: None,
            newest: None,
            screen: None,
            display_camera: None,
            card: Card::default(),
            replay: None,
        }
    }

    /// The layer these parts make, named `name` in the shot `shot`, each
    /// part checked against the others: `head` is where its entry starts,
    /// and `easing` the film's.
    pub(in crate::storyboard::read) fn layer(
        mut self,
        name: &str,
        shot: ShotIndex,
        head: Span,
        easing: Easing,
    ) -> Result<Layer, StoryboardError> {
        let paced = !self.beats.is_empty();
        only_if(
            self.steps.map(|(_, span)| span),
            !paced,
            "steps: a layer paced by beats has no steps",
        )?;
        let source = self.source(head)?;
        self.check_run_term(&source, head)?;
        self.check_display(&source)?;
        self.check_page(&source)?;
        let card = self.card(&source, head)?;
        if self.cameras.is_empty() {
            self.cameras.push(CameraKey {
                at: Seconds::ZERO,
                target: CameraTarget::Whole,
                area: None,
                fit: Fit::Keep,
                margin: 0.05,
                easing,
                over: Seconds::ZERO,
            });
        }
        Ok(Layer {
            name: name.to_owned(),
            shot,
            source,
            steps: self.steps.map_or(StepsSpec::Hold, |(steps, _)| steps),
            beats: self.beats,
            tint: self.tint,
            border: self.border,
            ground: self.ground.map_or(Ground::Frame, |(ground, _)| ground),
            regions: self.regions,
            tone: self.tone.map_or(Tone::LINEAR, |(tone, _)| tone),
            whitens: self.whitens,
            fade: self.fade,
            style: self.style.unwrap_or(StepStyle::Move(Motion::DEFAULT)),
            marks: self.marks,
            cameras: self.cameras,
            follow: self.follow,
            settle: self.settle.map_or(Seconds::ZERO, |(settle, _)| settle),
            place: self.place,
            appearance: self.appearance,
            captions: self.captions,
            fly: self.fly.map(|(flight, _)| flight),
            moves: self.moves,
            average: self.average.map(|(average, _)| average),
            stretch: self.stretch.map(|(stretch, _)| stretch),
            contrast: self.contrast.map(|(contrast, _, _)| contrast),
            turn: self.turn.map(|(turn, _)| turn),
            newest: self.newest.map(|(newest, _)| newest),
            card,
            span: head,
        })
    }

    /// The layer's source, which it must have, reduced by the engine it
    /// names if it names one, which a layer that shows the same reduction
    /// as another, or a run's, does not.
    fn source(&mut self, head: Span) -> Result<SourceSpec, StoryboardError> {
        let (source, _) = self
            .source
            .take()
            .ok_or_else(|| error(StoryboardErrorKind::Required("source"), head))?;
        Ok(match (source, self.engine) {
            (SourceSpec::Term { text, .. }, Some((engine, _))) => SourceSpec::Term { text, engine },
            (SourceSpec::Exhibit { name, .. }, Some((engine, _))) => {
                SourceSpec::Exhibit { name, engine }
            }
            (SourceSpec::Same(_), Some((_, span))) => {
                return Err(unexpected(
                    "engine: a layer that shows the same reduction has its engine",
                    span,
                ));
            }
            (SourceSpec::Run { .. }, Some((_, span))) => {
                return Err(unexpected(
                    "engine: a run's term is reduced by the machine its run was journaled for",
                    span,
                ));
            }
            (source, None) => source,
        })
    }

    /// Checks that only a layer that shows a run's term colours regions
    /// of it or settles its camera on it.
    fn check_run_term(&self, source: &SourceSpec, head: Span) -> Result<(), StoryboardError> {
        let term = matches!(source, SourceSpec::Run { view: RunView::Term, .. });
        if let (Some(&(region, _)), false) = (self.regions.first(), term) {
            let message = format!("region {region}: regions are found in a run's term");
            return Err(unexpected(message, head));
        }
        only_if(
            self.settle.map(|(_, span)| span),
            term,
            "settle: a camera settles on a run's term, which can be read at any step",
        )
    }

    /// Checks that only a display is averaged, stretched or raised to full
    /// contrast, and that it rises to full contrast once it is stretched.
    fn check_display(&self, source: &SourceSpec) -> Result<(), StoryboardError> {
        let page = matches!(source, SourceSpec::Run { view: RunView::Page, .. });
        let drawn_on = match source {
            SourceSpec::Exhibit { name, .. } => crate::source::exhibit::exhibit(name)
                .and_then(crate::source::exhibit::Exhibit::interleaved)
                .is_some(),
            SourceSpec::Term { .. } | SourceSpec::Same(_) | SourceSpec::Run { .. } => false,
        };
        only_if(
            self.average.map(|(_, span)| span),
            drawn_on,
            "average: an exhibit's term that becomes an interleaved display is averaged",
        )?;
        let display = page || self.average.is_some();
        only_if(
            self.stretch.map(|(_, span)| span),
            display,
            "stretch: a page's display is stretched, or a display once averaged",
        )?;
        let Some((contrast, span, written)) = self.contrast else {
            return Ok(());
        };
        only_if(
            Some(span),
            display,
            "contrast: a page's display rises to full contrast, or a display once averaged",
        )?;
        if let Some((stretch, _)) = self.stretch
            && contrast.at < stretch.at.plus(stretch.over)
        {
            return Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "when a display rises to full contrast",
                    range: "once it is stretched to its calibration",
                    found: contrast.at.to_string(),
                },
                written,
            ));
        }
        Ok(())
    }

    /// Checks that only a page stands on its display, turns, and lights
    /// the text it writes new; that only an exhibit's display unfolds into
    /// a screen; and that only a camera on a run's term looks at its
    /// display.
    fn check_page(&self, source: &SourceSpec) -> Result<(), StoryboardError> {
        let page = matches!(source, SourceSpec::Run { view: RunView::Page, .. });
        let on_display = self
            .ground
            .and_then(|(ground, span)| matches!(ground, Ground::Display).then_some(span));
        only_if(on_display, page, "ground display: a page stands on its display alone")?;
        only_if(self.turn.map(|(_, span)| span), page, "turn: a page's display turns")?;
        only_if(
            self.newest.map(|(_, span)| span),
            page,
            "new: a page shows the text it writes new",
        )?;
        let screen = match source {
            SourceSpec::Exhibit { name, .. } => crate::source::exhibit::exhibit(name)
                .and_then(crate::source::exhibit::Exhibit::screen),
            SourceSpec::Term { .. } | SourceSpec::Same(_) | SourceSpec::Run { .. } => None,
        };
        only_if(
            self.screen,
            screen.is_some(),
            "unfold: a result unfolds into a screen when it is an exhibit's display",
        )?;
        let term = matches!(source, SourceSpec::Run { view: RunView::Term, .. });
        only_if(self.display_camera, term, "camera: a display is found in a run's term")
    }

    /// The card these parts make, if they make one: its words said in an
    /// example of a term or an exhibit, which says some, its replay from
    /// that example to its first move, and its term reduced by the
    /// stepper, which alone keeps the most bits of any state, that its
    /// counts are laid out for.
    fn card(&mut self, source: &SourceSpec, head: Span) -> Result<Option<Card>, StoryboardError> {
        let card = &self.card;
        if !card.said.is_empty() && card.example.is_none() {
            return Err(unexpected("say: words are said in an example", head));
        }
        if card.example.is_some() && card.said.is_empty() {
            return Err(unexpected("example: an example says some words", head));
        }
        let shown = matches!(source, SourceSpec::Term { .. } | SourceSpec::Exhibit { .. });
        if card.example.is_some() && !shown {
            let message = "example: the words of an example stand for self of a term or an exhibit";
            return Err(unexpected(message, head));
        }
        if let Some((at, written, span)) = &self.replay {
            let (Some(beats), Some(first)) = (card.example, self.moves.first()) else {
                let message = "replay: a card replays from its example to its first move";
                return Err(unexpected(message, *span));
            };
            if *at < first.at || first.at <= beats.appears {
                return Err(error(
                    StoryboardErrorKind::OutOfRange {
                        what: "when a card replays",
                        range: "no earlier than its first move, which comes after its example",
                        found: written.clone(),
                    },
                    *span,
                ));
            }
            self.card.replay = Some(Replay { at: *at, from: beats.appears, to: first.at });
        }
        let card = &self.card;
        let is_card = card.title.is_some() || card.example.is_some() || card.result.is_some();
        let stepped = matches!(
            source,
            SourceSpec::Term { engine: Engine::Stepper(_), .. }
                | SourceSpec::Exhibit { engine: Engine::Stepper(_), .. }
        );
        if is_card && !stepped {
            let message = "engine: a card shows a term or an exhibit reduced by the stepper";
            return Err(unexpected(message, head));
        }
        Ok(is_card.then(|| self.card.clone()))
    }
}

/// The error of a directive at `span` that does not belong where it is,
/// as `message` says.
fn unexpected(message: impl Into<String>, span: Span) -> StoryboardError {
    error(StoryboardErrorKind::Unexpected(message.into()), span)
}

/// Fails at `said`, where a directive is said if it is, unless what it
/// needs `holds`, as `message` says.
fn only_if(said: Option<Span>, holds: bool, message: &str) -> Result<(), StoryboardError> {
    match (said, holds) {
        (Some(span), false) => Err(unexpected(message, span)),
        (Some(_), true) | (None, _) => Ok(()),
    }
}
