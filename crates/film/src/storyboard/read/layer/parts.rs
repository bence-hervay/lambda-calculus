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
        if let (Some((_, span)), false) = (self.steps, self.beats.is_empty()) {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "steps: a layer paced by beats has no steps".into(),
                ),
                span,
            ));
        }
        let (source, _) =
            self.source.ok_or_else(|| error(StoryboardErrorKind::Required("source"), head))?;
        let source = match (source, self.engine) {
            (SourceSpec::Term { text, .. }, Some((engine, _))) => SourceSpec::Term { text, engine },
            (SourceSpec::Exhibit { name, .. }, Some((engine, _))) => {
                SourceSpec::Exhibit { name, engine }
            }
            (SourceSpec::Same(_), Some((_, span))) => {
                return Err(error(
                    StoryboardErrorKind::Unexpected(
                        "engine: a layer that shows the same reduction has its engine".into(),
                    ),
                    span,
                ));
            }
            (SourceSpec::Run { .. }, Some((_, span))) => {
                return Err(error(
                    StoryboardErrorKind::Unexpected(
                        "engine: a run's term is reduced by the machine its run was journaled for"
                            .into(),
                    ),
                    span,
                ));
            }
            (source, None) => source,
        };
        if let (Some(&(region, _)), false) =
            (self.regions.first(), matches!(source, SourceSpec::Run { view: RunView::Term, .. }))
        {
            return Err(error(
                StoryboardErrorKind::Unexpected(format!(
                    "region {region}: regions are found in a run's term"
                )),
                head,
            ));
        }
        if let (Some((_, span)), false) =
            (self.settle, matches!(source, SourceSpec::Run { view: RunView::Term, .. }))
        {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "settle: a camera settles on a run's term, which can be read at any step"
                        .into(),
                ),
                span,
            ));
        }
        let page = matches!(source, SourceSpec::Run { view: RunView::Page, .. });
        let drawn_on = match &source {
            SourceSpec::Exhibit { name, .. } => crate::source::exhibit::exhibit(name)
                .and_then(crate::source::exhibit::Exhibit::interleaved)
                .is_some(),
            SourceSpec::Term { .. } | SourceSpec::Same(_) | SourceSpec::Run { .. } => false,
        };
        if let (Some((_, span)), false) = (self.average, drawn_on) {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "average: an exhibit's term that becomes an interleaved display is averaged"
                        .into(),
                ),
                span,
            ));
        }
        if let (Some((_, span)), false) = (self.stretch, page || self.average.is_some()) {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "stretch: a page's display is stretched, or a display once averaged".into(),
                ),
                span,
            ));
        }
        if let Some((contrast, span, written)) = self.contrast {
            if !page && self.average.is_none() {
                return Err(error(
                    StoryboardErrorKind::Unexpected(
                        "contrast: a page's display rises to full contrast, or a display once averaged"
                            .into(),
                    ),
                    span,
                ));
            }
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
        }
        if let (Some((Ground::Display, span)), false) = (self.ground, page) {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "ground display: a page stands on its display alone".into(),
                ),
                span,
            ));
        }
        if let (Some((_, span)), false) = (self.turn, page) {
            return Err(error(
                StoryboardErrorKind::Unexpected("turn: a page's display turns".into()),
                span,
            ));
        }
        if let (Some((_, span)), false) =
            (self.newest, matches!(source, SourceSpec::Run { view: RunView::Page, .. }))
        {
            return Err(error(
                StoryboardErrorKind::Unexpected("new: a page shows the text it writes new".into()),
                span,
            ));
        }
        if let Some(span) = self.screen {
            let screen = match &source {
                SourceSpec::Exhibit { name, .. } => crate::source::exhibit::exhibit(name)
                    .and_then(crate::source::exhibit::Exhibit::screen),
                SourceSpec::Term { .. } | SourceSpec::Same(_) | SourceSpec::Run { .. } => None,
            };
            if screen.is_none() {
                return Err(error(
                    StoryboardErrorKind::Unexpected(
                        "unfold: a result unfolds into a screen when it is an exhibit's display"
                            .into(),
                    ),
                    span,
                ));
            }
        }
        if let (Some(span), false) =
            (self.display_camera, matches!(source, SourceSpec::Run { view: RunView::Term, .. }))
        {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "camera: a display is found in a run's term".into(),
                ),
                span,
            ));
        }
        let card = &self.card;
        if !card.said.is_empty() && card.example.is_none() {
            return Err(error(
                StoryboardErrorKind::Unexpected("say: words are said in an example".into()),
                head,
            ));
        }
        if card.example.is_some() && card.said.is_empty() {
            return Err(error(
                StoryboardErrorKind::Unexpected("example: an example says some words".into()),
                head,
            ));
        }
        if card.example.is_some()
            && !matches!(source, SourceSpec::Term { .. } | SourceSpec::Exhibit { .. })
        {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "example: the words of an example stand for self of a term or an exhibit"
                        .into(),
                ),
                head,
            ));
        }
        if let Some((at, written, span)) = &self.replay {
            let (Some(beats), Some(first)) = (card.example, self.moves.first()) else {
                return Err(error(
                    StoryboardErrorKind::Unexpected(
                        "replay: a card replays from its example to its first move".into(),
                    ),
                    *span,
                ));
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
        // A card's counts are laid out for the most bits of any state of its
        // term, which the stepper alone keeps.
        if is_card
            && !matches!(
                source,
                SourceSpec::Term { engine: Engine::Stepper(_), .. }
                    | SourceSpec::Exhibit { engine: Engine::Stepper(_), .. }
            )
        {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "engine: a card shows a term or an exhibit reduced by the stepper".into(),
                ),
                head,
            ));
        }
        let card = is_card.then(|| self.card.clone());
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
}
