//! A layer: what it shows, by which engine, where on the frame, when, and
//! with which captions.

use lambda_reduce::{CopiedValues, Strategy};
use lambda_syntax::Span;
use lambda_term::option::named_option;

use super::camera::CameraKey;
use super::card::Card;
use super::display::{Average, Contrast, Newest, Stretch, Tone, Turn};
use super::film::{Corner, ShotIndex};
use super::run::{RunIndex, RunRegion, RunView};
use super::steps::{Beat, MarkSpec, StepStyle, StepsSpec};
use crate::colour::Rgb;
use crate::time::{Easing, Seconds};

/// The number of a layer in its storyboard.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LayerIndex(pub usize);

/// One rectangle of the screen during one shot: a reduction, how far it
/// has gone at each moment, and how it is looked at.
#[derive(Clone, PartialEq, Debug)]
pub struct Layer {
    /// Its name, `shot/layer`.
    pub name: String,
    /// The shot it belongs to.
    pub shot: ShotIndex,
    /// Where its term comes from.
    pub source: SourceSpec,
    /// How far the reduction has gone at each moment.
    pub steps: StepsSpec,
    /// Where the reduction is at given times, in order, if the layer is
    /// paced by them and not by its steps.
    pub beats: Vec<Beat>,
    /// The colour of what no mark colours.
    pub tint: Option<Rgb>,
    /// The colour of the thin frame around it, drawn whole, when it does
    /// not fill the screen; the film's plain colour, faint, if none.
    pub border: Option<Rgb>,
    /// What it stands on, when it stands on the background.
    pub ground: Ground,
    /// The colours of the regions of a run's term, each where the run's
    /// term draws it.
    pub regions: Vec<(RunRegion, Rgb)>,
    /// When the colours of its regions turn to the colour of what no mark
    /// colours, over the tempo's long time, if they do.
    pub whitens: Option<Seconds>,
    /// How the share of a pixel the lines cover becomes its light.
    pub tone: Tone,
    /// How one state of the reduction turns into the next when the steps
    /// come too fast to watch, or when the style says so.
    pub fade: Fade,
    /// How a step is shown when it is slow enough to watch.
    pub style: StepStyle,
    /// The parts of each state that are coloured.
    pub marks: Vec<MarkSpec>,
    /// Where the camera looks, from when.
    pub cameras: Vec<CameraKey>,
    /// How quickly the camera follows a target that moves.
    pub follow: Seconds,
    /// How long a camera on a run's term takes to settle when the term's
    /// size changes at once; no time, to fit each frame's term as it is.
    pub settle: Seconds,
    /// Where on the screen the layer is.
    pub place: Place,
    /// When it comes and goes.
    pub appearance: Appearance,
    /// Texts written over it.
    pub captions: Vec<Caption>,
    /// Where it flies to, if it does.
    pub fly: Option<Flight>,
    /// Where it moves to, and when, in order.
    pub moves: Vec<Move>,
    /// When the interleaved display a card's term has become gives way
    /// to its blocks, if it does.
    pub average: Option<Average>,
    /// When a display shown in blocks, a page's or a card's, takes on the
    /// contrast of its calibration, if it is first shown without.
    pub stretch: Option<Stretch>,
    /// When a display shown in blocks, a page's or a card's, rises from
    /// the contrast of its calibration to full contrast, if it does.
    pub contrast: Option<Contrast>,
    /// When a page's display turns to a colour, if it does.
    pub turn: Option<Turn>,
    /// How a page shows the text written last, if it marks it.
    pub newest: Option<Newest>,
    /// The component it introduces, if it is a card.
    pub card: Option<Card>,
    /// Where the storyboard declares it.
    pub span: Span,
}

/// A move of a layer from where it is to another place.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Move {
    /// When it starts, from the start of the shot.
    pub at: Seconds,
    /// How long it takes.
    pub over: Seconds,
    /// Where it goes.
    pub to: Place,
}

/// A flight of a layer from its place onto a region of a run's term that
/// an earlier layer of its shot shows: its rectangle moves and shrinks onto
/// the widest piece of the region in view, and the layer fades as it lands.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Flight {
    /// When it takes off, from the start of the shot.
    pub at: Seconds,
    /// How long it takes.
    pub over: Seconds,
    /// The layer that shows the region, earlier in the same shot.
    pub to: LayerIndex,
    /// The region.
    pub region: RunRegion,
    /// How it speeds up and slows down.
    pub easing: Easing,
}

/// Where a layer's term comes from.
#[derive(Clone, PartialEq, Debug)]
pub enum SourceSpec {
    /// A term written in named text, in which the names of the standard
    /// library stand for its components, reduced by an engine.
    Term {
        /// The text.
        text: String,
        /// The engine.
        engine: Engine,
    },
    /// An [exhibit](crate::source::exhibit): a component of the library
    /// applied to trivial arguments, linked, reduced by an engine.
    Exhibit {
        /// Its name.
        name: String,
        /// The engine.
        engine: Engine,
    },
    /// The same reduction an earlier layer shows, gone on with: another
    /// camera on it, or the next shot of it.
    Same(LayerIndex),
    /// A run of a model, at the run's beta-steps.
    Run {
        /// The run.
        run: RunIndex,
        /// What of it.
        view: RunView,
    },
}

/// What reduces a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Engine {
    /// The stepper, a beta-step at a time, in the order given, each state
    /// the whole term.
    Stepper(Strategy),
    /// The machine, as many beta-steps at a time as a frame asks, each
    /// state the machine's shared form with closed values up to the size
    /// given written in every place they are used.
    Machine(CopiedValues),
}

/// How a state turns into the next.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Fade {
    /// The time the two are mixed, at the end of the time the first is
    /// shown.
    pub length: Seconds,
    /// How the mix goes.
    pub easing: Easing,
}

/// Where a layer is on the screen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Place {
    /// The whole frame.
    Full,
    /// A rectangle in a corner, the given part of the frame's width, and
    /// of its height if that is given, of the frame's proportions if not.
    Inset {
        /// The corner.
        corner: Corner,
        /// The part of the width of the frame, above 0 and at most 1.
        fraction: f64,
        /// The part of the height of the frame, above 0 and at most 1, if
        /// it is given.
        height: Option<f64>,
    },
    /// A cell of a grid that fills the frame, counted from 0 at the top
    /// left.
    Cell {
        /// Its column.
        column: u32,
        /// Its row.
        row: u32,
        /// The columns of the grid.
        columns: u32,
        /// The rows of the grid.
        rows: u32,
    },
}

/// What a layer stands on when it stands on the background, as it does
/// when it does not fill the screen or has a border of its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Ground {
    /// Its whole frame, its border around it.
    #[default]
    Frame,
    /// A page's: only the box its display's whole diagram covers, until
    /// the layer first moves, so that what lies behind it shows around the
    /// display; over that move the box grows to the whole frame, and the
    /// border around it fades in.
    Display,
}

named_option! {
    Ground: "ground" {
        Frame => "frame",
        Display => "display",
    }
}

/// When a layer comes and goes, within its shot.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Appearance {
    /// When it starts to fade in.
    pub enter: Seconds,
    /// When it starts to fade out, if before the end of the shot.
    pub leave: Option<Seconds>,
    /// How long a fade takes.
    pub fade: Seconds,
}

/// A text written over a layer for a while.
#[derive(Clone, PartialEq, Debug)]
pub struct Caption {
    /// When it starts to fade in, from the start of the shot.
    pub from: Seconds,
    /// When it has faded out.
    pub to: Seconds,
    /// The text.
    pub text: String,
    /// Where, across the layer.
    pub position: CaptionPosition,
    /// The region of a run's term it is written on instead, over the
    /// widest piece of it in view; if none is in view, it is not written.
    pub on: Option<RunRegion>,
}

/// Where a caption is written.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CaptionPosition {
    /// Across the top of the layer.
    Top,
    /// Across the bottom.
    Bottom,
}

named_option! {
    CaptionPosition: "caption position" {
        Top => "top",
        Bottom => "bottom",
    }
}
