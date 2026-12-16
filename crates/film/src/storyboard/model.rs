//! A storyboard as the film reads it: typed, checked, with every name
//! resolved.

use std::path::PathBuf;

use lambda_library::components::display::interleaved::Cycles;
use lambda_reduce::{CopiedValues, Strategy};
use lambda_syntax::Span;
use lambda_term::option::named_option;

use crate::colour::{Hue, Rgb};
use crate::picture::PictureBox;
use crate::time::{Easing, FrameRate, Seconds};

/// A whole storyboard.
#[derive(Clone, PartialEq, Debug)]
pub struct Storyboard {
    /// The film as a whole.
    pub film: Film,
    /// The hues the marks may name.
    pub palette: Palette,
    /// The shots, in order: each starts where the one before ends.
    pub shots: Vec<Shot>,
    /// The layers of every shot, in the order they are drawn.
    pub layers: Vec<Layer>,
    /// The runs of models the layers show.
    pub runs: Vec<RunSpec>,
}

impl Storyboard {
    /// The length of the film.
    #[must_use]
    pub fn length(&self) -> Seconds {
        self.shots.last().map_or(Seconds::ZERO, |shot| shot.start.plus(shot.length))
    }

    /// The film's counter as shot `shot` shows it: in the film's corner or
    /// the shot's own, or none if the film has none or the shot hides it.
    #[must_use]
    pub fn counter_in(&self, shot: ShotIndex) -> Option<Counter> {
        let counter = self.film.counter?;
        match self.shots[shot.0].counter {
            ShotCounter::Film => Some(counter),
            ShotCounter::At(corner) => Some(Counter { corner, ..counter }),
            ShotCounter::Off => None,
        }
    }
}

/// The size of a frame, in pixels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FrameSize {
    /// Columns.
    pub width: u32,
    /// Rows.
    pub height: u32,
}

impl FrameSize {
    /// The pixels of a frame.
    #[must_use]
    pub const fn pixels(self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// What holds for the whole film.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Film {
    /// The size of every frame.
    pub size: FrameSize,
    /// The frames a second.
    pub rate: FrameRate,
    /// The colour behind everything.
    pub background: Rgb,
    /// The colour of the lines no mark claims.
    pub plain: Rgb,
    /// How many pixels a side a pixel of the font is drawn.
    pub text_scale: u32,
    /// How many pixels wide the thin frame around a layer that does not
    /// fill the screen is drawn: 2, made smaller or larger with the film.
    pub border_width: u32,
    /// Where the count of every beta-step shown so far is written, and
    /// how large, if anywhere.
    pub counter: Option<Counter>,
    /// How everything that moves or fades on a card moves and how long it
    /// takes.
    pub tempo: Tempo,
}

/// Where a film writes the count of every beta-step shown so far, and
/// below it the bits of the run's term shown, and how large.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Counter {
    /// The corner of the frame it stands in.
    pub corner: Corner,
    /// How many pixels a side a pixel of its font is drawn.
    pub scale: u32,
}

/// The one way a film's texts and cards move, and the two lengths they
/// take: every fade is short, every move is long.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Tempo {
    /// How every move and fade speeds up and slows down.
    pub easing: Easing,
    /// How long a fade takes.
    pub short: Seconds,
    /// How long a move takes.
    pub long: Seconds,
}

impl Tempo {
    /// Smootherstep, half a second to fade and a second and a fifth to
    /// move.
    pub const DEFAULT: Self = Self {
        easing: Easing::Smoother,
        short: Seconds::milliseconds(500),
        long: Seconds::milliseconds(1200),
    };
}

/// Named hues.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Palette {
    entries: Vec<(String, Hue)>,
}

impl Palette {
    /// The hue called `name`.
    #[must_use]
    pub fn hue(&self, name: &str) -> Option<Hue> {
        self.entries.iter().find(|(entry, _)| entry == name).map(|&(_, hue)| hue)
    }

    /// Adds `hue` under `name`, or says it has one already.
    pub(crate) fn insert(&mut self, name: &str, hue: Hue) -> bool {
        if self.hue(name).is_some() {
            return false;
        }
        self.entries.push((name.to_owned(), hue));
        true
    }

    /// The names and hues, in the order they were given.
    pub fn entries(&self) -> impl Iterator<Item = (&str, Hue)> {
        self.entries.iter().map(|(name, hue)| (name.as_str(), *hue))
    }
}

/// The number of a shot in its storyboard.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ShotIndex(pub usize);

/// A run of a model the layers can show: the window loop that shows its
/// text on a page, staged in lambda-emulate and journaled, made once
/// before the film is drawn.
#[derive(Clone, PartialEq, Debug)]
pub struct RunSpec {
    /// Its name.
    pub name: String,
    /// The checkpoint, in llama2.c's format.
    pub model: PathBuf,
    /// The tokenizer, in llama2.c's format.
    pub tokenizer: PathBuf,
    /// The text before what it writes.
    pub prompt: String,
    /// The most tokens it writes.
    pub tokens: u64,
    /// The window it runs in.
    pub window: RunWindow,
    /// The cells of the page it writes on.
    pub page: PageCells,
    /// The cycles across a pixel of the display its page is drawn on,
    /// `S`: more make the display's pixels larger in its term, and the
    /// term larger.
    pub cycles: Cycles,
    /// What the run reduces, computes natively or descends into, as
    /// lambda-emulate reads a policy. The term of the run is the same
    /// whatever it says; the policy says how finely the run is journaled.
    pub policy: String,
    /// How it picks a token: drawn, or the first greatest score if none.
    pub drawing: Option<RunDrawing>,
}

/// The rolling window of a run: its positions, and those it keeps when it
/// rolls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunWindow {
    /// Its positions.
    pub width: u64,
    /// The positions kept, fewer than the width and more than none.
    pub keep: u64,
}

/// The cells of a page of text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageCells {
    /// Across.
    pub columns: u32,
    /// Down.
    pub rows: u32,
}

/// A run's token drawn from its scores.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RunDrawing {
    /// The temperature, more than none.
    pub temperature: f64,
    /// The generator's first state.
    pub seed: u64,
}

/// The number of a run in its storyboard.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RunIndex(pub usize);

/// What a layer shows of a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunView {
    /// The term of the whole run, reduced: every application the run
    /// made, bound one after another, the model's weights among them.
    Term,
    /// The page the run shows, drawn from its term.
    Page,
}

/// The number of a layer in its storyboard.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LayerIndex(pub usize);

/// A stretch of the film.
#[derive(Clone, PartialEq, Debug)]
pub struct Shot {
    /// Its name.
    pub name: String,
    /// When it starts in the film.
    pub start: Seconds,
    /// How long it lasts.
    pub length: Seconds,
    /// Where the film's counter stands while it lasts.
    pub counter: ShotCounter,
    /// How the whole frame fades to black by its end, if it does.
    pub fade_out: Option<FadeOut>,
    /// Where the storyboard declares it.
    pub span: Span,
}

/// The whole frame of a shot, every layer and the counter, fading to
/// black from a time of the shot to its end.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FadeOut {
    /// When it starts, from the start of the shot.
    pub at: Seconds,
    /// How it speeds up and slows down.
    pub easing: Easing,
}

/// Where a shot shows the film's counter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ShotCounter {
    /// Where the film puts it.
    #[default]
    Film,
    /// In a corner of its own.
    At(Corner),
    /// Nowhere: the shot shows no counter, and its grid of cards takes the
    /// counter's band.
    Off,
}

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

/// The diagram of the interleaved display a card's term has become,
/// whole, laid over by its blocks of a cycle's side, each as bright as the
/// share of it its lines light: the lines averaged, before the blocks take
/// on the display's contrast.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Average {
    /// When it starts, from the start of the shot.
    pub at: Seconds,
    /// How long it takes.
    pub over: Seconds,
    /// How it speeds up and slows down.
    pub easing: Easing,
}

/// A display's diagram in blocks, a page's or a card's, shown first as
/// the share of each block that its lines light, which is nearly the same
/// for a lit pixel as for an unlit one, and then with the contrast of the
/// display's fixed calibration, an unlit pixel's block three eighths of the
/// way from black to the layer's colour and a lit one's five eighths, never
/// black or white, so that its pixels show; the blocks around the grid in
/// proportion.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Stretch {
    /// When it starts, from the start of the shot.
    pub at: Seconds,
    /// How long it takes.
    pub over: Seconds,
    /// How it speeds up and slows down.
    pub easing: Easing,
}

/// A display's diagram in blocks, a page's or a card's, rising from the
/// contrast of its calibration to full contrast: an unlit pixel's block
/// black and a lit one's the layer's colour at full, every count between
/// in proportion, the blocks around the grid with them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Contrast {
    /// When it starts, from the start of the shot.
    pub at: Seconds,
    /// How long it takes.
    pub over: Seconds,
    /// How it speeds up and slows down.
    pub easing: Easing,
}

/// A page's display turned to a colour, every block of it as bright as it
/// was, and perhaps back to the layer's own.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Turn {
    /// The colour.
    pub colour: Rgb,
    /// When it starts to turn, from the start of the shot.
    pub at: Seconds,
    /// How long turning takes.
    pub over: Seconds,
    /// When it starts to turn back and how long that takes, if it does.
    pub back: Option<(Seconds, Seconds)>,
    /// How it speeds up and slows down, both ways.
    pub easing: Easing,
}

/// How a page shows each piece of text as it is written: lit in a colour
/// of its own, which fades to the layer's.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Newest {
    /// The colour it is lit in.
    pub colour: Rgb,
    /// How long it takes to fade, on the tempo's easing.
    pub fades: Seconds,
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

/// A layer that introduces a component: its title, an example of it in
/// words from which the parts of its term rise and are put together, the
/// reduction, and the result in words, written after the example.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Card {
    /// The title, and when it appears, from the start of the shot.
    pub title: Option<(String, Seconds)>,
    /// When each beat of the example comes.
    pub example: Option<Beats>,
    /// The parts of the example, in the order they are written.
    pub said: Vec<Said>,
    /// The result.
    pub result: Option<Outcome>,
    /// How it replays what it shows, once it has shown it.
    pub replay: Option<Replay>,
}

/// A card that replays what it has shown, over and over: everything inside
/// its frame but its title, from its example's appearance to its first
/// move, at its own pace, each time fading in from black at the start and
/// out to black at the end.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Replay {
    /// When it starts replaying, from the start of the shot; what it shows
    /// fades out to black just before.
    pub at: Seconds,
    /// The time it replays from, its example's appearance.
    pub from: Seconds,
    /// The time it replays to, its first move.
    pub to: Seconds,
}

/// When each beat of a card's example starts, from the start of the shot:
/// each a fade or a move of the film's tempo, one after another.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Beats {
    /// The example is written large in the middle, fading in.
    pub appears: Seconds,
    /// Its parts move down to the bottom of the card and apart.
    pub spreads: Seconds,
    /// The term of every part rises from its words at once: each starts
    /// where its words are and as large, and moves to its place, growing
    /// to its size and fading in, as the words stay where they are.
    pub rises: Seconds,
    /// The words gather into the caption, and the terms of the parts move
    /// together into the term.
    pub gathers: Seconds,
    /// The words and the term turn white.
    pub whitens: Seconds,
}

/// The result of a card's reduction in words.
#[derive(Clone, PartialEq, Debug)]
pub struct Outcome {
    /// The words.
    pub text: String,
    /// Their colour, which the term turns to.
    pub colour: Rgb,
    /// When the term turns to it.
    pub turns: Seconds,
    /// When the display the term has become unfolds into its screen, its
    /// rows sliding out of the ribbon of its diagram one under another,
    /// if it does: after the term has turned, and before it lands.
    pub unfolds: Option<Seconds>,
    /// When the words of the result appear large over the term, in its
    /// colour, to move and shrink to their place at the end of the
    /// caption, after an `=`.
    pub lands: Seconds,
}

/// A part of a card's example: a few words that stand for a part of the
/// term, written in the colour that part is drawn in.
#[derive(Clone, PartialEq, Debug)]
pub struct Said {
    /// The words.
    pub text: String,
    /// The part of the term.
    pub stands_for: StandsFor,
    /// Its colour.
    pub colour: Rgb,
}

/// The part of a card's term some words stand for. The term is a
/// component applied to arguments, its definitions bound around it, and
/// each part is a closed term of its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StandsFor {
    /// An argument, counted from 1.
    Argument(u32),
    /// The function the arguments are given to: the component with its
    /// definitions bound around it, applied to every argument before the
    /// first that words stand for.
    Function,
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

/// Where a layer's reduction is at a time of its shot: between two beats
/// it goes from the one to the other at the pace the later says.
#[derive(Clone, PartialEq, Debug)]
pub struct Beat {
    /// The time, in the shot.
    pub at: Seconds,
    /// Where the reduction is then.
    pub position: BeatPosition,
    /// How it goes there from the beat before.
    pub pace: Pace,
}

/// How a reduction goes from one beat to the next: where it is between
/// them, in beta-steps and a part of the next, from which each step's own
/// motion follows.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pace {
    /// Eased over the time between the two beats.
    Eased(Easing),
    /// Step after step from the beat before, the first taking `first` and
    /// the rate of steps doubling every `double`: slow at first and ever
    /// quicker, so that `n` steps take `double · log2(1 + n · (2^(first /
    /// double) − 1))`. It holds the later beat's place once there, and is
    /// there at that beat's time in any case.
    Exponential {
        /// How long the first step takes.
        first: Seconds,
        /// The time in which the rate of steps doubles.
        double: Seconds,
    },
}

/// A place in a reduction.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BeatPosition {
    /// So many beta-steps.
    Steps(u64),
    /// Where an application of a run starts: the `nth` of its component,
    /// counted from 1.
    Start {
        /// The component's name.
        component: String,
        /// Which of its applications.
        nth: u32,
    },
    /// Where an application of a run ends.
    End {
        /// The component's name.
        component: String,
        /// Which of its applications.
        nth: u32,
    },
    /// The normal form.
    All,
}

/// How many beta-steps a reduction has gone at each moment of its shot.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StepsSpec {
    /// One beta-step every so often.
    Each(Seconds),
    /// So many beta-steps a frame.
    PerFrame(u64),
    /// From the first number of beta-steps a frame to the second, eased:
    /// a ramp up or down.
    Ramp {
        /// The beta-steps a frame at the start of the shot.
        from: f64,
        /// At its end.
        to: f64,
        /// How it goes from one to the other.
        easing: Easing,
    },
    /// To the normal form, eased, by the end of the shot or after the time
    /// given, then held there.
    Fill {
        /// How it goes.
        easing: Easing,
        /// How long it takes, if not the whole shot.
        over: Option<Seconds>,
    },
    /// Not at all: the state the shot starts with.
    Hold,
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

/// How a beta-step is shown when it is slow enough to watch.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StepStyle {
    /// The two states are mixed, as the layer's [`Fade`] says.
    Fade,
    /// The step is a motion: one eased morph from the diagram before to
    /// the diagram after, every line moving, stretching and fading at
    /// once, the copies of the argument fanning out from it.
    Move(Motion),
}

/// A region of a run's term, found in it by its structure: a part of the
/// model it binds, or an application of one kind of component.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RunRegion {
    /// The model's embedding of the tokens.
    Embedding,
    /// The matrices of each layer's attention: queries, keys, values and
    /// output.
    Attention,
    /// The matrices of each layer's feed-forward network.
    Mlp,
    /// The model's classifier.
    Classifier,
    /// The model's tables: of powers, of gates, of angles, and its sizes.
    Tables,
    /// An application of the model's step, its cache with it.
    Step,
    /// An application that samples a token from the logits.
    Sampling,
    /// An application of the loop that moves the window of tokens.
    Loop,
    /// An application that encodes text or decodes a token.
    Tokens,
    /// An application that writes text on the page.
    Page,
}

named_option! {
    RunRegion: "region of a run" {
        Embedding => "embedding",
        Attention => "attention",
        Mlp => "mlp",
        Classifier => "classifier",
        Tables => "tables",
        Step => "step",
        Sampling => "sampling",
        Loop => "loop",
        Tokens => "tokens",
        Page => "page",
    }
}

/// How the share of a pixel the lines cover becomes its light: raised to
/// a power, so that a power below one shows texture where lines are dense
/// and sparse alike. A pixel covered whole, or not at all, stays so.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Tone {
    gamma: f32,
}

impl Tone {
    /// Light in proportion to the share covered: averaging exactly.
    pub const LINEAR: Self = Self { gamma: 1.0 };

    /// The tone that raises the share to `gamma`, or `None` unless it is
    /// above 0 and at most 4.
    #[must_use]
    pub fn gamma(gamma: f32) -> Option<Self> {
        (gamma > 0.0 && gamma <= 4.0).then_some(Self { gamma })
    }

    /// The power.
    #[must_use]
    pub const fn get(self) -> f32 {
        self.gamma
    }

    /// The light of a pixel `cover` of which the lines cover.
    #[must_use]
    pub fn light(self, cover: f32) -> f32 {
        if self.gamma == 1.0 { cover } else { cover.clamp(0.0, 1.0).powf(self.gamma) }
    }
}

/// A step shown as a motion: its parts lit up while it is held still, one
/// morph, and its parts back at rest while it is held still again.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Motion {
    /// The part of a step it is held still, from 0 to below 1: half of it
    /// before the morph, while the step's parts light up, and half after
    /// it, while they go back to rest. It is the same part of every step,
    /// however long; with none, nothing lights up.
    pub hold: f64,
    /// What colour the copies of the argument take.
    pub copies: CopyTint,
    /// How the morph goes.
    pub easing: Easing,
    /// The colour, if any, of a frame around every line that does more in
    /// a step than move as it is, with its middle drawn along it if its
    /// length changes: a view to check a step by.
    pub outline: Option<Rgb>,
}

impl Motion {
    /// A hold of a quarter of the step, around a smootherstep morph; the
    /// copies landing as a mix of the argument's colour and the
    /// variable's; no line framed.
    pub const DEFAULT: Self =
        Self { hold: 0.25, copies: CopyTint::Mix, easing: Easing::Smoother, outline: None };

    /// The colour lines are framed in by `outline changing` when none is
    /// given: green.
    pub const OUTLINE: Rgb = Rgb { red: 0.0, green: 1.0, blue: 0.0 };
}

/// The colour the copies of a step's argument land in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CopyTint {
    /// Half way by hue from the argument's colour to that of the variable
    /// each replaces, and so on after.
    Mix,
    /// The argument's colour.
    Keep,
}

named_option! {
    CopyTint: "tint of the copies" {
        Mix => "mix",
        Keep => "keep",
    }
}

/// A part of each state that is coloured, and its colour.
#[derive(Clone, PartialEq, Debug)]
pub struct MarkSpec {
    /// Its name, for the camera to look at.
    pub name: String,
    /// Which part.
    pub rule: MarkRule,
    /// Its colour, of a hue at full saturation and value.
    pub colour: Rgb,
}

/// Which part of a state a mark is.
#[derive(Clone, PartialEq, Debug)]
pub enum MarkRule {
    /// The redex the next step contracts: in a step in motion, the
    /// occurrences of its variable, and its binder and link unless marks of
    /// their own colour them.
    Redex,
    /// In a step in motion, the redex's binder: its abstraction's line.
    Binder,
    /// In a step in motion, the redex's link: its application's line
    /// across.
    Link,
    /// The argument of that redex, and, in the state after the step, the
    /// copies of it that the step made.
    Argument,
    /// What the last step's redex became.
    Contractum,
    /// Every occurrence of a term, given in named text with the library's
    /// names.
    Term(String),
    /// In a run's term, the arguments of the application the run is
    /// reducing: its rows of weights, its vectors, its tables.
    Current,
}

/// From a moment of the shot on, what the camera looks at.
#[derive(Clone, PartialEq, Debug)]
pub struct CameraKey {
    /// When the camera starts to turn to it, from the start of the shot.
    pub at: Seconds,
    /// What it looks at.
    pub target: CameraTarget,
    /// Of the target, only this box, in pixels of the picture from the
    /// target's top left; it may reach past the target.
    pub area: Option<PictureBox>,
    /// How the target fills the layer.
    pub fit: Fit,
    /// The part of the layer left empty around the target on each side,
    /// from 0 to below a half.
    pub margin: f64,
    /// How the camera moves to it.
    pub easing: Easing,
    /// How long it takes.
    pub over: Seconds,
}

/// What a camera looks at.
#[derive(Clone, PartialEq, Debug)]
pub enum CameraTarget {
    /// The whole picture.
    Whole,
    /// The first occurrence of a mark.
    Mark(String),
    /// The regions of a run's term that the layer colours: those named,
    /// or all of them if none is.
    Regions(Vec<RunRegion>),
    /// In a run's term, the grid of the display of the page the run shows
    /// then, where the term holds it whole, so that a page layer that
    /// shows the same grid, fitted the same, lies on it pixel for pixel.
    Display,
}

/// How a target fills a layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fit {
    /// At its actual size, a pixel of the picture a pixel of the layer:
    /// along each axis, its middle on the layer's where it fits within the
    /// margin, and otherwise its start the margin in, however much of it
    /// that leaves out.
    Actual,
    /// With its proportions kept.
    Keep,
    /// Squeezed along one axis, so as to fill more of the layer, by at
    /// most this factor; a picture far wider than high fills the layer.
    Squeeze(f64),
    /// This part of its height, from its top, filling the layer's height
    /// within the margin, its proportions kept, and its left the margin in
    /// from the layer's, however much of it that leaves out: a close view
    /// of the first line of a display from its start.
    Top(f64),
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

/// A corner of the frame.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Corner {
    /// Top left.
    TopLeft,
    /// Top right.
    TopRight,
    /// Bottom left.
    BottomLeft,
    /// Bottom right.
    BottomRight,
}

named_option! {
    Corner: "corner" {
        TopLeft => "top-left",
        TopRight => "top-right",
        BottomLeft => "bottom-left",
        BottomRight => "bottom-right",
    }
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
