//! Storyboards: what a film shows, when, and how, in a text a person
//! edits.
//!
//! A storyboard is a file of entries in the layout of the library's
//! definition files ([`lambda_syntax::entries`]): an entry starts in the
//! first column, indented lines continue it, and `--` starts a comment.
//! Its first line says what kind of entry it is; each indented line is a
//! *directive*, a keyword and its words. Words are bare, or quoted with
//! `"` when they hold spaces (a term, a caption); numbers carry their
//! units: `1.5s`, `250ms`, `30%`, `4x`, `2k`, `60fps`, `1920x1080`.
//!
//! ```text
//! -- Church addition, one beta-step at a time.
//! film 1920x1080 60fps
//!     background #06060a
//!     font       unscii-8 scale 3
//!     counter    bottom-right
//!
//! palette
//!     redex 330  argument 190  contractum 50
//!
//! shot add 8s
//!
//! layer add/main
//!     source  term "church_add (λf x. f (f x)) (λf x. f x)"
//!     engine  stepper normal-order
//!     steps   each 0.8s
//!     fade    0.4s smoother
//!     mark    redex redex
//!     mark    argument argument
//!     camera  at 0s fit whole keep margin 8%
//!     caption 0.3s..7.5s "2 + 1" top
//! ```
//!
//! | entry              | says                                                       |
//! |--------------------|------------------------------------------------------------|
//! | `film SIZE RATE`   | first: the frame and its rate; `background`, `plain` (the colour of unmarked lines), `font unscii-8 scale N`, `counter CORNER [scale N]` (the beta-steps the shot in view has shown so far and below them the bits in BLC of the run's term shown, each number in white, its thousands parted by commas, and its words in the plain colour, the numbers ending at one column and the words starting at another, at the font's scale unless it gives one), `tempo EASING SHORT LONG` (how every text and card moves, and every easing a layer does not name; how long a fade takes and how long a move) |
//! | `palette`          | names and hues, in degrees, as pairs: `softmax 190`        |
//! | `shot NAME LENGTH` | a stretch of the film; shots follow one another; `counter CORNER` moves the film's counter to that corner while it lasts, `counter off` hides it, a grid of cells then taking its band, and the next shot that shows it fades it in; `fade out at TIME [EASING]`, the film's easing unless given, fades the whole frame, every layer and the counter, to black from that time of the shot to its end |
//! | `layer SHOT/NAME`  | a rectangle of the screen during a shot                    |
//! | `run NAME`         | a model's run, made once and shown by layers: `model FILE`, `tokenizer FILE` (llama2.c's; a relative path is under the directory of models the director is given, `~/` the home directory), `prompt "TEXT"`, `tokens COUNT`, `window WIDTH,KEEP`, `page CxR`, `cycles COUNT` (from 1 to 16, the cycles across a pixel of the page's display, 1 unless given), `policy POLICY`, `draw TEMPERATURE [seed COUNT]` |
//!
//! | directive of a layer | forms |
//! |----------------------|-------|
//! | `source`  | `term "TEXT"`, named text in which the standard library's names stand for its components · `exhibit NAME`, a component on trivial arguments (see [`exhibit`](crate::source::exhibit)) · `same SHOT/LAYER`, the reduction an earlier layer shows, gone on with · `run NAME`, the term of a run at its beta-steps · `page NAME`, the page the run shows then |
//! | `engine`  | `stepper [normal-order\|applicative-order]`, the default for a term · `machine [copy-limit COUNT]`, the default for an exhibit: closed values up to so many nodes written where they are used |
//! | `tint`    | `HUE` or `#rrggbb`: the colour of what no mark colours |
//! | `region`  | `NAME hue HUE` or `NAME #rrggbb`, NAME one of embedding, attention, mlp, classifier, tables, step, sampling, loop, tokens, page: the colour of that region of a run's term, found by its structure |
//! | `whiten`  | `at TIME`: the colours of the regions turn to the layer's plain colour, over the tempo's long time on its easing |
//! | `tone`    | `linear` or `gamma POWER`: the light of a pixel as the share the lines cover raised to POWER (above 0, at most 4), so that dense and sparse parts both show texture; linear by default |
//! | `steps`   | `each TIME` · `per-frame COUNT` · `ramp FROM TO [EASING]` · `fill [EASING] [over TIME]`, the film's easing unless given · `hold`, counted from when the layer appears |
//! | `beat`    | `TIME at COUNT\|all\|start COMPONENT [N]\|end COMPONENT [N] [EASING\|exp first TIME double TIME]`, repeated, in order: where the reduction is at that time, a run's applications named by component and counted from 1, and how it goes there from the beat before: eased over the time between, the film's easing unless given, or `exp`, step after step from the beat before, the first step taking `first` and the rate of steps doubling every `double`, held once there and there at the time in any case; a layer paced by beats has no `steps` |
//! | `pace`    | `end COMPONENT N at TIME first TIME ratio PART floor TIME [EASING]`: beats for a run, the `N`th application of a component ending at the time given, the next one `first` later, and each after it in that part of the time of the one before, while that is at least `floor`: a reduction that slows down for one application and speeds up after it |
//! | `fade`    | `TIME [EASING]`: how long two states are mixed at the end of the first, smootherstep unless given |
//! | `style`   | `move [hold PART] [tint mix\|keep] [EASING] [outline changing [HUE\|#rrggbb]]`, one morph from each diagram to the next, its parts lit in the first half of the hold and back at rest in the second, the hold a part of every step however long, a quarter unless given; the copies of the argument land in a mix of its colour and the variable's, or keep its colour; smootherstep by default; `outline changing` frames every line that does more than move as it is, green unless given, with its middle drawn along it where its length changes · `fade`: how a step slow enough to watch is shown; `move` is the default |
//! | `mark`    | `NAME redex\|binder\|link\|argument\|contractum\|current\|term "TEXT" [hue HUE]`; the hue is the palette's of that name unless given; `binder` and `link` colour a step's binder and its link apart from its occurrences, `current` the arguments of the application a run is reducing |
//! | `border`  | `HUE` or `#rrggbb`: the colour of the thin frame around a layer that does not fill the screen |
//! | `ground`  | `frame` · `display`: what a layer stands on when it stands on the background, as it does when it does not fill the screen or has a border: its whole frame, the default; or, for a page's, only the box its display's whole diagram covers until the layer first moves, so that what lies behind shows around the display, the box growing to the whole frame over that move and the border around it fading in |
//! | `camera`  | `at TIME fit whole\|mark NAME\|regions [NAME,NAME…]\|display [area LEFT,TOP,RIGHT,BOTTOM] [keep\|squeeze [FACTOR]\|actual\|top PART] [margin PART] [EASING] [over TIME]`, the film's easing unless given; `top PART`, that part of the target's height from its top filling the layer's height, its left the margin in; `area`, of the target only the box at those pixels of the picture from its top left, which may reach past it; a key that starts before the one before has arrived glides on from where that one is, without stopping; `display`, in a run's term, the grid of the page's display, where a page layer's whole lies when fitted the same; `actual`, a pixel of the picture a pixel of the layer, along each axis the target's middle on the layer's where it fits within the margin and otherwise its left or top edge the margin in; a card's term is drawn on every frame in the middle of its room, as large as fits at one scale across and down, but stretched across to an eighth of the room's width and down to a quarter of its height where it would fill less, so of its fit only the margin counts |
//! | `follow`  | `TIME`: how quickly the camera follows a target that moves; a card's camera does not follow, but fits its term on every frame |
//! | `settle`  | `TIME`, on a run's term: how long its camera takes to settle when the term's size changes at once by more than [`FOLLOWED_AT_ONCE`](crate::camera::FOLLOWED_AT_ONCE) times, which it follows at once, on each axis the largest of the sizes of the frames within that time beyond that factor, each blended towards the frame's own as it is further, so that it shrinks over that time after the term does and grows over it before; none by default, fitting each frame's term as it is |
//! | `place`   | `full` · `inset CORNER PART [by PART]`, of the frame's width and, if given, its height · `cell C,R of CxR`, counted from 1 |
//! | `appear`  | `at TIME [fade TIME]` · `leave at TIME`, fading on the film's easing |
//! | `fly`     | `at TIME over TIME to SHOT/LAYER REGION [EASING]`: the layer moves and shrinks onto the widest piece of a region in view of an earlier layer of the shot, fading as it lands, the film's easing unless given |
//! | `caption` | `FROM..TO "TEXT" [top\|bottom\|on REGION]`, across the layer or on the widest piece of a region of a run's term in view |
//! | `move`    | `at TIME [over TIME] to PLACE`, as `place` takes it: the layer moves and grows or shrinks to another place, over the tempo's long time unless given; a card's counts fade out over its first move and are not written after it, its title taking the room they leave, as large as the longest title of the film's cards fits |
//! | `average` | `at TIME over TIME [EASING]`, the film's easing unless given: the diagram of the interleaved display a card's term has become, whole, the part below its pixels included, is laid over by its blocks of a cycle's side, each as bright as the share of it its lines light, nearly the same for a lit pixel as for an unlit one; for an exhibit that draws on such a display |
//! | `stretch` | `at TIME over TIME [EASING]`, the film's easing unless given: a display drawn as its diagram averaged over blocks of a cycle's side, a page's or a card's once averaged, the blocks around its grid among them, is shown first as the share of each block its lines light, and then with the contrast of its fixed calibration, an unlit pixel's block at three eighths of the layer's colour and a lit one's at five eighths, never black or white, so that its pixels show, the blocks around the grid in proportion; with that contrast throughout if not given |
//! | `contrast` | `at TIME over TIME [EASING]`, the film's easing unless given, once the stretch is done: a display in blocks, a page's or a card's once averaged, rises from the contrast of its calibration to full contrast, an unlit pixel's block black and a lit one's the layer's colour at full, every count between in proportion, the blocks around the grid with them |
//! | `turn`    | `HUE\|#rrggbb at TIME over TIME [back at TIME over TIME] [EASING]`, `hue` before a hue: every block of a page's display turns to the colour, as bright as it was, and back to the layer's colour if it says so, both on the film's easing unless given |
//! | `new`     | `HUE\|#rrggbb fade TIME`, `hue` before a hue: the blocks a page lights for each piece of text it writes are lit in the colour, which fades to the layer's over the time on the tempo's easing |
//! | `title`   | `"TEXT" at TIME`: a card's title, written large at its top, fading in; a card shows a term or an exhibit reduced by the stepper |
//! | `example` | `at TIME spread TIME rise TIME gather TIME white TIME`: the beats of a card's example, one after another: written large in the middle, fading in; its words moved down to the bottom and apart; the terms of the parts rising from their words at once, each from its words' place and size to its own; the words gathered into the caption as the terms move together onto the white base that joins them, the applications and the lines down to them, which fades in where it stays; and the words and the term turned white |
//! | `say`     | `"WORDS" argument N\|function hue HUE\|#rrggbb`, repeated, in the order they are written: a part of the example and the part of the term it stands for, a closed term of its own: an argument of the component, counted from 1, or the function given them, the component with its definitions bound around it and applied to the arguments before the first that words stand for; written and drawn in that colour until the example turns white |
//! | `result`  | `"TEXT" hue HUE\|#rrggbb at TIME [unfold TIME] land TIME`: when the term turns to the colour, after its reduction; when the display it has become unfolds into its screen, for an exhibit that draws one; and when the words appear over the term in the colour, fading in as they set off, and move whole over everything on the card, shrinking to the end of the caption, after an `=` |
//! | `replay`  | `at TIME`, no earlier than its first move: the card replays everything inside its frame but its title, from its example's appearance to its first move, over and over at its own pace, fading out to black at the end of each time and in from black at the start of the next, on the tempo's easing over its short time |
//!
//! [`read`] turns the text into a [`Storyboard`], every name resolved and
//! every value checked, or fails with a [`StoryboardError`] whose
//! [`render`](StoryboardError::render) shows the line and column.

mod error;
mod model;
mod preview;
mod read;
#[cfg(test)]
mod tests;
mod values;
mod words;

pub use self::error::{StoryboardError, StoryboardErrorKind};
pub use self::model::{
    Appearance, Average, Beat, BeatPosition, Beats, CameraKey, CameraTarget, Caption,
    CaptionPosition, Card, Contrast, CopyTint, Corner, Counter, Engine, Fade, FadeOut, Film, Fit,
    Flight, FrameSize, Ground, Layer, LayerIndex, MarkRule, MarkSpec, Motion, Move, Newest,
    Outcome, Pace, PageCells, Palette, Place, Replay, RunDrawing, RunIndex, RunRegion, RunSpec,
    RunView, RunWindow, Said, Shot, ShotCounter, ShotIndex, SourceSpec, StandsFor, StepStyle,
    StepsSpec, Storyboard, Stretch, Tempo, Tone, Turn,
};
pub use self::preview::{EnlargeError, EnlargeOptions, PreviewError, PreviewOptions};
pub use self::read::read;

/// The storyboard of the stories model's film, as the crate keeps it.
#[cfg(test)]
pub(crate) fn stories() -> Storyboard {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards/stories.film");
    read(&std::fs::read_to_string(path).unwrap()).unwrap()
}
