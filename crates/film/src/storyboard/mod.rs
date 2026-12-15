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
//! | `film SIZE RATE`   | first: the frame and its rate; `background`, `plain` (the colour of unmarked lines), `font unscii-8 scale N`, `counter CORNER` (the beta-steps shown so far, in white, and above them the BLC bits of the run's term shown), `tempo EASING SHORT LONG` (how every text and card moves, how long a fade takes and how long a move) |
//! | `palette`          | names and hues, in degrees, as pairs: `softmax 190`        |
//! | `shot NAME LENGTH` | a stretch of the film; shots follow one another            |
//! | `layer SHOT/NAME`  | a rectangle of the screen during a shot                    |
//! | `run NAME`         | a model's run, made once and shown by layers: `model FILE`, `tokenizer FILE` (llama2.c's), `prompt "TEXT"`, `tokens COUNT`, `window WIDTH,KEEP`, `page CxR`, `policy POLICY`, `draw TEMPERATURE [seed COUNT]` |
//!
//! | directive of a layer | forms |
//! |----------------------|-------|
//! | `source`  | `term "TEXT"`, named text in which the standard library's names stand for its components · `exhibit NAME`, a component on trivial arguments (see [`exhibit`](crate::source::exhibit)) · `same SHOT/LAYER`, the reduction an earlier layer shows, gone on with · `run NAME`, the term of a run at its beta-steps · `page NAME`, the page the run shows then |
//! | `engine`  | `stepper [normal-order\|applicative-order]`, the default for a term · `machine [copy-limit COUNT]`, the default for an exhibit: closed values up to so many nodes written where they are used |
//! | `tint`    | `HUE` or `#rrggbb`: the colour of what no mark colours |
//! | `region`  | `NAME hue HUE` or `NAME #rrggbb`, NAME one of embedding, attention, mlp, classifier, tables, step, sampling, loop, tokens, page: the colour of that region of a run's term, found by its structure |
//! | `whiten`  | `at TIME`: the colours of the regions turn to the layer's plain colour, over the tempo's long time on its easing |
//! | `tone`    | `linear` or `gamma POWER`: the light of a pixel as the share the lines cover raised to POWER (above 0, at most 4), so that dense and sparse parts both show texture; linear by default |
//! | `steps`   | `each TIME` · `per-frame COUNT` · `ramp FROM TO [EASING]` · `fill [EASING] [over TIME]`, smoothstep unless given · `hold`, counted from when the layer appears |
//! | `beat`    | `TIME at COUNT\|all\|start COMPONENT [N]\|end COMPONENT [N] [EASING\|exp first TIME double TIME]`, repeated, in order: where the reduction is at that time, a run's applications named by component and counted from 1, and how it goes there from the beat before: eased over the time between, smoothstep unless given, or `exp`, step after step from the beat before, the first step taking `first` and the rate of steps doubling every `double`, held once there and there at the time in any case; a layer paced by beats has no `steps` |
//! | `pace`    | `end COMPONENT N at TIME first TIME ratio PART floor TIME [EASING]`: beats for a run, the `N`th application of a component ending at the time given, the next one `first` later, and each after it in that part of the time of the one before, while that is at least `floor`: a reduction that slows down for one application and speeds up after it |
//! | `fade`    | `TIME [EASING]`: how long two states are mixed at the end of the first, smootherstep unless given |
//! | `style`   | `move [hold PART] [tint mix\|keep] [EASING] [outline changing [HUE\|#rrggbb]]`, one morph from each diagram to the next, its parts lit in the first half of the hold and back at rest in the second, the hold a part of every step however long, a quarter unless given; the copies of the argument land in a mix of its colour and the variable's, or keep its colour; smootherstep by default; `outline changing` frames every line that does more than move as it is, green unless given, with its middle drawn along it where its length changes · `fade`: how a step slow enough to watch is shown; `move` is the default |
//! | `mark`    | `NAME redex\|binder\|link\|argument\|contractum\|current\|term "TEXT" [hue HUE]`; the hue is the palette's of that name unless given; `binder` and `link` colour a step's binder and its link apart from its occurrences, `current` the arguments of the application a run is reducing |
//! | `border`  | `HUE` or `#rrggbb`: the colour of the thin frame around a layer that does not fill the screen |
//! | `camera`  | `at TIME fit whole\|mark NAME\|regions [NAME,NAME…]\|display [keep\|squeeze [FACTOR]] [margin PART] [EASING] [over TIME]`, smoothstep unless given; `display`, in a run's term, the part of the page's display that its screen unfolds from; a card's term is drawn on every frame as large as fits its room, at one scale across and down, its middle on the room's, so of its fit only the margin counts |
//! | `follow`  | `TIME`: how quickly the camera follows a target that moves; a card's camera does not follow, but fits its term on every frame |
//! | `place`   | `full` · `inset CORNER PART [by PART]`, of the frame's width and, if given, its height · `cell C,R of CxR`, counted from 1 |
//! | `appear`  | `at TIME [fade TIME]` · `leave at TIME`, fading on smoothstep |
//! | `fly`     | `at TIME over TIME to SHOT/LAYER REGION [EASING]`: the layer moves and shrinks onto the widest piece of a region in view of an earlier layer of the shot, fading as it lands, smoothstep unless given |
//! | `caption` | `FROM..TO "TEXT" [top\|bottom\|on REGION]`, across the layer or on the widest piece of a region of a run's term in view |
//! | `move`    | `at TIME [over TIME] to PLACE`, as `place` takes it: the layer moves and grows or shrinks to another place, over the tempo's long time unless given |
//! | `unfold`  | `at TIME over TIME [EASING]`, smoothstep unless given: a page is shown first as its display's diagram, a ribbon in which the rows of its screen lie one after another, and its rows then slide into their places while the rest of the diagram fades |
//! | `new`     | `HUE\|#rrggbb fade TIME`, `hue` before a hue: the pixels a page lights for each piece of text it writes are lit in the colour, which fades to the layer's over the time on the tempo's easing |
//! | `title`   | `"TEXT" at TIME`: a card's title, written large at its top, fading in; a card shows a term or an exhibit reduced by the stepper |
//! | `example` | `at TIME spread TIME rise TIME gather TIME white TIME`: the beats of a card's example, one after another: written large in the middle, fading in; its words moved down to the bottom and apart; the terms of the parts rising from their words at once, each from its words' place and size to its own; the words gathered into the caption as the terms move together onto the white base that joins them, the applications and the lines down to them, which fades in where it stays; and the words and the term turned white |
//! | `say`     | `"WORDS" argument N\|function hue HUE\|#rrggbb`, repeated, in the order they are written: a part of the example and the part of the term it stands for, a closed term of its own: an argument of the component, counted from 1, or the function given them, the component with its definitions bound around it and applied to the arguments before the first that words stand for; written and drawn in that colour until the example turns white |
//! | `result`  | `"TEXT" hue HUE\|#rrggbb at TIME [unfold TIME] land TIME`: when the term turns to the colour, after its reduction; when the display it has become unfolds into its screen, for an exhibit that draws one; and when the words appear over the term in the colour, moving and shrinking to the end of the caption, after an `=`, as they fade in |
//! | `note`    | `"TEXT" at TIME`: a line written small under the caption, fading in |
//! | `replay`  | `at TIME`, no earlier than its first move: the card replays everything inside its frame but its title, from its example's appearance to its first move, over and over at its own pace, fading out to black at the end of each time and in from black at the start of the next, on the tempo's easing over its short time |
//!
//! [`read`] turns the text into a [`Storyboard`], every name resolved and
//! every value checked, or fails with a [`StoryboardError`] whose
//! [`render`](StoryboardError::render) shows the line and column.

mod error;
mod model;
mod read;
#[cfg(test)]
mod tests;
mod values;
mod words;

pub use self::error::{StoryboardError, StoryboardErrorKind};
pub use self::model::{
    Appearance, Beat, BeatPosition, Beats, CameraKey, CameraTarget, Caption, CaptionPosition, Card,
    CopyTint, Corner, Engine, Fade, Film, Fit, Flight, FrameSize, Layer, LayerIndex, MarkRule,
    MarkSpec, Motion, Move, Newest, Outcome, Pace, PageCells, Palette, Place, Replay, RunDrawing,
    RunIndex, RunRegion, RunSpec, RunView, RunWindow, Said, Shot, ShotIndex, SourceSpec, StandsFor,
    StepStyle, StepsSpec, Storyboard, Tempo, Tone, Unfold,
};
pub use self::read::read;
