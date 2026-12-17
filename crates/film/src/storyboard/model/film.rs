//! The film as a whole: its size, rate, tempo and palette, its shots, and
//! the counter in their corner.

use lambda_syntax::Span;
use lambda_term::option::named_option;

use crate::colour::{Hue, Rgb};
use crate::time::{Easing, FrameRate, Seconds};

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
