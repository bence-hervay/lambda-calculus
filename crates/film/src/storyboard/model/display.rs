//! How a layer shows a display: averaged over blocks, stretched, raised
//! to full contrast, turned to a colour, its newest text lit.

use crate::colour::Rgb;
use crate::time::{Easing, Seconds};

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
