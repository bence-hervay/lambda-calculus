//! A card: its title, its example in words and their beats, and its
//! result.

use crate::colour::Rgb;
use crate::time::Seconds;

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
