//! Cards: a component introduced by its title, an example in words from
//! which the parts of its term rise and are put together, the reduction,
//! and the result in words, written after the example.
//!
//! An example's beats come one after another, each a fade or a move of
//! the film's [`Tempo`]: its one easing, a short time for every fade and a
//! long one for every move. The example is written large in the middle;
//! its words move down to the bottom of the card and apart; from the words
//! of every part at once the part's term rises, a closed term drawn as it
//! is drawn on its own, starting where its words are and as large, and
//! moving to its place, growing to its size and fading in, as the words
//! stay where they are; the words gather into the caption as the terms
//! move together onto the base that joins them, the applications and the
//! lines down to them, white, which fades in where it stays; the words and
//! the term turn white; the term is reduced, the bits of binary lambda
//! calculus of the term it has reached in the card's top right corner
//! below its count of beta-steps; it turns to the colour of the result;
//! and the result's words appear over it, in that colour, fading in as
//! they set off and then whole, over everything on the card, moving and
//! shrinking to the end of the caption, after an `=`.

mod assembly;
mod layout;
mod replay;
mod words;
mod writing;

pub(super) use self::assembly::draw_parts;
pub(super) use self::layout::{Counts, Layout, Widest};
pub(super) use self::replay::replayed;
pub(super) use self::words::{part_colour, risen_boxes, said_boxes, said_parts, word_boxes};
pub(super) use self::writing::{Lettering, Writing, write_texts};

/// The words and beats of an example the tests of a card share.
#[cfg(test)]
mod examples {
    use crate::colour::Rgb;
    use crate::storyboard::{Beats, Said, StandsFor};
    use crate::time::Seconds;

    /// Words in grey that stand for `stands_for`.
    pub(super) fn said(text: &str, stands_for: StandsFor) -> Said {
        Said { text: text.into(), stands_for, colour: Rgb::grey(0.5) }
    }

    /// An example's beats a second and a half apart.
    pub(super) fn beats() -> Beats {
        let at = |seconds| Seconds::new(seconds).unwrap();
        Beats {
            appears: at(0.0),
            spreads: at(1.0),
            rises: at(2.5),
            gathers: at(4.0),
            whitens: at(5.5),
        }
    }
}
