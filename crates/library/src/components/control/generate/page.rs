//! A page of a display's text as the sink of the loop: every token's
//! bytes are written on the page with `display_text_append terminal page
//! bytes`, after the pending bytes of a character that a token began and
//! the next one finishes, so that the loop shows its text as a display.
//!
//! The append is [`Journaling::Shown`]: a journal replays the page and
//! lists the appends, so that the page at any point of a run is found. Its
//! force, `display_text_force`, takes the page apart, which an append
//! builds of values, its display written: between tokens the loop holds
//! the page whole, as a value.

use std::rc::Rc;

use super::Sink;
use crate::components::display::text::{Page, PageState, Terminal, TextLayout};
use crate::evaluation::{Built, Carried, Component, Evaluator, Journaling, Passed};
use crate::typed::{Byte, List};

/// `display_text_append terminal page bytes`, the append of [`PageSink`]:
/// the page with the bytes written after the pending ones, the terminal
/// held. A journal does not keep the page it gives, as large as the
/// display, but makes it again from the page before and the bytes. The
/// page is carried from the append before ([`Carried`]): in a staged
/// session whose policy [carries](crate::evaluation::Policy::carries) the
/// append, the root of that append, not the page entered again. No policy
/// should yet: held as a root, a page keeps a part of every page written
/// before it, which entered again it does not.
pub struct PageAppend;

impl Component for PageAppend {
    const NAME: &'static str = "display_text_append";
    type Arguments = (Built<Rc<TextLayout>, Terminal>, Carried<Page>, List<Byte>);
    type Result = Page;
    const JOURNALING: Journaling = Journaling::Shown;

    /// # Panics
    ///
    /// Panics if the page is not of the terminal: a caller's mistake.
    fn native<E: Evaluator>(
        _: &mut E,
        (terminal, page, bytes): Passed<'_, Self>,
    ) -> Result<PageState, E::Error> {
        Ok(page.appended(terminal.value(), bytes).unwrap_or_else(|error| panic!("{error}")))
    }
}

/// The page of a terminal, which the loop writes its text on: what is
/// shown is the page, `display_text_empty terminal` at first.
pub struct PageSink;

impl Sink for PageSink {
    type Value = Rc<TextLayout>;
    type Held = Terminal;
    type State = Page;
    type Append = PageAppend;
    const FORCE: &'static str = "display_text_force";
}
