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
use crate::evaluation::{Built, Carried, Carrying, Component, Evaluator, Journaling, Passed};
use crate::typed::{Byte, List};

/// `display_text_append terminal page bytes`, the append of [`PageSink`]:
/// the page with the bytes written after the pending ones, the terminal
/// held. A journal does not keep the page it gives, as large as the
/// display, but makes it again from the page before and the bytes. The
/// page is carried from the append before ([`Carried`]) as the root of
/// that append in a staged session, not the page entered again, unless a
/// policy enters it ([`Policy::carrying`](crate::evaluation::Policy::carrying)).
///
/// Measured on the default page of forty cells by twelve, over a
/// thousand tokens with the session collecting: a page held as a root
/// takes the same beta-steps as one entered again and about a twentieth
/// less time an append, the store's work of building and compiling the
/// page saved; it holds the display in the heap, about as many objects as
/// the cells written on it make, which stops growing once the page is
/// full, where a page entered again holds a hundredth of that.
pub struct PageAppend;

impl Component for PageAppend {
    const NAME: &'static str = "display_text_append";
    type Arguments = (Built<Rc<TextLayout>, Terminal>, Carried<Page>, List<Byte>);
    type Result = Page;
    const JOURNALING: Journaling = Journaling::Shown;
    const CARRYING: Carrying = Carrying::Root;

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
