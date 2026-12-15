//! A page of an interleaved display as the sink of a loop: every token's
//! bytes are written on the page with `display_interleaved_append
//! terminal page bytes`, which leaves the page's display rendered, so
//! that between tokens the loop holds the display itself, a value whose
//! normal form is the display of the text so far.

use std::rc::Rc;

use super::{InterleavedPage, InterleavedPageState, InterleavedTerminal, InterleavedText};
use crate::components::control::generate::Sink;
use crate::evaluation::{Built, Carried, Carrying, Component, Evaluator, Journaling, Passed};
use crate::typed::{Byte, List};

/// `display_interleaved_append terminal page bytes`, the append of
/// [`InterleavedSink`]: the page with the bytes written after the pending
/// ones and its display rendered, the terminal held. As a text page's
/// append, it is shown ([`Journaling::Shown`]), a journal making the page
/// again from the page before and the bytes, and the page is carried from
/// the append before as its root ([`Carrying::Root`]).
pub struct InterleavedAppend;

impl Component for InterleavedAppend {
    const NAME: &'static str = "display_interleaved_append";
    type Arguments =
        (Built<Rc<InterleavedText>, InterleavedTerminal>, Carried<InterleavedPage>, List<Byte>);
    type Result = InterleavedPage;
    const JOURNALING: Journaling = Journaling::Shown;
    const CARRYING: Carrying = Carrying::Root;

    /// # Panics
    ///
    /// Panics if the page is not of the terminal: a caller's mistake.
    fn native<E: Evaluator>(
        _: &mut E,
        (terminal, page, bytes): Passed<'_, Self>,
    ) -> Result<InterleavedPageState, E::Error> {
        Ok(page.appended(terminal.value(), bytes).unwrap_or_else(|error| panic!("{error}")))
    }
}

/// The page of an interleaved display, which a loop writes its text on:
/// what is shown is the page, `display_interleaved_empty terminal` at
/// first.
pub struct InterleavedSink;

impl Sink for InterleavedSink {
    type Value = Rc<InterleavedText>;
    type Held = InterleavedTerminal;
    type State = InterleavedPage;
    type Append = InterleavedAppend;
    const FORCE: &'static str = "display_interleaved_force";
}
