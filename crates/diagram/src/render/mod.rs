//! From a term to a file, in a format chosen while the program runs.
//!
//! The stages of the crate each do one thing: [`layout`](crate::layout())
//! gives the lines of a term, [`draw`](crate::draw()) its pixels, and the
//! modules of [`export`](crate::export) write one or the other in one
//! format each. This module is the whole way in one call, for whoever
//! learns the format from a command line or the name of a file:
//!
//! * a [`Rendering`] is a [`PictureFormat`] together with the options and
//!   the limit that format takes, and nothing it would ignore;
//! * [`render()`] and [`render_with`] write the picture of a term to a
//!   writer;
//! * a [`Layouter`] does the same for many terms of one
//!   store with [`Layouter::render`](crate::Layouter::render), or in two
//!   steps: [`Layouter::picture`](crate::Layouter::picture) makes a
//!   [`Picture`], which is everything that can be refused, and
//!   [`Picture::write`] writes it, which only the writer can fail. A file
//!   is then created only for a picture there is.
//!
//! Pictures of several terms line up when they are drawn on one canvas:
//! [`Layouter::canvas`](crate::Layouter::canvas) makes a blank picture
//! large enough for all of them and
//! [`Layouter::redraw`](crate::Layouter::redraw) shows one term after
//! another on it.
//!
//! | file           | what it holds                                             |
//! |----------------|-----------------------------------------------------------|
//! | `rendering.rs` | a format with what it takes: [`Rendering`]                |
//! | `options.rs`   | what the one-shot entry point is told: [`RenderOptions`]  |
//! | `picture.rs`   | a picture made and ready to be written: [`Picture`]       |
//! | `worker.rs`    | pictures of many terms: the methods of the layouter       |

mod canvas_size;
mod options;
mod picture;
mod rendering;
#[cfg(test)]
mod tests;
mod worker;

use std::io::Write;

use lambda_term::{TermId, TermStore};

pub use self::canvas_size::CanvasSize;
pub use self::options::RenderOptions;
pub use self::picture::Picture;
pub use self::rendering::Rendering;
use crate::error::Error;
use crate::export::PictureFormat;
use crate::layout::Layouter;

/// Writes the picture of `term` to `writer` in `format`: in the standard
/// style, with the defaults of the format and within its default limit.
///
/// ```
/// use lambda_diagram::{PictureFormat, render};
/// use lambda_term::{Index, TermStore};
///
/// // K = λx. λy. x
/// let mut store = TermStore::new();
/// let x = store.var(Index::new(1));
/// let k = store.abs_many(2, x);
///
/// let mut text = Vec::new();
/// render(&store, k, PictureFormat::Ascii, &mut text)?;
/// assert_eq!(text, b"___\n_|_\n |\n");
///
/// let mut file = Vec::new();
/// render(&store, k, PictureFormat::Png, &mut file)?;
/// assert!(file.starts_with(b"\x89PNG"));
/// # Ok::<(), lambda_diagram::Error>(())
/// ```
///
/// # Errors
///
/// Fails, before anything is written, if the diagram is larger than the
/// limit of the format allows, than a picture can be, or than the format
/// can hold. Fails if `writer` does.
pub fn render(
    store: &TermStore,
    term: TermId,
    format: PictureFormat,
    writer: impl Write,
) -> Result<(), Error> {
    render_with(store, term, RenderOptions::of(format), writer)
}

/// Writes the picture of `term` to `writer` as `options` say.
///
/// To write the pictures of many terms of one store, keep a
/// [`Layouter`] and use [`Layouter::render`].
///
/// # Errors
///
/// As for [`render()`], with the limit of `options`.
pub fn render_with(
    store: &TermStore,
    term: TermId,
    options: RenderOptions,
    writer: impl Write,
) -> Result<(), Error> {
    Layouter::new(options.style).render(store, term, options.rendering, writer)
}
