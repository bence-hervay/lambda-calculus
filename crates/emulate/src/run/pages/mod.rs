//! The pages a run showed, drawn: every page of a display the run's
//! appends gave, made from its journal ([`Unpacker::value_term`]
//! replays a page the journal does not keep), its display drawn as a
//! diagram and every pixel's cell cut out of it and put in place, a
//! frame a page.
//!
//! [`printable_layout`] is the terminal a run shows its text on, and
//! [`hold_page_show`] the show a loop is handed to show it there.
//! [`page_screen`] draws one page's term, and [`write_page_frames`] writes
//! the page after every append of a journal, the prompt's among them,
//! averaged in boxes of an eighth of a cell ([`box_average`]) so that the
//! glyphs read at a small size. [`printable_interleaved`],
//! [`hold_interleaved_show`] and [`write_interleaved_frames`] do the same
//! on an interleaved display, whose pages are checked against the native
//! display of the same text and drawn from their graphs in blocks; and
//! [`rendered_displays`] finds, once every append is reduced
//! ([`render_intervals`]), where its display stands in the run's term
//! ([`display_place`]).

use std::fmt;
use std::io;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use lambda_diagram::export::{ExportError, GreymapEncoding};
use lambda_diagram::{Bitmap, DrawOptions, PictureFormat, PixelLimit, draw_with};
use lambda_library::DecodeError;
use lambda_library::components::control::generate::{HeldShow, PageSink};
use lambda_library::components::display::grid::{
    ScreenError, Shape, box_average, cell_side, screen,
};
use lambda_library::components::display::text::{GlyphSet, Page, TextLayout, TextLayoutError};
use lambda_library::components::text::token::{HeldVocabulary, TooManyNodes};
use lambda_library::evaluation::{Held, HeldName};
use lambda_library::{HeldTerm, Library};
use lambda_term::NodeLimit;
use lambda_term::{TermDigest, TermId, TermStore, term_digest};

use super::journal::{EntryIndex, Journal, RecordError, Sources, UnpackError, Unpacker};

mod interleaved;
#[cfg(test)]
mod tests;

pub use self::interleaved::{
    DiagramPlace, InterleavedFrames, RenderedDisplay, display_place, hold_interleaved_show,
    interleaved_greymap, printable_interleaved, render_intervals, rendered_displays,
    write_interleaved_frames,
};

/// Why a page could not be drawn.
#[derive(Debug)]
pub enum PageError {
    /// The journal failed to record the run, so an entry is not rebuilt
    /// as the run applied it.
    Journal(RecordError),
    /// The page could not be made from the journal.
    Unpack {
        /// The append whose page it is.
        entry: EntryIndex,
        /// What went wrong.
        error: UnpackError,
    },
    /// The append has no result.
    Unfinished {
        /// The append.
        entry: EntryIndex,
    },
    /// The term is not a page.
    NotAPage(DecodeError),
    /// The page's display is not the display of the text shown.
    OtherDisplay {
        /// The append whose page it is.
        entry: EntryIndex,
    },
    /// The display could not be drawn.
    Diagram(lambda_diagram::Error),
    /// The drawing is not a display of the layout's pixels and shape.
    Screen(ScreenError),
    /// A frame could not be written.
    Write {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        error: ExportError,
    },
    /// The directory could not be made.
    Directory {
        /// The directory.
        path: PathBuf,
        /// What went wrong.
        error: io::Error,
    },
}

impl fmt::Display for PageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Journal(error) => write!(formatter, "the journal failed to record: {error}"),
            Self::Unpack { entry, error } => write!(formatter, "entry {}: {error}", entry.index()),
            Self::Unfinished { entry } => {
                write!(formatter, "entry {} has no result", entry.index())
            }
            Self::NotAPage(error) => write!(formatter, "the term is not a page: {error}"),
            Self::OtherDisplay { entry } => write!(
                formatter,
                "entry {}: the page's display is not the display of the text shown",
                entry.index()
            ),
            Self::Diagram(error) => write!(formatter, "a page's display: {error}"),
            Self::Screen(error) => write!(formatter, "a page's screen: {error}"),
            Self::Write { path, error } => write!(formatter, "{}: {error}", path.display()),
            Self::Directory { path, error } => write!(formatter, "{}: {error}", path.display()),
        }
    }
}

impl std::error::Error for PageError {}

/// Nothing, if `journal` recorded its run whole; its failure otherwise,
/// as a page made from it would be made from an entry that lacks the
/// argument it could not keep.
fn recorded_whole(journal: &Journal) -> Result<(), PageError> {
    journal.failure().map_or(Ok(()), |failure| Err(PageError::Journal(failure.clone())))
}

/// A terminal of `cells` in unscii-8's printable ASCII characters, with
/// the default terminal's leading and pixels: a byte past them shows as
/// the replacement glyph.
///
/// # Errors
///
/// Fails if the terminal has no cells, or too many pixels.
pub fn printable_layout(cells: Shape) -> Result<Rc<TextLayout>, TextLayoutError> {
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range(' '..='~'));
    let (leading, binary) = (TextLayout::DEFAULT_LEADING, TextLayout::DEFAULT_BINARY);
    TextLayout::new(glyphs, cells, leading, binary).map(Rc::new)
}

/// The show of `vocabulary` on a page of `layout`, the show held as
/// `page` and the terminal as `terminal`, whose term is built in
/// `library`'s store within `limit` nodes.
///
/// # Errors
///
/// Fails, having built nothing of the show, if the terminal's term would
/// take more than `limit` nodes.
pub fn hold_page_show(
    library: &mut Library,
    vocabulary: HeldVocabulary,
    layout: &Rc<TextLayout>,
    limit: NodeLimit,
) -> Result<HeldShow<PageSink>, TooManyNodes> {
    let store = library.store_mut();
    let term = layout.term(store, limit)?;
    let terminal = Held::new(HeldName::new("terminal"), Rc::clone(layout));
    let terminal = HeldTerm::new(terminal, term.term(), store);
    Ok(HeldShow::new(HeldName::new("page"), vocabulary, terminal, library))
}

/// The screen of the page `page` of `layout`, in `store`: its display
/// drawn as a diagram, and every pixel's cell cut out of the ribbon of
/// rows the diagram is and put in its place.
///
/// # Errors
///
/// Fails if the term is not a page, or its display not one of the
/// layout's pixels and shape.
pub fn page_screen(
    store: &TermStore,
    page: TermId,
    layout: &TextLayout,
) -> Result<Bitmap, PageError> {
    let display = Page::display(store, page).map_err(PageError::NotAPage)?;
    let options = DrawOptions { limit: PixelLimit::UNLIMITED, ..DrawOptions::default() };
    let ribbon = draw_with(store, display, options).map_err(PageError::Diagram)?;
    screen(&ribbon, layout.binary().size(), layout.shape(), PixelLimit::UNLIMITED)
        .map_err(PageError::Screen)
}

/// The side of the boxes [`write_page_frames`] averages a screen in: an
/// eighth of a pixel's cell, so that every pixel of the display is eight
/// greys a side.
#[must_use]
pub fn eighth_of_a_cell(layout: &TextLayout) -> NonZeroU32 {
    NonZeroU32::new(cell_side(layout.binary().size()) / 8).unwrap_or(NonZeroU32::MIN)
}

/// What [`write_page_frames`] wrote.
#[derive(Debug)]
pub struct PageFrames {
    /// The frames, one an append.
    pub frames: usize,
    /// The last page's screen, at full resolution.
    pub last: Bitmap,
    /// The digest of the last page's term.
    pub last_digest: TermDigest,
}

/// Writes the page after every append of `sources.journal`
/// ([`shown`](super::journal::Journal::shown)), made from the journal, as
/// `frame-NNNN.png` in `directory`, averaged in boxes of an eighth of a
/// cell; gives the last page's screen and its term's digest.
///
/// # Errors
///
/// Fails if the journal failed to record the run, or a page cannot be
/// made, drawn or written; the frames before it stay written.
pub fn write_page_frames(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    layout: &TextLayout,
    directory: &Path,
) -> Result<Option<PageFrames>, PageError> {
    recorded_whole(sources.journal)?;
    std::fs::create_dir_all(directory)
        .map_err(|error| PageError::Directory { path: directory.to_path_buf(), error })?;
    let encoding = GreymapEncoding::of(PictureFormat::Png).expect("PNG holds greys");
    let side = eighth_of_a_cell(layout);
    let mut last = None;
    for (index, &append) in sources.journal.shown().iter().enumerate() {
        let value = sources.journal.entry(append).result;
        let value = value.ok_or(PageError::Unfinished { entry: append })?;
        let mut store = TermStore::new();
        let page = unpacker
            .value_term(sources, value, &mut store)
            .map_err(|error| PageError::Unpack { entry: append, error })?;
        let drawn = page_screen(&store, page, layout)?;
        let greys = box_average(&drawn, side, PixelLimit::UNLIMITED).map_err(PageError::Screen)?;
        let path = directory.join(format!("frame-{index:04}.png"));
        std::fs::File::create(&path)
            .map_err(ExportError::from)
            .and_then(|file| encoding.write(&greys, io::BufWriter::new(file)))
            .map_err(|error| PageError::Write { path, error })?;
        last = Some(PageFrames {
            frames: index + 1,
            last: drawn,
            last_digest: term_digest(&store, page),
        });
    }
    Ok(last)
}
