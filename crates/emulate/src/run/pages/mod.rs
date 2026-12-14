//! The pages a run showed, drawn: every page of a display the run's
//! appends gave, made from its journal ([`Unpacker::value_term`]
//! replays a page the journal does not keep), its display drawn as a
//! diagram and every pixel's cell cut out of it and put in place, a
//! frame a page.
//!
//! [`page_screen`] draws one page's term; [`averaged`] averages a screen
//! in square boxes, so that the glyphs read at a small size; and
//! [`write_page_frames`] writes the page after every append of a journal,
//! the prompt's among them, averaged in boxes of an eighth of a cell.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use lambda_diagram::export::{ExportError, GreymapEncoding};
use lambda_diagram::{
    Bitmap, Column, Dimensions, DrawOptions, Grey, Greymap, Height, PictureFormat, Pixel,
    PixelLimit, Row, Width, draw_with,
};
use lambda_library::components::display::grid::{ScreenError, cell_side, screen};
use lambda_library::components::display::text::TextLayout;
use lambda_term::{Index, Node, TermDigest, TermId, TermStore, term_digest};

use super::journal::{EntryIndex, Sources, UnpackError, Unpacker};

#[cfg(test)]
mod tests;

/// Why a page could not be drawn.
#[derive(Debug)]
pub enum PageError {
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
    /// The term is not a page: no tuple whose first field is a display.
    NotAPage,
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
            Self::Unpack { entry, error } => write!(formatter, "entry {}: {error}", entry.index()),
            Self::Unfinished { entry } => {
                write!(formatter, "entry {} has no result", entry.index())
            }
            Self::NotAPage => write!(formatter, "the term is not a page"),
            Self::Diagram(error) => write!(formatter, "a page's display: {error}"),
            Self::Screen(error) => write!(formatter, "a page's screen: {error}"),
            Self::Write { path, error } => write!(formatter, "{}: {error}", path.display()),
            Self::Directory { path, error } => write!(formatter, "{}: {error}", path.display()),
        }
    }
}

impl std::error::Error for PageError {}

/// The display of a page's term, its first field: a page is a tuple
/// `λf. f display …`.
fn display_of(store: &TermStore, page: TermId) -> Option<TermId> {
    let Node::Abs(mut body) = store.node(page) else { return None };
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(body) {
        fields.push(argument);
        body = function;
    }
    (store.node(body) == Node::Var(Index::ZERO)).then(|| fields.last().copied()).flatten()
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
    let display = display_of(store, page).ok_or(PageError::NotAPage)?;
    let options = DrawOptions { limit: PixelLimit::UNLIMITED, ..DrawOptions::default() };
    let ribbon = draw_with(store, display, options).map_err(PageError::Diagram)?;
    screen(&ribbon, layout.binary().size(), layout.shape(), PixelLimit::UNLIMITED)
        .map_err(PageError::Screen)
}

/// `screen` averaged in square boxes of `side` pixels, each the share of
/// its pixels that are lit, as a grey; the pixels past the last whole box
/// are left out.
///
/// # Panics
///
/// Panics if `side` is zero.
#[must_use]
pub fn averaged(screen: &Bitmap, side: u32) -> Greymap {
    assert!(side > 0, "a box has pixels");
    let dimensions = screen.dimensions();
    let (width, height) = (dimensions.width.get() / side, dimensions.height.get() / side);
    let dimensions = Dimensions::new(Width::new(width), Height::new(height));
    let mut greys = Greymap::new(dimensions, PixelLimit::UNLIMITED).expect("no limit");
    let area = u64::from(side) * u64::from(side);
    for row in 0..height {
        for column in 0..width {
            let mut lit = 0_u64;
            for y in 0..side {
                for x in 0..side {
                    let at = (Column::new(column * side + x), Row::new(row * side + y));
                    lit += u64::from(screen.get(at.0, at.1).is_some_and(Pixel::is_lit));
                }
            }
            let level = u8::try_from((255 * lit + area / 2) / area).expect("no more than 255");
            greys.set(Column::new(column), Row::new(row), Grey::new(level));
        }
    }
    greys
}

/// The side of the boxes [`write_page_frames`] averages a screen in: an
/// eighth of a pixel's cell, so that every pixel of the display is eight
/// greys a side.
#[must_use]
pub fn eighth_of_a_cell(layout: &TextLayout) -> u32 {
    (cell_side(layout.binary().size()) / 8).max(1)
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
/// Fails if a page cannot be made, drawn or written; the frames before it
/// stay written.
pub fn write_page_frames(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    layout: &TextLayout,
    directory: &Path,
) -> Result<Option<PageFrames>, PageError> {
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
        let path = directory.join(format!("frame-{index:04}.png"));
        std::fs::File::create(&path)
            .map_err(ExportError::from)
            .and_then(|file| encoding.write(&averaged(&drawn, side), io::BufWriter::new(file)))
            .map_err(|error| PageError::Write { path, error })?;
        last = Some(PageFrames {
            frames: index + 1,
            last: drawn,
            last_digest: term_digest(&store, page),
        });
    }
    Ok(last)
}
