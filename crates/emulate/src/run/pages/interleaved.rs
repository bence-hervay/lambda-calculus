//! The pages a run showed on an interleaved display: the show a loop is
//! handed, and every page the run's appends gave, made from its journal,
//! its display checked against the native display of the same text, term
//! for term, and drawn from its graph in blocks, each block's grey its
//! brightness, so that the glyphs read in a picture of any size.

use std::io;
use std::path::Path;
use std::rc::Rc;

use lambda_diagram::export::{ExportError, GreymapEncoding};
use lambda_diagram::{Column, Grey, Greymap, Layouter, PictureFormat, PixelLimit, Row, Style};
use lambda_library::components::control::generate::HeldShow;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::{
    Bits, BlockSide, Cycles, InterleavedPage, InterleavedSink, InterleavedText,
    InterleavedTextError,
};
use lambda_library::components::display::text::{GlyphSet, TextLayout};
use lambda_library::components::text::token::{HeldVocabulary, TooManyNodes};
use lambda_library::evaluation::{Held, HeldName};
use lambda_library::{HeldTerm, Library};
use lambda_term::{Importer, NodeLimit, TermDigest, TermId, TermStore, term_digest};

use super::super::journal::{Sources, Unpacker};
use super::PageError;

/// An interleaved display of `cells` in unscii-8's printable ASCII
/// characters, with the default terminal's leading, `cycles` a pixel: a
/// byte past them shows as the replacement glyph.
///
/// # Errors
///
/// Fails if the display has no cells, or would be too large.
pub fn printable_interleaved(
    cells: Shape,
    cycles: Cycles,
) -> Result<Rc<InterleavedText>, InterleavedTextError> {
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range(' '..='~'));
    InterleavedText::new(glyphs, cells, TextLayout::DEFAULT_LEADING, cycles).map(Rc::new)
}

/// The show of `vocabulary` on a page of `text`, the show held as `page`
/// and the terminal as `terminal`, whose term is built in `library`'s
/// store within `limit` nodes.
///
/// # Errors
///
/// Fails, having built nothing of the show, if the terminal's term would
/// take more than `limit` nodes.
pub fn hold_interleaved_show(
    library: &mut Library,
    vocabulary: HeldVocabulary,
    text: &Rc<InterleavedText>,
    limit: NodeLimit,
) -> Result<HeldShow<InterleavedSink>, TooManyNodes> {
    let store = library.store_mut();
    let term = text.term(store, limit)?;
    let terminal = Held::new(HeldName::new("terminal"), Rc::clone(text));
    let terminal = HeldTerm::new(terminal, term.term(), store);
    Ok(HeldShow::new(HeldName::new("page"), vocabulary, terminal, library))
}

/// The display `display` of `text`, in `store`, drawn from its graph in
/// blocks of `side` pixels of its diagram, each block's grey its
/// brightness, the densities of an unlit and a lit pixel three eighths and
/// five eighths of the way up.
///
/// # Errors
///
/// Fails if the display's diagram cannot be laid out.
pub fn interleaved_greymap(
    store: &TermStore,
    display: TermId,
    text: &InterleavedText,
    side: BlockSide,
) -> Result<Greymap, lambda_diagram::Error> {
    let layout = text.layout();
    let frame = layout.averaging(side);
    let coverages = Layouter::new(Style::Standard).frame_coverage(
        store,
        display,
        frame,
        PixelLimit::UNLIMITED,
    )?;
    let dimensions = coverages.dimensions();
    let mut greymap = Greymap::new(dimensions, PixelLimit::UNLIMITED)?;
    for row in 0..dimensions.height.get() {
        for column in 0..dimensions.width.get() {
            let (column, row) = (Column::new(column), Row::new(row));
            let coverage = coverages.get(column, row).expect("a pixel of the frame");
            let level = (layout.brightness(coverage) * 255.0).round().clamp(0.0, 255.0);
            greymap.set(column, row, Grey::new(level as u8));
        }
    }
    Ok(greymap)
}

/// What [`write_interleaved_frames`] checked and wrote.
#[derive(Debug)]
pub struct InterleavedFrames {
    /// The frames, one an append.
    pub frames: usize,
    /// The digest of the last page's term.
    pub last_digest: TermDigest,
    /// The nodes of the last page's display.
    pub display_nodes: usize,
}

/// Makes the page after every append of `sources.journal` from the
/// journal, checks that its display is the term of the display `expected`
/// gives for that append, the same term, and writes it as
/// `frame-NNNN.png` in `directory` if one is given, drawn in blocks of
/// `side`.
///
/// # Errors
///
/// Fails if a page cannot be made, is not a page, shows another display
/// than expected, or cannot be drawn or written; the frames before it
/// stay written.
pub fn write_interleaved_frames(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    text: &InterleavedText,
    expected: impl Fn(usize) -> Bits,
    output: Option<(&Path, BlockSide)>,
) -> Result<Option<InterleavedFrames>, PageError> {
    if let Some((directory, _)) = output {
        std::fs::create_dir_all(directory)
            .map_err(|error| PageError::Directory { path: directory.to_path_buf(), error })?;
    }
    let encoding = GreymapEncoding::of(PictureFormat::Png).expect("PNG holds greys");
    let mut last = None;
    for (index, &append) in sources.journal.shown().iter().enumerate() {
        let value = sources.journal.entry(append).result;
        let value = value.ok_or(PageError::Unfinished { entry: append })?;
        let mut store = TermStore::new();
        let page = unpacker
            .value_term(sources, value, &mut store)
            .map_err(|error| PageError::Unpack { entry: append, error })?;
        let display = InterleavedPage::display(&store, page).map_err(PageError::NotAPage)?;
        let native = expected(index)
            .term(&mut store, NodeLimit::UNLIMITED)
            .expect("no limit on the native display")
            .term();
        if display != native {
            return Err(PageError::OtherDisplay { entry: append });
        }
        if let Some((directory, side)) = output {
            let greys =
                interleaved_greymap(&store, display, text, side).map_err(PageError::Diagram)?;
            let path = directory.join(format!("frame-{index:04}.png"));
            std::fs::File::create(&path)
                .map_err(ExportError::from)
                .and_then(|file| encoding.write(&greys, io::BufWriter::new(file)))
                .map_err(|error| PageError::Write { path, error })?;
        }
        last = Some(InterleavedFrames {
            frames: index + 1,
            last_digest: term_digest(&store, page),
            display_nodes: {
                let mut alone = TermStore::new();
                Importer::new().import(&store, display, &mut alone);
                alone.len()
            },
        });
    }
    Ok(last)
}
