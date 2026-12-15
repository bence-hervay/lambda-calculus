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
    InterleavedTextError, Layout,
};
use lambda_library::components::display::text::{GlyphSet, TextLayout};
use lambda_library::components::text::token::{HeldVocabulary, TooManyNodes};
use lambda_library::evaluation::{Held, HeldName};
use lambda_library::{HeldTerm, Library};
use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{
    Importer, Node, NodeLimit, TermDigest, TermId, TermStore, TermTable, term_digest,
};

use super::super::journal::{Interval, Journal, Sources, Unpacker};
use super::{PageError, recorded_whole};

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
/// Fails if the journal failed to record the run, or a page cannot be
/// made, is not a page, shows another display than expected, or cannot
/// be drawn or written; the frames before it stay written.
pub fn write_interleaved_frames(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    text: &InterleavedText,
    expected: impl Fn(usize) -> Bits,
    output: Option<(&Path, BlockSide)>,
) -> Result<Option<InterleavedFrames>, PageError> {
    recorded_whole(sources.journal)?;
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

/// A place in the diagram of a term, in pixels from its top left corner:
/// counted in `u64`, because the diagram of a run's term is far wider than
/// a picture can be.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DiagramPlace {
    /// The column, from the left edge.
    pub column: u64,
    /// The row, from the top.
    pub row: u64,
}

/// Where the grid of `display`, an interleaved display of `layout`, begins
/// in the diagram of `term` in the standard style, at its first
/// occurrence in the order of the tree; `None` if `term` does not hold
/// it. A subterm is drawn as it is alone, four columns further right for
/// every variable occurrence before it and two rows further down for
/// every binder above it, so the place is the display's own
/// [`display_origin`](Layout::display_origin) moved by as much.
///
/// It walks the graph of `term` twice, a step a node, and then the way
/// down to the occurrence.
#[must_use]
pub fn display_place(
    store: &TermStore,
    term: TermId,
    display: TermId,
    layout: Layout,
) -> Option<DiagramPlace> {
    let mut occurrences: TermTable<u64> = TermTable::new();
    tabulate(store, term, &mut occurrences, |_, folded| match folded {
        Folded::Var(_) => 1,
        Folded::Abs(body) => body,
        Folded::App(function, argument) => function.saturating_add(argument),
    });
    let mut holds: TermTable<bool> = TermTable::new();
    let found = tabulate(store, term, &mut holds, |subterm, folded| {
        subterm == display
            || match folded {
                Folded::Var(_) => false,
                Folded::Abs(body) => body,
                Folded::App(function, argument) => function || argument,
            }
    });
    if !found {
        return None;
    }
    let (mut at, mut before, mut binders) = (term, 0_u64, 0_u64);
    while at != display {
        match store.node(at) {
            Node::Var(_) => return None,
            Node::Abs(body) => {
                binders = binders.saturating_add(1);
                at = body;
            }
            Node::App(function, argument) => {
                if holds.get(function).copied().unwrap_or(false) {
                    at = function;
                } else {
                    let width = occurrences.get(function).copied().unwrap_or(0);
                    before = before.saturating_add(width);
                    at = argument;
                }
            }
        }
    }
    let origin = layout.display_origin();
    Some(DiagramPlace {
        column: before.saturating_mul(4).saturating_add(u64::from(origin.column.get())),
        row: binders.saturating_mul(2).saturating_add(u64::from(origin.row.get())),
    })
}

/// The appends of the run of `journal` that it reduced, in the order it
/// showed them, the prompt's first, each with the beta-steps of the run
/// before it and once it is reduced. An append on an interleaved display
/// renders its display last, so the display is whole from the end of its
/// interval on, until the next append's ends.
#[must_use]
pub fn render_intervals(journal: &Journal) -> Vec<Interval> {
    let shown = journal.shown();
    journal.intervals().into_iter().filter(|interval| shown.contains(&interval.entry)).collect()
}

/// An append of a run on an interleaved display, and the run's term once
/// it is reduced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RenderedDisplay {
    /// The append, its component and the beta-steps of the run before it
    /// and once it is reduced, its display rendered.
    pub interval: Interval,
    /// The run's term once the append is reduced, in the store it was made
    /// in.
    pub run: TermId,
    /// The page the append gave, in the same store.
    pub page: TermId,
    /// Its display.
    pub display: TermId,
    /// Where the display's grid begins in the diagram of the run's term
    /// at the end of the append, if the term holds it there.
    pub place: Option<DiagramPlace>,
}

/// Every append of `sources.journal` the run reduced, each with the page
/// it gave and where that page's display stands in the run's term once
/// the append is reduced: the term made with `unpacker` in `store`,
/// within `limit` nodes, forward from one append to the next, so that it
/// costs the run's beta-steps once.
///
/// # Errors
///
/// Fails if the journal failed to record the run, the run's term or a
/// page cannot be made, or a page is not a page.
pub fn rendered_displays(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    text: &InterleavedText,
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<Vec<RenderedDisplay>, PageError> {
    recorded_whole(sources.journal)?;
    let mut rendered = Vec::new();
    for interval in render_intervals(sources.journal) {
        let entry = interval.entry;
        let unpack = |error| PageError::Unpack { entry, error };
        let reached = unpacker.run_term_at(sources, interval.end, store, limit).map_err(unpack)?;
        let value = sources.journal.entry(entry).result.ok_or(PageError::Unfinished { entry })?;
        let page = unpacker.value_term(sources, value, store).map_err(unpack)?;
        let display = InterleavedPage::display(store, page).map_err(PageError::NotAPage)?;
        let place = display_place(store, reached.term, display, text.layout());
        rendered.push(RenderedDisplay { interval, run: reached.term, page, display, place });
    }
    Ok(rendered)
}
