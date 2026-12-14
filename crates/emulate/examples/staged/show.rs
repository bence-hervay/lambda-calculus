//! A run in a rolling window that shows its text on a page of a display,
//! a token at a time, and the page after every token drawn from the
//! run's journal.

use std::convert::Infallible;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use lambda_diagram::export::GreymapEncoding;
use lambda_diagram::{
    Bitmap, BitmapEncoding, Column, Dimensions, DrawOptions, Grey, Greymap, Height, PictureFormat,
    Pixel, PixelLimit, Row, Width, draw_with,
};
use lambda_emulate::TokenId;
use lambda_emulate::llama2c::decode_all;
use lambda_emulate::run::hold_vocabulary;
use lambda_emulate::run::journal::{Journal, Sources, Unpacker};
use lambda_emulate::run::window::{self, Drawing, WindowOptions};
use lambda_library::components::control::generate::{
    GenerateWindowDrawnShown, GenerateWindowShown, HeldShow, PageSink,
};
use lambda_library::components::display::grid::{Shape, cell_side, screen};
use lambda_library::components::display::text::{GlyphSet, Page, PageState, TextLayout};
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{HeldModel, LlamaGeneration};
use lambda_library::components::text::token::Vocabulary;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{Evaluator, Held, HeldName, Policy, Staged};
use lambda_library::number::Natural;
use lambda_library::{Encoding, HeldTerm, Library};
use lambda_reduce::{Fuel, MachineOptions};
use lambda_syntax::blc::BitLimit;
use lambda_term::{Index, Node, TermId, TermStore, term_digest};

/// What a shown run is asked for: the page's cells, the prompt's text,
/// and the directory its frames are written to, if any.
pub(crate) struct ShowRequest<'a> {
    /// The page's cells.
    pub cells: Shape,
    /// The prompt's text, shown on the page before the loop.
    pub prompt: &'a [u8],
    /// The directory of the frames.
    pub frames: Option<&'a str>,
}

/// Runs the model's loop that shows its text on a page of unscii-8's
/// printable characters, in the default terminal's pixels, from the page
/// that shows the prompt; checks the tokens are `native`'s and the last
/// page the native page of the same text; states what every token's append
/// took; and, if the request asks, draws the page after every token from
/// the journal into a frame.
pub(crate) fn shown(
    library: &mut Library,
    (model, vocabulary): (&HeldModel, &Rc<Vocabulary>),
    (prompt, options, drawing): (&[TokenId], WindowOptions, Drawing<&HeldSamplingTable>),
    request: &ShowRequest<'_>,
    policy: impl Policy,
    native: &[TokenId],
) -> Result<(), String> {
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range(' '..='~'));
    let (leading, binary) = (TextLayout::DEFAULT_LEADING, TextLayout::DEFAULT_BINARY);
    let layout = TextLayout::new(glyphs, request.cells, leading, binary);
    let layout = Rc::new(layout.map_err(|error| error.to_string())?);
    let store = library.store_mut();
    let term = layout.term(store, DEFAULT_NODE_LIMIT).map_err(|error| error.to_string())?;
    let terminal = Held::new(HeldName::new("terminal"), Rc::clone(&layout));
    let terminal = HeldTerm::new(terminal, term.term(), store);
    let held_vocabulary = hold_vocabulary(
        library,
        HeldName::new("vocabulary"),
        Rc::clone(vocabulary),
        DEFAULT_NODE_LIMIT,
    )
    .map_err(|error| error.to_string())?;
    let show = HeldShow::<PageSink>::new(HeldName::new("page"), held_vocabulary, terminal, library);
    let first = PageState::empty(&layout).appended(&layout, request.prompt);
    let first = first.map_err(|error| error.to_string())?;
    let (count, end) = (Natural::from(options.count), options.end);
    let size = (Natural::from(options.width), Natural::from(options.keep));
    let prompt = prompt.to_vec();
    let started = Instant::now();
    let journal = Journal::new(BitLimit::DEFAULT);
    let mut run = Staged::with_observer(library, policy, journal, Fuel::UNLIMITED);
    let shown = match drawing {
        Drawing::Greatest => run.apply::<GenerateWindowShown<LlamaGeneration, PageSink>>((
            model, &show, &first, &count, &end, &size, &prompt,
        )),
        Drawing::Drawn { table, seed } => {
            let from = (Natural::from(seed), first.clone());
            run.apply::<GenerateWindowDrawnShown<LlamaGeneration, PageSink>>((
                model, table, &show, &from, &count, &end, &size, &prompt,
            ))
        }
    };
    let (tokens, page) = shown.map_err(|error| error.to_string())?;
    let journal = run.into_observer();
    let seconds = started.elapsed().as_secs_f64();
    let previous = prompt.last().copied();
    let decoded = decode_all(vocabulary, previous, &tokens).map_err(|error| error.to_string())?;
    let text = [request.prompt, &decoded].concat();
    println!("{}\n", String::from_utf8_lossy(&text));
    if tokens != *native {
        return Err("the shown run's tokens are not the native pass's".to_owned());
    }
    let whole = PageState::empty(&layout).appended(&layout, &text);
    if page != whole.map_err(|error| error.to_string())? {
        return Err("the page the run shows is not the native page of its text".to_owned());
    }
    let appends = journal.shown().to_vec();
    if appends.len() != tokens.len() {
        return Err(format!("{} tokens and {} appends", tokens.len(), appends.len()));
    }
    let mut table = String::from("token\tid\ttext\tentry\tbeta-steps\treplays\n");
    let (mut total, mut greatest) = (0, 0);
    let mut before = previous;
    for (index, (&append, &token)) in appends.iter().zip(&tokens).enumerate() {
        let entry = journal.entry(append);
        let beta_steps = entry.cost_in_run.map_or(0, |cost| cost.beta_steps);
        let replays = entry.result.map_or(0, |value| journal.value(value).replays());
        let piece = decode_all(vocabulary, before, &[token]).map_err(|error| error.to_string())?;
        let piece = String::from_utf8_lossy(&piece).escape_debug().to_string();
        let line = (index + 1, token.get(), append.index());
        table += &format!("{}\t{}\t{piece}\t{}\t{beta_steps}\t{replays}\n", line.0, line.1, line.2);
        (total, greatest, before) = (total + beta_steps, greatest.max(beta_steps), Some(token));
    }
    println!(
        "{} tokens shown on a page of {} × {} cells in {seconds:.1} s, the same tokens as the \
         native pass and the native page of the same text. The appends took {total} beta-steps \
         as terms, {} a token on average and {greatest} at most; the journal holds {} entries.",
        tokens.len(),
        request.cells.columns,
        request.cells.rows,
        total / tokens.len().max(1) as u64,
        journal.len()
    );
    let Some(directory) = request.frames else {
        print!("{table}");
        return Ok(());
    };
    let directory = Path::new(directory);
    std::fs::create_dir_all(directory).map_err(|error| format!("{directory:?}: {error}"))?;
    write_file(&directory.join("appends.tsv"), table.as_bytes())?;
    let mut held = window::held_table(model, drawing);
    held.vocabulary(show.vocabulary(), DEFAULT_NODE_LIMIT);
    held.built(show.held(), |layout: &Rc<TextLayout>, store: &mut TermStore| {
        layout.term(store, DEFAULT_NODE_LIMIT).map(|terminal| terminal.term().term())
    });
    held.built(show.show(), |(): &(), store: &mut TermStore| {
        Ok::<_, Infallible>(show.term_in(library, store))
    });
    let sources = Sources { journal: &journal, library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let started = Instant::now();
    let mut store = TermStore::new();
    let term = <Page>::encode(&first, &mut store).term();
    let side = (cell_side(layout.binary().size()) / 8).max(1);
    let path = directory.join(format!("frame-{:04}.png", 0));
    write_greys(&path, &boxes(&screen_of(&store, term, &layout)?, side)?)?;
    for (index, &append) in appends.iter().enumerate() {
        let shown = journal.shown_at(append).ok_or("an append shows a page")?;
        let value = journal.entry(shown).result.ok_or("an append finished")?;
        let mut store = TermStore::new();
        let term = unpacker.value_term(sources, value, &mut store).map_err(|e| e.to_string())?;
        let drawn = screen_of(&store, term, &layout)?;
        let path = directory.join(format!("frame-{:04}.png", index + 1));
        write_greys(&path, &boxes(&drawn, side)?)?;
        if index + 1 == appends.len() {
            let native = <Page>::encode(&page, &mut store).term();
            if term_digest(&store, native) != term_digest(&store, term) {
                return Err("the last page made from the journal is not the native one".into());
            }
            let crop = cropped(&drawn, 3)?;
            write_bitmap(&directory.join("last-crop.png"), &crop)?;
            write_bitmap(&directory.join("last-full.png"), &drawn)?;
        }
    }
    println!(
        "{} frames, the prompt's page and the page after every token made from the journal, \
         drawn in boxes of {side} pixels, an eighth of a cell, in {:.1} s; the last page is the \
         native page's term. Written to {}.",
        appends.len() + 1,
        started.elapsed().as_secs_f64(),
        directory.display()
    );
    Ok(())
}

/// The display of a page's term, its first field.
fn display_of(store: &TermStore, page: TermId) -> Option<TermId> {
    let Node::Abs(mut body) = store.node(page) else { return None };
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(body) {
        fields.push(argument);
        body = function;
    }
    (store.node(body) == Node::Var(Index::ZERO)).then(|| fields.last().copied()).flatten()
}

/// The screen of the display of the page `page` of `layout`: its diagram
/// drawn, and every pixel's cell cut out of the ribbon and put in place.
fn screen_of(store: &TermStore, page: TermId, layout: &TextLayout) -> Result<Bitmap, String> {
    let display = display_of(store, page).ok_or("a page has a display")?;
    let options = DrawOptions { limit: PixelLimit::UNLIMITED, ..DrawOptions::default() };
    let ribbon = draw_with(store, display, options).map_err(|error| error.to_string())?;
    let size = layout.binary().size();
    screen(&ribbon, size, layout.shape(), PixelLimit::UNLIMITED).map_err(|error| error.to_string())
}

/// The screen averaged in boxes of `side`, as greys.
fn boxes(screen: &Bitmap, side: u32) -> Result<Greymap, String> {
    let dimensions = screen.dimensions();
    let (width, height) = (dimensions.width.get() / side, dimensions.height.get() / side);
    let dimensions = Dimensions::new(Width::new(width), Height::new(height));
    let mut greys =
        Greymap::new(dimensions, PixelLimit::UNLIMITED).map_err(|error| error.to_string())?;
    let area = u64::from(side * side);
    for row in 0..height {
        for column in 0..width {
            let mut lit = 0u64;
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
    Ok(greys)
}

/// The top left of `screen`, a `part`th of its width and of its height.
fn cropped(screen: &Bitmap, part: u32) -> Result<Bitmap, String> {
    let dimensions = screen.dimensions();
    let (width, height) = (dimensions.width.get() / part, dimensions.height.get() / part);
    let dimensions = Dimensions::new(Width::new(width), Height::new(height));
    let mut crop =
        Bitmap::new(dimensions, PixelLimit::UNLIMITED).map_err(|error| error.to_string())?;
    for row in 0..height {
        for column in 0..width {
            let at = (Column::new(column), Row::new(row));
            if screen.get(at.0, at.1).is_some_and(Pixel::is_lit) {
                crop.set(at.0, at.1, Pixel::Lit);
            }
        }
    }
    Ok(crop)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
    file.write_all(bytes).map_err(|error| format!("{}: {error}", path.display()))
}

fn write_greys(path: &Path, greys: &Greymap) -> Result<(), String> {
    let file = File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
    GreymapEncoding::of(PictureFormat::Png)
        .expect("a PNG holds greys")
        .write(greys, BufWriter::new(file))
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn write_bitmap(path: &Path, bitmap: &Bitmap) -> Result<(), String> {
    let file = File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
    BitmapEncoding::of(PictureFormat::Png)
        .expect("a PNG holds a bitmap")
        .write(bitmap, BufWriter::new(file))
        .map_err(|error| format!("{}: {error}", path.display()))
}
