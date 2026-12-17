//! A run in a rolling window that shows its text on a page of a display,
//! a token at a time, and the page after every token drawn from the
//! run's journal.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use crate::failure::{Failure, check_failed, file_failed, refused};
use lambda_diagram::export::GreymapEncoding;
use lambda_diagram::{
    Bitmap, BitmapEncoding, Column, Dimensions, Greymap, Height, Layouter, PictureFormat, Pixel,
    PixelLimit, Row, Style, Width,
};
use lambda_emulate::TokenId;
use lambda_emulate::llama2c::{BEGINNING, decode_all};
use lambda_emulate::run::hold_vocabulary;
use lambda_emulate::run::journal::{Journal, Sources, Unpacker};
use lambda_emulate::run::pages::{
    InterleavedFrames, PageFrames, eighth_of_a_cell, hold_interleaved_show, hold_page_show,
    page_screen, printable_interleaved, printable_layout, rendered_displays,
    write_interleaved_frames, write_page_frames,
};
use lambda_emulate::run::timelapse::run_beta_steps;
use lambda_emulate::run::window::{
    self, Drawing, PromptTokens, ShownPrompt, ShownRun, WindowOptions,
};
use lambda_library::components::control::generate::{HeldShow, PageSink};
use lambda_library::components::display::grid::{Shape, box_average};
use lambda_library::components::display::interleaved::{
    Cycles, InterleavedPage, InterleavedPageState, InterleavedSink, InterleavedText,
};
use lambda_library::components::display::text::{Page, PageState, TextLayout};
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{
    HeldModel, LlamaGeneration, ProgramOptions, shown_program,
};
use lambda_library::components::text::blc::BlcStream;
use lambda_library::components::text::token::Vocabulary;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{HeldName, Policy};
use lambda_library::{Encoding, Library};
use lambda_reduce::{Fuel, MachineOptions, Normalizer, ReadBackLimit};
use lambda_syntax::blc::{self, BitLimit, Bits};
use lambda_term::{NodeLimit, TermStore, term_digest};

/// What a shown run is asked for: the page's cells, the prompt's text,
/// the directory its frames are written to and the file its program is
/// written to, if any.
pub(crate) struct ShowRequest<'a> {
    /// The page's cells.
    pub cells: Shape,
    /// The cycles of an interleaved display, if the page is one.
    pub cycles: Option<Cycles>,
    /// The prompt's text, shown on the page before the loop.
    pub prompt: &'a [u8],
    /// The directory of the frames.
    pub frames: Option<&'a str>,
    /// The file of the program.
    pub program: Option<&'a str>,
    /// Whether to say which applications touched the session.
    pub touched: bool,
}

/// Runs the model's loop that shows its text on a page of unscii-8's
/// printable characters, in the default terminal's pixels, from the page
/// that shows the prompt; checks the tokens are `native`'s and the last
/// page the native page of the same text; states what every token's append
/// took; and, if the request asks, draws the page after every token from
/// the journal into a frame, and writes the program that shows the same
/// text on the same page, reads it back and reduces it.
pub(crate) fn shown(
    library: &mut Library,
    (model, vocabulary): (&HeldModel, &Rc<Vocabulary>),
    (prompt, options, drawing): (&[TokenId], WindowOptions, Drawing<&HeldSamplingTable>),
    request: &ShowRequest<'_>,
    policy: impl Policy,
    native: &[TokenId],
) -> Result<(), Failure> {
    if let Some(cycles) = request.cycles {
        let run = (prompt, options, drawing);
        return shown_interleaved(
            library,
            (model, vocabulary),
            run,
            (request, cycles),
            policy,
            native,
        );
    }
    let layout = printable_layout(request.cells).map_err(|error| error.to_string())?;
    let name = HeldName::new("vocabulary");
    let held_vocabulary = hold_vocabulary(library, name, Rc::clone(vocabulary), DEFAULT_NODE_LIMIT)
        .map_err(|error| error.to_string())?;
    let show = hold_page_show(library, held_vocabulary, &layout, DEFAULT_NODE_LIMIT)
        .map_err(|error| error.to_string())?;
    let empty = PageState::empty(&layout);
    let started = Instant::now();
    let tokens = PromptTokens::Spaced { begin: BEGINNING };
    let shown_prompt = ShownPrompt { bytes: request.prompt, tokens, empty: &empty };
    let run = window::shown::<LlamaGeneration, PageSink>(
        library,
        (model, &show),
        shown_prompt,
        options,
        drawing,
        policy,
        |_| (),
    )
    .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    if run.prompt != prompt {
        return Err(Failure::check(
            "the library's tokenizer encodes the prompt otherwise than llama2c",
        ));
    }
    let ShownRun { tokens, shown: page, journal, .. } = run;
    let previous = prompt.last().copied();
    let decoded = decode_all(vocabulary, previous, &tokens).map_err(|error| error.to_string())?;
    let text = [request.prompt, &decoded].concat();
    println!("{}\n", String::from_utf8_lossy(&text));
    if tokens != *native {
        return Err(Failure::check("the shown run's tokens are not the native pass's"));
    }
    let whole = PageState::empty(&layout).appended(&layout, &text);
    if page != whole.map_err(|error| error.to_string())? {
        return Err(Failure::check("the page the run shows is not the native page of its text"));
    }
    // The prompt's append, then every token's.
    let (table, total, greatest) =
        appends_table(&journal, vocabulary, (previous, &tokens), request)?;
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
    let directory = request.frames.map(Path::new);
    if let Some(directory) = directory {
        std::fs::create_dir_all(directory)
            .map_err(|error| file_failed!("{directory:?}: {error}"))?;
        write_file(&directory.join("appends.tsv"), table.as_bytes())?;
        let shown = Shown { show: &show, layout: &layout, page: &page };
        draw_frames(library, &journal, (model, drawing), &shown, directory)?;
    } else {
        print!("{table}");
    }
    let Some(path) = request.program else { return Ok(()) };
    let shown = Shown { show: &show, layout: &layout, page: &page };
    shown_program_run(library, model, &shown, (options, request.prompt), path, directory)
}

/// The most nodes an interleaved display's terminal takes: on a page of
/// the film's size, a million or two, most of them its rods.
const TERMINAL_LIMIT: NodeLimit = NodeLimit::nodes(50_000_000);

/// The shown run on an interleaved display of `cycles` a pixel, as
/// [`shown`] says; then, from the journal, the page after every append,
/// whose display must be the native display of the same text, the same
/// term, drawn in blocks of a pixel if the request asks; and then the
/// run's term at its end, beside the last display its diagram holds.
fn shown_interleaved(
    library: &mut Library,
    (model, vocabulary): (&HeldModel, &Rc<Vocabulary>),
    (prompt, options, drawing): (&[TokenId], WindowOptions, Drawing<&HeldSamplingTable>),
    (request, cycles): (&ShowRequest<'_>, Cycles),
    policy: impl Policy,
    native: &[TokenId],
) -> Result<(), Failure> {
    let text = printable_interleaved(request.cells, cycles).map_err(|error| error.to_string())?;
    let name = HeldName::new("vocabulary");
    let held_vocabulary = hold_vocabulary(library, name, Rc::clone(vocabulary), DEFAULT_NODE_LIMIT)
        .map_err(|error| error.to_string())?;
    let show = hold_interleaved_show(library, held_vocabulary, &text, TERMINAL_LIMIT)
        .map_err(|error| error.to_string())?;
    let empty = InterleavedPageState::empty(&text);
    let started = Instant::now();
    let tokens = PromptTokens::Spaced { begin: BEGINNING };
    let shown_prompt = ShownPrompt { bytes: request.prompt, tokens, empty: &empty };
    let run = window::shown::<LlamaGeneration, InterleavedSink>(
        library,
        (model, &show),
        shown_prompt,
        options,
        drawing,
        policy,
        |_| (),
    )
    .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    if run.prompt != prompt {
        return Err(Failure::check(
            "the library's tokenizer encodes the prompt otherwise than llama2c",
        ));
    }
    let ShownRun { tokens, shown: page, journal, .. } = run;
    let previous = prompt.last().copied();
    let mut pages = vec![empty.appended(&text, request.prompt).map_err(|error| error.to_string())?];
    for count in 1..=tokens.len() {
        let decoded = decode_all(vocabulary, previous, &tokens[..count])
            .map_err(|error| error.to_string())?;
        let shown = [request.prompt, &decoded].concat();
        pages.push(empty.appended(&text, &shown).map_err(|error| error.to_string())?);
    }
    let decoded = decode_all(vocabulary, previous, &tokens).map_err(|error| error.to_string())?;
    println!("{}\n", String::from_utf8_lossy(&[request.prompt, &decoded].concat()));
    if tokens != *native {
        return Err(Failure::check("the shown run's tokens are not the native pass's"));
    }
    if pages.last() != Some(&page) {
        return Err(Failure::check("the page the run shows is not the native page of its text"));
    }
    let (table, total, greatest) =
        appends_table(&journal, vocabulary, (previous, &tokens), request)?;
    let layout = text.layout();
    let dimensions = layout.dimensions();
    println!(
        "{} tokens shown on an interleaved display of {} × {} cells, {} pixels, {cycles}, in \
         {seconds:.1} s, the same tokens as the native pass and the native page of the same \
         text. The appends took {total} beta-steps as terms, {} a token on average and \
         {greatest} at most; the journal holds {} entries. The display's diagram is {} × {}.",
        tokens.len(),
        request.cells.columns,
        request.cells.rows,
        layout.shape(),
        total / tokens.len().max(1) as u64,
        journal.len(),
        dimensions.width.get(),
        dimensions.height.get(),
    );
    let directory = request.frames.map(Path::new);
    if let Some(directory) = directory {
        std::fs::create_dir_all(directory)
            .map_err(|error| file_failed!("{directory:?}: {error}"))?;
        write_file(&directory.join("appends.tsv"), table.as_bytes())?;
    } else {
        print!("{table}");
    }
    let from = (&journal, model, drawing);
    pages_from_journal(library, from, (&show, &text), (&pages, &page), (request.touched, directory))
}

/// From the journal, the page after every append, each of which must be
/// the native display of its text, the same term, drawn in blocks of a
/// pixel into `directory` if one is given, after saying what each
/// application touched if asked; then the run's term at its end, beside
/// the last display its diagram holds.
fn pages_from_journal(
    library: &Library,
    (journal, model, drawing): (&Journal, &HeldModel, Drawing<&HeldSamplingTable>),
    (show, text): (&HeldShow<InterleavedSink>, &Rc<InterleavedText>),
    (pages, page): (&[InterleavedPageState], &InterleavedPageState),
    (touched, directory): (bool, Option<&Path>),
) -> Result<(), Failure> {
    let mut held = window::held_table(model, drawing);
    let build = |text: &Rc<InterleavedText>, store: &mut TermStore| {
        text.term(store, TERMINAL_LIMIT).map(|terminal| terminal.term().term())
    };
    held.show(show, library, build, TERMINAL_LIMIT);
    let sources = Sources { journal, library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    if touched {
        super::touched::touched(&mut unpacker, sources)?;
    }
    let started = Instant::now();
    let side = text.layout().calibration_side();
    let output = directory.map(|directory| (directory, side));
    let written =
        write_interleaved_frames(&mut unpacker, sources, text, |index| pages[index].bits(), output)
            .map_err(|error| error.to_string())?;
    let InterleavedFrames { frames, last_digest, display_nodes } =
        written.ok_or("the run showed no page")?;
    let mut store = TermStore::new();
    let native_page = InterleavedPage::encode(page, &mut store).term();
    if term_digest(&store, native_page) != last_digest {
        return Err("the last page made from the journal is not the native one".into());
    }
    println!(
        "{frames} pages made from the journal in {:.1} s, the prompt's and every token's, each \
         showing the native display of its text, the same term; the last page is the native \
         page's term, its display {display_nodes} nodes{}.",
        started.elapsed().as_secs_f64(),
        directory.map_or_else(String::new, |directory| format!(
            ", drawn in blocks of {} pixels, a pixel each, to {}",
            side.get(),
            directory.display()
        )),
    );
    let Some(directory) = directory else { return Ok(()) };
    displays_in_run_term(&mut unpacker, sources, text, directory)
}

/// The run's term once each append is reduced, its display rendered: where
/// the display stands in it, and how large it is beside it, written to
/// `displays.tsv` in `directory`.
fn displays_in_run_term(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    text: &InterleavedText,
    directory: &Path,
) -> Result<(), Failure> {
    let dimensions = text.layout().dimensions();
    let journal = sources.journal;
    // The run's term once each append is reduced, its display rendered:
    // where the display stands in it, and how large it is beside it.
    let started = Instant::now();
    let mut store = TermStore::new();
    let rendered = rendered_displays(unpacker, sources, text, &mut store, RUN_TERM_LIMIT)
        .map_err(|error| error.to_string())?;
    let mut layouter = Layouter::new(Style::Standard);
    let mut table = String::from(
        "append\tentry\tstart\trendered\tcolumn\trow\trun width\trun height\tdisplay width\t\
         display height\n",
    );
    for (index, shown) in rendered.iter().enumerate() {
        let Some(place) = shown.place else {
            return Err(check_failed!(
                "the run's term at beta-step {} does not hold the display of entry {}",
                shown.interval.end,
                shown.interval.entry.index()
            ));
        };
        let whole = layouter.extent(&store, shown.run);
        table.push_str(&format!(
            "{index}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            shown.interval.entry.index(),
            shown.interval.start,
            shown.interval.end,
            place.column,
            place.row,
            whole.width,
            whole.height,
            dimensions.width.get(),
            dimensions.height.get(),
        ));
    }
    write_file(&directory.join("displays.tsv"), table.as_bytes())?;
    let last = rendered.last().ok_or("the run showed no page")?;
    let whole = layouter.extent(&store, last.run);
    let share = |part: u32, whole: u64| f64::from(part) / whole as f64;
    println!(
        "Once each of the {} appends is reduced, the run's term holds its display whole, in {:.1} \
         s; where it stands is in displays.tsv. After the last, at beta-step {} of {}, the run's \
         diagram is {} × {} and the display {:.2e} of its width and {:.3} of its height, its grid \
         at column {} and row {}.",
        rendered.len(),
        started.elapsed().as_secs_f64(),
        last.interval.end,
        run_beta_steps(journal),
        whole.width,
        whole.height,
        share(dimensions.width.get(), whole.width),
        share(dimensions.height.get(), whole.height),
        last.place.map_or(0, |place| place.column),
        last.place.map_or(0, |place| place.row),
    );
    Ok(())
}

/// The most nodes the run's term takes once an append is reduced.
const RUN_TERM_LIMIT: NodeLimit = NodeLimit::nodes(1 << 32);

/// The table of the appends of `journal`, the prompt's and every token's:
/// each one's token, text, entry, beta-steps and replays; and the
/// tokens' beta-steps in all and at most.
fn appends_table(
    journal: &Journal,
    vocabulary: &Vocabulary,
    (previous, tokens): (Option<TokenId>, &[TokenId]),
    request: &ShowRequest<'_>,
) -> Result<(String, u64, u64), Failure> {
    let appends = journal.shown().to_vec();
    if appends.len() != tokens.len() + 1 {
        return Err(check_failed!("{} tokens and {} appends", tokens.len(), appends.len()));
    }
    let mut table = String::from("token\tid\ttext\tentry\tbeta-steps\treplays\n");
    let (mut total, mut greatest) = (0, 0);
    let mut before = previous;
    for (index, &append) in appends.iter().enumerate() {
        let entry = journal.entry(append);
        let beta_steps = entry.cost_in_run.map_or(0, |cost| cost.beta_steps);
        let replays = entry.result.map_or(0, |value| journal.value(value).replays());
        let (id, piece) = match index.checked_sub(1).map(|token| tokens[token]) {
            None => ("prompt".to_owned(), request.prompt.to_vec()),
            Some(token) => {
                let piece = decode_all(vocabulary, before, &[token]);
                before = Some(token);
                (token.get().to_string(), piece.map_err(|error| error.to_string())?)
            }
        };
        let piece = String::from_utf8_lossy(&piece).escape_debug().to_string();
        let entry = append.index();
        table += &format!("{index}\t{id}\t{piece}\t{entry}\t{beta_steps}\t{replays}\n");
        if index > 0 {
            (total, greatest) = (total + beta_steps, greatest.max(beta_steps));
        }
    }
    Ok((table, total, greatest))
}

/// What a shown run showed: the show, the terminal's layout and the last
/// page.
struct Shown<'a> {
    show: &'a HeldShow<PageSink>,
    layout: &'a Rc<TextLayout>,
    page: &'a PageState,
}

/// Draws the prompt's page and the page after every token of `journal`,
/// each made from the journal, into a frame in `directory`, and the last
/// at full resolution, whole and its top left ninth; checks the last is
/// the native page's term.
fn draw_frames(
    library: &Library,
    journal: &Journal,
    (model, drawing): (&HeldModel, Drawing<&HeldSamplingTable>),
    shown: &Shown<'_>,
    directory: &Path,
) -> Result<(), Failure> {
    let Shown { show, layout, page } = *shown;
    let mut held = window::held_table(model, drawing);
    held.page(show, library, DEFAULT_NODE_LIMIT);
    let sources = Sources { journal, library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let started = Instant::now();
    let written = write_page_frames(&mut unpacker, sources, layout, directory)
        .map_err(|error| error.to_string())?;
    let PageFrames { frames, last, last_digest } = written.ok_or("the run showed no page")?;
    let mut store = TermStore::new();
    let native = <Page>::encode(page, &mut store).term();
    if term_digest(&store, native) != last_digest {
        return Err("the last page made from the journal is not the native one".into());
    }
    write_bitmap(&directory.join("last-crop.png"), &cropped(&last, 3)?)?;
    write_bitmap(&directory.join("last-full.png"), &last)?;
    println!(
        "{frames} frames, the prompt's page and the page after every token made from the \
         journal, drawn in boxes of {} pixels, an eighth of a cell, in {:.1} s; the last page is \
         the native page's term. Written to {}.",
        eighth_of_a_cell(layout),
        started.elapsed().as_secs_f64(),
        directory.display()
    );
    Ok(())
}

/// Writes the program that shows the text of `options` on the shown page
/// to `path`, in binary lambda calculus as text, reads it back, applies it
/// to the prompt and reduces it on the plain machine, and checks it reaches
/// the run's last page; draws that page into `directory`, if one is given.
fn shown_program_run(
    library: &mut Library,
    model: &HeldModel,
    shown: &Shown<'_>,
    (options, prompt): (WindowOptions, &[u8]),
    path: &str,
    directory: Option<&Path>,
) -> Result<(), Failure> {
    let WindowOptions { count, end, width, keep } = options;
    let options = ProgramOptions { count, end, width, keep, begin: BEGINNING };
    let (show, empty) = (shown.show, PageState::empty(shown.layout));
    let made =
        shown_program::<PageSink>(library, model, show.vocabulary(), show.held(), &empty, options)
            .map_err(|error| error.to_string())?;
    let linked = library.link(made.term());
    let bits = blc::encoded_length(library.store(), linked.term);
    let allowed = BitLimit::DEFAULT.get() << 4;
    let mut store = TermStore::new();
    let (store, program) = if bits <= allowed {
        let file = File::create(path).map_err(|error| file_failed!("{path}: {error}"))?;
        let mut writer = BufWriter::new(file);
        blc::write_text(library.store(), linked.term, &mut writer)
            .and_then(|()| writer.flush())
            .map_err(|error| format!("{path}: {error}"))?;
        println!(
            "The program showing its text on the page, {} definitions bound once each, takes \
             {bits} bits; written to {path} as {bits} characters and read back.",
            linked.bindings
        );
        let text =
            std::fs::read_to_string(path).map_err(|error| file_failed!("{path}: {error}"))?;
        let read = Bits::from_text(text.trim_end()).map_err(|error| refused!("{path}: {error}"))?;
        let program =
            blc::decode(&read, &mut store).map_err(|error| refused!("{path}: {error}"))?;
        (&mut store, program)
    } else {
        // The terminal's term shares its pixels, which binary lambda
        // calculus writes out once for every use.
        println!(
            "The program showing its text on the page, {} definitions bound once each, takes \
             {bits} bits written out, more than the {allowed} a file is given: it is not \
             written, and is reduced as it stands in the store, shared.",
            linked.bindings
        );
        (library.store_mut(), linked.term)
    };
    let input = BlcStream::encode(&prompt.to_vec(), store).term();
    let applied = store.app(program, input);
    let started = Instant::now();
    let mut normalizer = Normalizer::new(MachineOptions::DEFAULT);
    let reduction = normalizer
        .normalize(store, applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
        .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let normal = reduction.outcome.finished().ok_or("the program did not finish")?;
    let page = <Page>::decode(store, normal).map_err(|error| format!("{error:?}"))?;
    if page != *shown.page {
        return Err(Failure::check("the program's page is not the run's last page"));
    }
    println!(
        "Applied to the prompt, the program reduces on the plain machine in {} \
         beta-steps ({seconds:.1} s, at most {} heap objects) to the run's last page.",
        reduction.metrics.beta_steps, reduction.metrics.peak_heap_objects
    );
    if let Some(directory) = directory {
        let side = eighth_of_a_cell(shown.layout);
        let drawn = page_screen(store, normal, shown.layout).map_err(|error| error.to_string())?;
        let greys = box_average(&drawn, side, PixelLimit::UNLIMITED);
        write_greys(&directory.join("program-page.png"), &greys.map_err(|e| e.to_string())?)?;
    }
    Ok(())
}

/// The top left of `screen`, a `part`th of its width and of its height.
fn cropped(screen: &Bitmap, part: u32) -> Result<Bitmap, Failure> {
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

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    let mut file =
        File::create(path).map_err(|error| file_failed!("{}: {error}", path.display()))?;
    file.write_all(bytes).map_err(|error| file_failed!("{}: {error}", path.display()))
}

fn write_greys(path: &Path, greys: &Greymap) -> Result<(), Failure> {
    let file = File::create(path).map_err(|error| file_failed!("{}: {error}", path.display()))?;
    GreymapEncoding::of(PictureFormat::Png)
        .expect("a PNG holds greys")
        .write(greys, BufWriter::new(file))
        .map_err(|error| file_failed!("{}: {error}", path.display()))
}

fn write_bitmap(path: &Path, bitmap: &Bitmap) -> Result<(), Failure> {
    let file = File::create(path).map_err(|error| file_failed!("{}: {error}", path.display()))?;
    BitmapEncoding::of(PictureFormat::Png)
        .expect("a PNG holds a bitmap")
        .write(bitmap, BufWriter::new(file))
        .map_err(|error| file_failed!("{}: {error}", path.display()))
}
