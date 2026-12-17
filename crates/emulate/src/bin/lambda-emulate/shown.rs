//! A run in a rolling window that shows its text on a page of a display,
//! the prompt found by the model's whole tokenizer natively, and the page
//! after every token drawn from the run's journal: of any model whose
//! loop shows, shared by the `llama` and `bitnet` examples.

use std::rc::Rc;
use std::time::Instant;

use crate::failure::Failure;
use lambda_emulate::TokenId;
use lambda_emulate::run::journal::{HeldTable, Sources, Unpacker};
use lambda_emulate::run::pages::{
    InterleavedFrames, PageFrames, eighth_of_a_cell, hold_interleaved_show, hold_page_show,
    printable_interleaved, printable_layout, write_interleaved_frames, write_page_frames,
};
use lambda_emulate::run::window::{
    self, Drawing, PassedConstants, PassedTable, Progress, PromptTokens, ShownPrompt, ShownRun,
    WindowOptions,
};
use lambda_library::components::control::generate::PageSink;
use lambda_library::components::control::generate::ShownSampledGeneration;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::{
    Cycles, InterleavedPage, InterleavedPageState, InterleavedSink, InterleavedText,
};
use lambda_library::components::display::text::{Page, PageState};
use lambda_library::components::text::pipeline::Pipeline;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{HeldName, Policy};
use lambda_library::{Encoding, Library};
use lambda_reduce::MachineOptions;
use lambda_term::{NodeLimit, TermStore, term_digest};

/// The most nodes the vocabulary's term takes: a whole tokenizer's
/// vocabulary of fifty thousand tokens takes a few million.
const VOCABULARY_LIMIT: NodeLimit = NodeLimit::nodes(50_000_000);

/// What a shown run is asked for besides the model and its loop.
pub struct ShowRequest<'a> {
    /// The page's cells.
    pub cells: Shape,
    /// The cycles of an interleaved display, if the page is one.
    pub cycles: Option<Cycles>,
    /// The directory of the frames, if any.
    pub frames: Option<&'a str>,
    /// The prompt's text and its tokens.
    pub prompt: (&'a [u8], &'a [TokenId]),
    /// The tokens the native pass put out.
    pub native: &'a [TokenId],
}

/// Runs the model's loop that shows its text on a page of `request.cells`
/// in unscii-8's printable characters, from the page that shows the
/// prompt, every token decoded by the tokenizer's vocabulary and appended,
/// telling `progress` of every step and token; checks the tokens are the
/// native pass's and the last page the native page of the same text; says
/// what the appends took; and draws the page after every append from the
/// journal, its constants held by `held`, if the request asks.
pub fn shown<'a, G: ShownSampledGeneration>(
    library: &mut Library,
    (model, pipeline): (PassedConstants<'a, G>, &Pipeline),
    (options, drawing): (WindowOptions, Drawing<PassedTable<'a, G>>),
    request: &ShowRequest<'_>,
    (policy, progress): (impl Policy, impl FnMut(Progress)),
    held: impl FnOnce() -> HeldTable<'a>,
) -> Result<(), Failure> {
    if let Some(cycles) = request.cycles {
        return shown_interleaved::<G>(
            library,
            (model, pipeline),
            (options, drawing),
            (request, cycles),
            (policy, progress),
            held,
        );
    }
    let layout = printable_layout(request.cells).map_err(|error| error.to_string())?;
    let name = HeldName::new("vocabulary");
    let vocabulary = pipeline
        .hold_vocabulary(name, library.store_mut(), VOCABULARY_LIMIT)
        .map_err(|error| error.to_string())?;
    let show = hold_page_show(library, vocabulary, &layout, DEFAULT_NODE_LIMIT)
        .map_err(|error| error.to_string())?;
    let empty = PageState::empty(&layout);
    let (bytes, tokens) = request.prompt;
    let prompt = ShownPrompt { bytes, tokens: PromptTokens::Given(tokens), empty: &empty };
    let started = Instant::now();
    let run = window::shown::<G, PageSink>(
        library,
        (model, &show),
        prompt,
        options,
        drawing,
        policy,
        progress,
    )
    .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let ShownRun { tokens, shown: page, journal, .. } = run;
    let decoded = pipeline.decode(&tokens).map_err(|error| format!("{error:?}"))?;
    let text = [bytes, &decoded].concat();
    println!("the text: {:?}", String::from_utf8_lossy(&text));
    if tokens != request.native {
        return Err(Failure::check("the shown run's tokens are not the native pass's"));
    }
    let whole = empty.appended(&layout, &text).map_err(|error| error.to_string())?;
    if page != whole {
        return Err(Failure::check("the page the run shows is not the native page of its text"));
    }
    let appends: Vec<u64> = journal
        .shown()
        .iter()
        .map(|&append| journal.entry(append).cost_in_run.map_or(0, |cost| cost.beta_steps))
        .collect();
    let (total, greatest) = appends
        .iter()
        .skip(1)
        .fold((0_u64, 0_u64), |(total, greatest), &steps| (total + steps, greatest.max(steps)));
    println!(
        "{} tokens shown on a page of {} × {} cells in {seconds:.1} s, the native pass's tokens \
         and the native page of the same text; the prompt's append took {} beta-steps, the \
         tokens' {total}, {} a token on average and {greatest} at most",
        tokens.len(),
        request.cells.columns,
        request.cells.rows,
        appends.first().copied().unwrap_or(0),
        total / tokens.len().max(1) as u64,
    );
    let Some(directory) = request.frames else { return Ok(()) };
    let directory = std::path::Path::new(directory);
    let mut held = held();
    held.page(&show, library, VOCABULARY_LIMIT);
    let sources = Sources { journal: &journal, library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let started = Instant::now();
    let written = write_page_frames(&mut unpacker, sources, &layout, directory)
        .map_err(|error| error.to_string())?;
    let PageFrames { frames, last_digest, .. } = written.ok_or("the run showed no page")?;
    let mut store = TermStore::new();
    let native = <Page>::encode(&page, &mut store).term();
    if term_digest(&store, native) != last_digest {
        return Err(Failure::check("the last page made from the journal is not the native one"));
    }
    println!(
        "{frames} frames, the prompt's page and the page after every token made from the \
         journal, drawn in boxes of {} pixels, an eighth of a cell, in {:.1} s; the last page is \
         the native page's term; written to {}",
        eighth_of_a_cell(&layout),
        started.elapsed().as_secs_f64(),
        directory.display()
    );
    Ok(())
}

/// The shown run on an interleaved display of `cycles` a pixel, as
/// [`shown`] says, and then, from the journal, the page after every
/// append: its display must be the native display of the same text, the
/// same term, and is drawn in blocks of a pixel if the request asks.
fn shown_interleaved<'a, G: ShownSampledGeneration>(
    library: &mut Library,
    (model, pipeline): (PassedConstants<'a, G>, &Pipeline),
    (options, drawing): (WindowOptions, Drawing<PassedTable<'a, G>>),
    (request, cycles): (&ShowRequest<'_>, Cycles),
    (policy, progress): (impl Policy, impl FnMut(Progress)),
    held: impl FnOnce() -> HeldTable<'a>,
) -> Result<(), Failure> {
    let text = printable_interleaved(request.cells, cycles).map_err(|error| error.to_string())?;
    let name = HeldName::new("vocabulary");
    let vocabulary = pipeline
        .hold_vocabulary(name, library.store_mut(), VOCABULARY_LIMIT)
        .map_err(|error| error.to_string())?;
    let show = hold_interleaved_show(library, vocabulary, &text, VOCABULARY_LIMIT)
        .map_err(|error| error.to_string())?;
    let empty = InterleavedPageState::empty(&text);
    let (bytes, tokens) = request.prompt;
    let prompt = ShownPrompt { bytes, tokens: PromptTokens::Given(tokens), empty: &empty };
    let started = Instant::now();
    let run = window::shown::<G, InterleavedSink>(
        library,
        (model, &show),
        prompt,
        options,
        drawing,
        policy,
        progress,
    )
    .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let ShownRun { tokens, shown: page, journal, .. } = run;
    let decoded = pipeline.decode(&tokens).map_err(|error| format!("{error:?}"))?;
    let whole = [bytes, &decoded].concat();
    println!("the text: {:?}", String::from_utf8_lossy(&whole));
    if tokens != request.native {
        return Err(Failure::check("the shown run's tokens are not the native pass's"));
    }
    // The native page after the prompt and after every token.
    let mut pages = vec![empty.appended(&text, bytes).map_err(|error| error.to_string())?];
    for count in 1..=tokens.len() {
        let decoded = pipeline.decode(&tokens[..count]).map_err(|error| format!("{error:?}"))?;
        let page = empty
            .appended(&text, &[bytes, &decoded].concat())
            .map_err(|error| error.to_string())?;
        pages.push(page);
    }
    if pages.last() != Some(&page) {
        return Err(Failure::check("the page the run shows is not the native page of its text"));
    }
    let appends: Vec<u64> = journal
        .shown()
        .iter()
        .map(|&append| journal.entry(append).cost_in_run.map_or(0, |cost| cost.beta_steps))
        .collect();
    let (total, greatest) = appends
        .iter()
        .skip(1)
        .fold((0_u64, 0_u64), |(total, greatest), &steps| (total + steps, greatest.max(steps)));
    let layout = text.layout();
    let dimensions = layout.dimensions();
    println!(
        "{} tokens shown on an interleaved display of {} × {} cells, {} pixels, {cycles}, in \
         {seconds:.1} s, the native pass's tokens and the native page of the same text; the \
         prompt's append took {} beta-steps, the tokens' {total}, {} a token on average and \
         {greatest} at most; the display's diagram is {} × {}",
        tokens.len(),
        request.cells.columns,
        request.cells.rows,
        layout.shape(),
        appends.first().copied().unwrap_or(0),
        total / tokens.len().max(1) as u64,
        dimensions.width.get(),
        dimensions.height.get(),
    );
    let mut held = held();
    let build = |text: &Rc<InterleavedText>, store: &mut TermStore| {
        text.term(store, VOCABULARY_LIMIT).map(|terminal| terminal.term().term())
    };
    held.show(&show, library, build, VOCABULARY_LIMIT);
    let sources = Sources { journal: &journal, library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let started = Instant::now();
    let side = layout.calibration_side();
    let output = request.frames.map(|directory| (std::path::Path::new(directory), side));
    let written = write_interleaved_frames(
        &mut unpacker,
        sources,
        &text,
        |index| pages[index].bits(),
        output,
    )
    .map_err(|error| error.to_string())?;
    let InterleavedFrames { frames, last_digest, display_nodes } =
        written.ok_or("the run showed no page")?;
    let mut store = TermStore::new();
    let native = InterleavedPage::encode(&page, &mut store).term();
    if term_digest(&store, native) != last_digest {
        return Err(Failure::check("the last page made from the journal is not the native one"));
    }
    println!(
        "{frames} pages made from the journal in {:.1} s, the prompt's and every token's, each \
         showing the native display of its text, the same term; the last page is the native \
         page's term, its display {display_nodes} nodes{}",
        started.elapsed().as_secs_f64(),
        request.frames.map_or_else(String::new, |directory| format!(
            "; drawn in blocks of {} pixels, a pixel each, to {directory}",
            side.get()
        )),
    );
    Ok(())
}
