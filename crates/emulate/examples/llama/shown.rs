//! A run in a rolling window that shows its text on a page of a display,
//! the prompt found by the model's whole tokenizer natively, and the page
//! after every token drawn from the run's journal.

use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::run::journal::{Sources, Unpacker};
use lambda_emulate::run::pages::{
    PageFrames, eighth_of_a_cell, hold_page_show, printable_layout, write_page_frames,
};
use lambda_emulate::run::window::{
    self, Drawing, Progress, PromptTokens, ShownPrompt, ShownRun, WindowOptions,
};
use lambda_library::components::control::generate::PageSink;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::text::{Page, PageState};
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{HeldModel, LlamaGeneration};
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
    /// The directory of the frames, if any.
    pub frames: Option<&'a str>,
    /// The prompt's text and its tokens.
    pub prompt: (&'a [u8], &'a [TokenId]),
    /// The tokens the native pass put out.
    pub native: &'a [TokenId],
}

/// Runs the model's loop that shows its text on a page of `request.cells`
/// in unscii-8's printable characters, from the page that shows the
/// prompt, every token decoded by the tokenizer's vocabulary and appended;
/// checks the tokens are the native pass's and the last page the native
/// page of the same text; says what the appends took; and draws the page
/// after every append from the journal if the request asks.
pub fn shown(
    library: &mut Library,
    (model, pipeline): (&HeldModel, &Pipeline),
    (options, drawing): (WindowOptions, Drawing<&HeldSamplingTable>),
    request: &ShowRequest<'_>,
    policy: impl Policy,
) -> Result<(), String> {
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
    let progress = |progress| {
        if let Progress::Picked(token) = progress {
            let text = pipeline.decode(&[token]).unwrap_or_default();
            println!("token {}: {:?}", token.get(), String::from_utf8_lossy(&text));
        }
    };
    let run = window::shown::<LlamaGeneration, PageSink>(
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
        return Err("the shown run's tokens are not the native pass's".to_owned());
    }
    let whole = empty.appended(&layout, &text).map_err(|error| error.to_string())?;
    if page != whole {
        return Err("the page the run shows is not the native page of its text".to_owned());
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
    let mut held = window::held_table(model, drawing);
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
        return Err("the last page made from the journal is not the native one".to_owned());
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
