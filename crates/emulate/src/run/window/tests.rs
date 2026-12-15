use std::rc::Rc;

use lambda_diagram::{Layouter, Style};
use lambda_library::components::control::generate::{HeldShow, PageSink};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::Shape as Cells;
use lambda_library::components::display::pixel::{self, PixelSize};
use lambda_library::components::display::text::{GlyphSet, Leading, PageState, TextLayout};
use lambda_library::components::model::llama::LlamaGeneration;
use lambda_library::components::model::llama::components::Sample;
use lambda_library::components::text::token::{self, Entry, Rank, Shortcut, Start, Vocabulary};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{ComponentIdentity, Held, HeldName, Stage};
use lambda_library::{HeldTerm, StandardLibrary};
use lambda_reduce::{Fuel, MachineOptions};
use lambda_term::{NodeLimit, TermStore};

use lambda_library::components::model::bitnet::BitNetGeneration;
use lambda_library::components::model::bitnet::classifier::{ClassifyOptions, Reach};
use lambda_library::components::model::bitnet::components::DrawError;

use super::*;
use crate::bitnet::library::{HoldOptions, model_weights};
use crate::bitnet::tests::{small_model_file, with_model};
use crate::evidence::{EvidencePolicy, Ledger, Requirement};
use crate::integer::{IntegerModel, QuantiseOptions};
use crate::model::TokenId;
use crate::run::journal::{Sources, Unpacker};
use crate::run::timelapse::run_beta_steps;
use crate::testing::random_model;

/// The loop's bookkeeping, the choice and the draw reduced as terms, the
/// model's step native.
fn loop_reduced(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_llama_window" | "model_llama_drawn" => Stage::Descend,
        "generate_window_place"
        | "generate_window_next"
        | "model_llama_choose"
        | "sample_logits" => Stage::Reduce,
        _ => Stage::Native,
    }
}

fn tokens(ids: &[u32]) -> Vec<TokenId> {
    ids.iter().map(|&id| TokenId::new(id)).collect()
}

/// A window of four positions that keeps two, so that eight tokens after
/// a prompt of two roll it three times.
const OPTIONS: WindowOptions = WindowOptions { count: 8, end: None, width: 4, keep: 2 };

#[test]
fn a_window_run_with_its_loop_reduced_generates_as_the_native_pass_rolled_the_same_way() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let prompt = tokens(&[1, 5]);
    let native =
        natively(IntegerPass::new(&integer), &prompt, OPTIONS, Drawing::Greatest).expect("runs");
    assert_eq!(native.tokens.len(), 8);
    assert_eq!(native.rolls, 3, "{native:?}");
    let mut run = staged::<LlamaGeneration>(
        &mut library,
        &model,
        &prompt,
        OPTIONS,
        Drawing::Greatest,
        loop_reduced,
        |_| (),
    )
    .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(run.steps, native.steps);
    let held = held_table(&model, Drawing::Greatest);
    let (entry, cost) =
        check_last_step::<LlamaGeneration>(&mut run.journal, &library, &held, Fuel::UNLIMITED)
            .expect("checks");
    assert!(cost.beta_steps > 0, "entry {entry:?}");
    let (reduced, _) =
        check_reduced(&mut run.journal, &library, &held, Fuel::UNLIMITED).expect("checks");
    assert!(reduced > 0);
}

#[test]
fn a_window_run_that_draws_carries_its_generator_across_the_rolls_as_the_native_pass_does() {
    let integer = IntegerModel::quantise(&random_model(3), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let table =
        SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).expect("a table");
    let table =
        Sample::hold(HeldName::new("sampling"), table, library.store_mut(), NodeLimit::UNLIMITED)
            .expect("held");
    let drawing = Drawing::Drawn { table: &table, seed: 42 };
    let prompt = tokens(&[2]);
    let native =
        natively(IntegerPass::new(&integer), &prompt, OPTIONS, drawing.map(HeldTerm::value))
            .expect("runs");
    assert_eq!(native.rolls, 2, "{native:?}");
    let mut run = staged::<LlamaGeneration>(
        &mut library,
        &model,
        &prompt,
        OPTIONS,
        drawing,
        loop_reduced,
        |_| (),
    )
    .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(run.steps, native.steps);
    let held = held_table(&model, drawing);
    check_last_step::<LlamaGeneration>(&mut run.journal, &library, &held, Fuel::UNLIMITED)
        .expect("checks");
}

#[test]
fn a_window_stops_before_its_end_token() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let prompt = tokens(&[1, 5]);
    let all =
        natively(IntegerPass::new(&integer), &prompt, OPTIONS, Drawing::Greatest).expect("runs");
    let end = all.tokens[3];
    let first = all.tokens.iter().position(|&token| token == end).expect("there");
    let options = WindowOptions { end: Some(end), ..OPTIONS };
    let stopped =
        natively(IntegerPass::new(&integer), &prompt, options, Drawing::Greatest).expect("runs");
    assert_eq!(stopped.tokens, all.tokens[..first]);
}

#[test]
#[should_panic(expected = "fewer tokens than it has positions")]
fn a_window_that_keeps_all_its_positions_is_a_broken_contract() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let options = WindowOptions { keep: 4, ..OPTIONS };
    let _ = natively(IntegerPass::new(&integer), &tokens(&[1]), options, Drawing::Greatest);
}

/// A space and the letters from `a`, one token each, as many as the
/// random model's vocabulary.
fn spaced_letters() -> Vocabulary {
    let entries = std::iter::once(b' ')
        .chain(b'a'..b'a' + 19)
        .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
        .collect();
    Vocabulary::new(entries, Start::KnownBytes, Shortcut::Never).expect("a vocabulary")
}

#[test]
fn a_ledger_a_window_run_writes_makes_what_it_compared_native_in_the_same_run_again() {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let prompt = tokens(&[1, 5]);
    let compared = |component: &ComponentIdentity| match component.name {
        "model_llama_choose" => Stage::Compare,
        _ => loop_reduced(component),
    };
    let mut ledger = Ledger::new();
    let first = staged_into_ledger::<LlamaGeneration>(
        &mut library,
        &model,
        &prompt,
        (OPTIONS, Drawing::Greatest),
        (compared, |_| ()),
        &mut ledger,
    )
    .expect("runs");
    let mut text = Vec::new();
    ledger.write(&mut text).expect("written");
    let read = Ledger::read(std::str::from_utf8(&text).expect("text")).expect("read");
    // The choice, compared at every token, after the first step at a
    // later position, has the evidence to be native.
    let stages = std::cell::RefCell::new(Vec::new());
    let mut evidence = EvidencePolicy::new(&read, Requirement::DEFAULT, compared);
    let policy = |component: &ComponentIdentity| {
        let stage = evidence.stage(component);
        if component.name == "model_llama_choose" {
            stages.borrow_mut().push(stage);
        }
        stage
    };
    let second = staged::<LlamaGeneration>(
        &mut library,
        &model,
        &prompt,
        OPTIONS,
        Drawing::Greatest,
        policy,
        |_| (),
    )
    .expect("runs");
    assert_eq!(second.tokens, first.tokens);
    let stages = stages.into_inner();
    assert_eq!(stages.len(), first.tokens.len());
    assert!(stages.iter().all(|&stage| stage == Stage::Native), "{stages:?}");
}

/// A run that shows the prompt `ab` on a page of 4 × 2 cells and encodes
/// it after a space, then eight tokens in a window of four, each shown:
/// every append, the encoding and the window's bookkeeping reduced as
/// terms; the tokens chosen, or drawn from a seed by the table it holds.
struct ShownLetters {
    integer: IntegerModel,
    library: Library,
    model: HeldModel,
    show: HeldShow<PageSink>,
    layout: Rc<TextLayout>,
    empty: PageState,
    picked: Vec<TokenId>,
    table: Option<HeldSamplingTable>,
    run: ShownRun<PageState>,
}

fn shown_letters() -> ShownLetters {
    shown_letters_drawn(None)
}

/// The letter of a token of [`spaced_letters`].
fn letter(token: TokenId) -> u8 {
    match token.get() {
        0 => b' ',
        letter => b'a' + letter as u8 - 1,
    }
}

fn shown_letters_drawn(seed: Option<u64>) -> ShownLetters {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let vocabulary = Rc::new(spaced_letters());
    let store = library.store_mut();
    let held_vocabulary =
        token::hold(HeldName::new("letters"), Rc::clone(&vocabulary), store, DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range(' '..='z'));
    let binary = pixel::Binary::new(PixelSize::new(2).expect("a size"));
    let cells = Cells { columns: 4, rows: 2 };
    let layout = Rc::new(TextLayout::new(glyphs, cells, Leading(1), binary).expect("cells"));
    let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font").term();
    let terminal =
        HeldTerm::new(Held::new(HeldName::new("terminal"), Rc::clone(&layout)), terminal, store);
    let show =
        HeldShow::<PageSink>::new(HeldName::new("page"), held_vocabulary, terminal, &mut library);
    let policy = |component: &ComponentIdentity| match component.name {
        "model_llama_shown" | "model_llama_drawn_shown" => Stage::Descend,
        "generate_window_place"
        | "generate_window_next"
        | "display_text_append"
        | "sample_logits"
        | "token_encode" => Stage::Reduce,
        _ => Stage::Native,
    };
    let table = seed.map(|_| {
        let table = SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT)
            .expect("a table");
        Sample::hold(HeldName::new("sampling"), table, library.store_mut(), NodeLimit::UNLIMITED)
            .expect("held")
    });
    let drawing = match (&table, seed) {
        (Some(table), Some(seed)) => Drawing::Drawn { table, seed },
        _ => Drawing::Greatest,
    };
    let empty = PageState::empty(&layout);
    let spaced = PromptTokens::Spaced { begin: TokenId::new(1) };
    let prompt = ShownPrompt { bytes: b"ab", tokens: spaced, empty: &empty };
    let picked = std::cell::RefCell::new(Vec::new());
    let progress = |progress| {
        if let Progress::Picked(token) = progress {
            picked.borrow_mut().push(token);
        }
    };
    let run = shown::<LlamaGeneration, PageSink>(
        &mut library,
        (&model, &show),
        prompt,
        OPTIONS,
        drawing,
        policy,
        progress,
    )
    .expect("runs");
    let picked = picked.into_inner();
    ShownLetters { integer, library, model, show, layout, empty, picked, table, run }
}

#[test]
fn a_shown_run_shows_and_encodes_its_prompt_and_shows_every_token_as_applications() {
    let ShownLetters { integer, library, model, show, layout, empty, picked, mut run, .. } =
        shown_letters();
    // The beginning, then the space and the letters.
    assert_eq!(run.prompt, tokens(&[1, 0, 1, 2]));
    let native = natively(IntegerPass::new(&integer), &run.prompt, OPTIONS, Drawing::Greatest)
        .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    assert_eq!(picked, native.tokens);
    assert_eq!(run.steps, native.steps);
    let text: Vec<u8> =
        b"ab".iter().copied().chain(run.tokens.iter().map(|&token| letter(token))).collect();
    assert!(run.shown == empty.appended(&layout, &text).expect("its terminal"));
    // The prompt's append and its encoding come first, then an append a
    // token; every application the run reduced reduces alone to its
    // recorded result.
    let names: Vec<&str> = (0..2)
        .map(|index| {
            let entry = run.journal.entry(EntryIndex::new(index));
            run.journal.component(entry.component).name
        })
        .collect();
    assert_eq!(names, ["display_text_append", "token_encode"]);
    assert_eq!(run.journal.shown().len(), run.tokens.len() + 1);
    let mut held = held_table(&model, Drawing::Greatest);
    held.page(&show, &library, DEFAULT_NODE_LIMIT);
    let (reduced, _) =
        check_reduced(&mut run.journal, &library, &held, Fuel::UNLIMITED).expect("checks");
    assert!(reduced > 2 * run.tokens.len() as u64);
}

#[test]
fn a_continuation_writes_what_a_shown_run_writes_after_its_prompt_chosen_or_drawn() {
    for seed in [None, Some(7)] {
        let ShownLetters { integer, layout, empty, table, run, .. } = shown_letters_drawn(seed);
        let drawing = match (&table, seed) {
            (Some(table), Some(seed)) => Drawing::Drawn { table: table.value(), seed },
            _ => Drawing::Greatest,
        };
        let decode = |tokens: &[TokenId]| {
            Ok::<_, std::convert::Infallible>(tokens.iter().map(|&token| letter(token)).collect())
        };
        let written =
            continuation(IntegerPass::new(&integer), &run.prompt, OPTIONS, drawing, decode)
                .expect("writes");
        assert_eq!(written.tokens, run.tokens, "seed {seed:?}");
        let text = [&b"ab"[..], &written.text].concat();
        assert!(
            run.shown == empty.appended(&layout, &text).expect("its terminal"),
            "seed {seed:?}"
        );
    }
}

#[test]
fn prompts_are_the_parts_between_lines_of_three_dashes() {
    let text = "Once upon a time,\n---\nTwo lines\nof a prompt\r\n---\n-- not a line of three\n";
    assert_eq!(
        read_prompts(text),
        ["Once upon a time,", "Two lines\nof a prompt", "-- not a line of three"]
    );
    // An empty file, and a separator at either end, leave empty parts.
    assert_eq!(read_prompts(""), [""]);
    assert_eq!(read_prompts("---\nA\n---\n"), ["", "A", ""]);
    // A line with more than the dashes is part of a prompt.
    assert_eq!(read_prompts("A\n--- \nB"), ["A\n--- \nB"]);
}

#[test]
fn a_shown_run_is_tracked_by_the_application_it_reduces_and_the_page_it_shows() {
    let ShownLetters { library, model, show, run, .. } = shown_letters();
    let mut held = held_table(&model, Drawing::Greatest);
    held.page(&show, &library, DEFAULT_NODE_LIMIT);
    let journal = &run.journal;
    // The applications the run reduced, one after another, from none of
    // its beta-steps to all of them.
    let intervals = journal.intervals();
    assert_eq!(intervals[0].start, 0);
    assert_eq!(intervals[0].component, "display_text_append");
    assert!(intervals.windows(2).all(|pair| pair[0].end == pair[1].start));
    let all = run_beta_steps(journal);
    assert_eq!(intervals.last().map(|last| last.end), Some(all));
    assert_eq!(journal.interval_at(all), None);
    let sources = Sources { journal, library: &library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let mut store = TermStore::new();
    let mut layouter = Layouter::new(Style::Standard);
    // Nothing is shown while the prompt's append is reduced; after each
    // append its page, in the term of the run, until the next.
    let tracked = unpacker.tracked_at(sources, 0, &mut store).expect("tracks");
    assert_eq!((tracked.interval, tracked.page), (Some(intervals[0]), None));
    let shown = journal.shown();
    for &append in shown {
        let after = intervals.iter().find(|interval| interval.entry > append).copied();
        let beta_steps = after.map_or(all, |after| after.start);
        let tracked = unpacker.tracked_at(sources, beta_steps, &mut store).expect("tracks");
        assert_eq!(tracked.interval, after);
        let (entry, page) = tracked.page.expect("a page");
        assert_eq!(entry, append);
        let result = journal.entry(append).result.expect("finished");
        assert_eq!(page, unpacker.value_term(sources, result, &mut store).expect("made"));
        let frame = unpacker
            .run_term_at(sources, beta_steps, &mut store, NodeLimit::UNLIMITED)
            .expect("reaches");
        // The page is one subterm of the frame, where a diagram of it can
        // mark it.
        assert!(layouter.locate(&store, frame.term, &[page])[0].is_some());
    }
}

/// The run of [`shown_letters`] on an interleaved display of 4 × 2 cells
/// of the letters, one cycle a pixel: every append reduced as its term,
/// and every page made from the journal shows the native display of its
/// text, the same term.
#[test]
fn a_run_shown_on_an_interleaved_display_shows_the_native_display_after_every_token() {
    shown_on_an_interleaved_display(Cells { columns: 4, rows: 2 });
}

/// The same on 41 × 7 cells, the page of a film of `SmolLM2`: its empty
/// page is thirteen thousand nodes in a store and nearly seven hundred
/// million bits of binary lambda calculus, as the rods of its pixels are
/// written out once for every pixel, past what a journal could keep of a
/// tree; the journal keeps the graph.
#[test]
fn a_run_shown_on_a_page_too_long_to_keep_as_a_tree_shows_its_display() {
    shown_on_an_interleaved_display(Cells { columns: 41, rows: 7 });
}

/// The run of [`shown_letters`] on an interleaved display of `cells` of
/// the letters, one cycle a pixel, checked as the test on 4 × 2 cells
/// says, after its journal is checked to hold the run whole.
fn shown_on_an_interleaved_display(cells: Cells) {
    use lambda_library::components::control::generate::HeldShow;
    use lambda_library::components::display::interleaved::{
        Cycles, InterleavedPageState, InterleavedSink, InterleavedText,
    };

    use crate::run::pages::{rendered_displays, write_interleaved_frames};

    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    let weights = Rc::new(integer.model_weights().expect("the library takes the model"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = hold_model(&mut library, Rc::clone(&weights));
    let vocabulary = Rc::new(spaced_letters());
    let store = library.store_mut();
    let held_vocabulary =
        token::hold(HeldName::new("letters"), Rc::clone(&vocabulary), store, DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range(' '..='z'));
    let text =
        Rc::new(InterleavedText::new(glyphs, cells, Leading(1), Cycles::ONE).expect("cells"));
    let terminal = text.term(store, NodeLimit::UNLIMITED).expect("no limit").term();
    let terminal =
        HeldTerm::new(Held::new(HeldName::new("terminal"), Rc::clone(&text)), terminal, store);
    let show = HeldShow::<InterleavedSink>::new(
        HeldName::new("page"),
        held_vocabulary,
        terminal,
        &mut library,
    );
    let policy = |component: &ComponentIdentity| match component.name {
        "model_llama_shown" => Stage::Descend,
        "generate_window_place"
        | "generate_window_next"
        | "display_interleaved_append"
        | "token_encode" => Stage::Reduce,
        _ => Stage::Native,
    };
    let empty = InterleavedPageState::empty(&text);
    let spaced = PromptTokens::Spaced { begin: TokenId::new(1) };
    let prompt = ShownPrompt { bytes: b"ab", tokens: spaced, empty: &empty };
    let mut run = shown::<LlamaGeneration, InterleavedSink>(
        &mut library,
        (&model, &show),
        prompt,
        OPTIONS,
        Drawing::Greatest,
        policy,
        |_| (),
    )
    .expect("runs");
    // Every argument is in the journal: the empty page too.
    assert_eq!(run.journal.failure(), None);
    let native = natively(IntegerPass::new(&integer), &run.prompt, OPTIONS, Drawing::Greatest)
        .expect("runs");
    assert_eq!(run.tokens, native.tokens);
    let letter = |token: &TokenId| match token.get() {
        0 => b' ',
        letter => b'a' + letter as u8 - 1,
    };
    let pages: Vec<InterleavedPageState> = (0..=run.tokens.len())
        .map(|count| {
            let shown: Vec<u8> =
                b"ab".iter().copied().chain(run.tokens[..count].iter().map(letter)).collect();
            empty.appended(&text, &shown).expect("its terminal")
        })
        .collect();
    assert!(pages.last() == Some(&run.shown));
    assert_eq!(run.journal.shown().len(), pages.len());
    let mut held = held_table(&model, Drawing::Greatest);
    let build = |text: &Rc<InterleavedText>, store: &mut TermStore| {
        text.term(store, NodeLimit::UNLIMITED).map(|terminal| terminal.term().term())
    };
    held.show(&show, &library, build, DEFAULT_NODE_LIMIT);
    let sources = Sources { journal: &run.journal, library: &library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let written =
        write_interleaved_frames(&mut unpacker, sources, &text, |index| pages[index].bits(), None)
            .expect("every page shows its text's display")
            .expect("pages");
    assert_eq!(written.frames, pages.len());
    // A page whose display is another text's is caught.
    let sources = Sources { journal: &run.journal, library: &library, held: &held };
    let shifted = write_interleaved_frames(
        &mut unpacker,
        sources,
        &text,
        |index| pages[(index + 1) % pages.len()].bits(),
        None,
    );
    assert!(matches!(shifted, Err(crate::run::pages::PageError::OtherDisplay { .. })));
    // Once each append is reduced, the run's term holds its display whole,
    // the native display of the text so far.
    let sources = Sources { journal: &run.journal, library: &library, held: &held };
    let mut store = TermStore::new();
    let rendered =
        rendered_displays(&mut unpacker, sources, &text, &mut store, NodeLimit::UNLIMITED)
            .expect("every page is made");
    assert_eq!(rendered.len(), pages.len());
    for (shown, page) in rendered.iter().zip(&pages) {
        let native = page.bits().term(&mut store, NodeLimit::UNLIMITED).expect("no limit").term();
        assert_eq!(shown.display, native);
        assert!(shown.place.is_some(), "the run's term holds the display of {:?}", shown.interval);
        assert_eq!(shown.interval.component, "display_interleaved_append");
    }
    assert!(rendered.windows(2).all(|pair| pair[0].interval.end <= pair[1].interval.start));
    let (reduced, _) =
        check_reduced(&mut run.journal, &library, &held, Fuel::UNLIMITED).expect("checks");
    assert!(reduced > run.tokens.len() as u64);
}

/// The loop of `BitNet` in binary32, its bookkeeping, the choice and the
/// draw reduced as terms, the model's step native.
fn bitnet_loop_reduced(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_bitnet_float32_window" | "model_bitnet_float32_drawn" => Stage::Descend,
        "generate_window_place"
        | "generate_window_next"
        | "model_bitnet_choose"
        | "model_bitnet_draw" => Stage::Reduce,
        _ => Stage::Native,
    }
}

/// A window of four positions that keeps two, within the small `BitNet`'s
/// six: six tokens after a prompt of two roll it twice.
const BITNET_OPTIONS: WindowOptions = WindowOptions { count: 6, end: None, width: 4, keep: 2 };

/// The small `BitNet` of `seed` as the library holds it in binary32, its
/// candidates reaching as far as `reach`.
fn bitnet_weights(model: &crate::bitnet::BitNetModel<'_>, reach: Reach) -> BitNetWeights<24, 8> {
    let options = HoldOptions {
        classify: ClassifyOptions { reach, ..ClassifyOptions::DEFAULT },
        ..HoldOptions::DEFAULT
    };
    model_weights::<f32, 24, 8>(model, options).expect("the library takes the model")
}

#[test]
fn a_bitnet_window_with_its_loop_reduced_chooses_as_the_pass_rolled_the_same_way() {
    let file = small_model_file(7);
    with_model(&file, |model| {
        let weights = bitnet_weights(model, Reach::BEST);
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let held = Held::new(HeldName::new("model"), weights);
        let prompt = tokens(&[1, 5]);
        let pass = BitNetPass::<f32>::new(model, TableOptions::DEFAULT.logits);
        let native = natively(pass, &prompt, BITNET_OPTIONS, Drawing::Greatest).expect("runs");
        assert_eq!((native.tokens.len(), native.rolls), (6, 2), "{native:?}");
        let mut run = staged::<BitNetGeneration<24, 8>>(
            &mut library,
            &held,
            &prompt,
            BITNET_OPTIONS,
            Drawing::Greatest,
            bitnet_loop_reduced,
            |_| (),
        )
        .expect("runs");
        assert_eq!(run.tokens, native.tokens);
        assert_eq!(run.steps, native.steps);
        let table = bitnet_held_table(&held, Drawing::Greatest);
        let (reduced, _) =
            check_reduced(&mut run.journal, &library, &table, Fuel::UNLIMITED).expect("checks");
        assert!(reduced > 0);
    });
}

#[test]
fn a_bitnet_window_that_draws_draws_as_the_pass_does_over_every_token() {
    let file = small_model_file(11);
    with_model(&file, |model| {
        let options = TableOptions { temperature: 0.5, ..TableOptions::DEFAULT };
        let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
        let weights = bitnet_weights(model, Reach::of(&table, options.logits));
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let drawn = DrawTable::new(table.clone(), options.logits, &weights).expect("covered");
        let drawn = drawn
            .hold(HeldName::new("sampling"), library.store_mut(), NodeLimit::UNLIMITED)
            .expect("held");
        let held = Held::new(HeldName::new("model"), weights);
        let prompt = tokens(&[2]);
        let pass = BitNetPass::<f32>::new(model, options.logits);
        let seed = 42;
        let native =
            natively(pass, &prompt, BITNET_OPTIONS, Drawing::Drawn { table: &table, seed })
                .expect("runs");
        assert_eq!(native.rolls, 1, "{native:?}");
        let drawing = Drawing::Drawn { table: &drawn, seed };
        let mut told = Vec::new();
        let mut run = staged::<BitNetGeneration<24, 8>>(
            &mut library,
            &held,
            &prompt,
            BITNET_OPTIONS,
            drawing,
            bitnet_loop_reduced,
            |progress| told.push(progress),
        )
        .expect("runs");
        assert_eq!(run.tokens, native.tokens);
        assert_eq!(run.steps, native.steps);
        // Every step and every token drawn is told as it ends, in order.
        let picked: Vec<TokenId> = told
            .iter()
            .filter_map(|&progress| match progress {
                Progress::Picked(token) => Some(token),
                Progress::Stepped(_) => None,
            })
            .collect();
        assert_eq!(picked, native.tokens);
        let stepped = told.iter().filter(|progress| matches!(progress, Progress::Stepped(_)));
        assert_eq!(stepped.count() as u64, native.steps);
        assert_eq!(told.last(), Some(&Progress::Picked(native.tokens[5])));
        let table = bitnet_held_table(&held, drawing);
        check_last_step::<BitNetGeneration<24, 8>>(
            &mut run.journal,
            &library,
            &table,
            Fuel::UNLIMITED,
        )
        .expect("checks");
    });
}

#[test]
fn a_draw_table_the_candidates_do_not_cover_is_refused() {
    let file = small_model_file(11);
    with_model(&file, |model| {
        let options = TableOptions { temperature: 0.5, ..TableOptions::DEFAULT };
        let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
        let weights = bitnet_weights(model, Reach::BEST);
        let refused = DrawTable::new(table, options.logits, &weights);
        assert!(matches!(refused, Err(DrawError::Reach { .. })), "{refused:?}");
    });
}
