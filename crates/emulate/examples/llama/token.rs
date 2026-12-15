//! `token`: one step of the model as terms. The integer model is made
//! into the library's Llama and run through a staged run of the library:
//! the positions before the last natively, and the last as the policy
//! says, by default every application reduced as its term and compared
//! with its native definition, and every product of a matrix and a vector
//! descended into, its rows and rescalings reduced. The next token is
//! chosen by the library's choice, reduced too. Every position's logits
//! must be the plain integer pass's, and the token its first greatest.
//!
//! `--prompt TEXT` encodes a prompt by the model's own tokenizer, natively,
//! in place of `--ids`; `--generate N` then reduces every step, the
//! prompt's and those of the `N` tokens it generates greedily, the cache
//! carried from step to step in the one session, and decodes the text.
//! The resident memory is printed as the run goes, its peak set back
//! before every step reduced.
//!
//! `--native NAMES` (by default `model_llama_embed`) names components to
//! compute natively at the steps reduced, each only on evidence: the
//! ledger of `--ledger FILE` must hold, under the digest of its term as the
//! library defines it now, agreeing comparisons at a position after the
//! first and none disagreeing. The run says which are native and on what
//! evidence, and reduces as the policy says any without it; it adds its
//! own ledger to the file. `--reduce-all` computes none natively. The
//! journal rebuilds any application, a native one too, as a term.
//! `--float` steps the float pass beside the run and says whether it
//! chooses the same tokens.
//!
//! `--window W,K` generates `--generate N` tokens after the prompt in a
//! rolling window of `W` positions that keeps `K` tokens when it rolls, as
//! one application of the library's loop: by default the loop's
//! bookkeeping, the choice and, with `--temperature T` and `--seed S`, the
//! draw reduced as terms, and the model's step native. It stops before
//! `--end ID` (by default `none`). The tokens and the steps must be those
//! of the plain integer pass rolled and drawn the same way; the run's
//! journal gains an entry a step, and `--check-last` rebuilds the last
//! step from it and reduces it alone as its term.
//!
//! `--show COLUMNSxROWS` with `--prompt` runs the loop that shows its text
//! instead, `model_llama_shown` or `model_llama_drawn_shown`, on a page of
//! that many cells in unscii-8's printable characters, from the page that
//! shows the prompt: every token decoded by the tokenizer's vocabulary and
//! appended to the page, the appends reduced as terms by default. The last
//! page must be the native page of the same text. `--show-frames
//! DIRECTORY` draws the prompt's page and the page after every token,
//! made from the journal, into a frame each. `--show-cycles S` shows it
//! on an interleaved display of `S` cycles a pixel instead, whose display
//! after every token, made from the journal, must be the native display
//! of the same text, the same term; its frames are drawn in blocks of a
//! pixel.
//!
//! `--timelapse DIRECTORY` draws the run's term, rebuilt from its journal,
//! at `--timelapse-frames N` (100 by default) evenly spaced beta-steps of
//! the run, from its start to its results, a PNG frame of
//! `--timelapse-size WxH` (1280x720 by default) each, all at one scale,
//! as the machine reaches them, each frame's term within
//! `--timelapse-limit NODES` (10⁹ by default). It prints what each frame
//! took: its nodes, the store's, the time and the memory.
//!
//! `--young OBJECTS` collects the young objects of the session's heap
//! alone in a window of that many between collections of the whole heap.
//!
//! `--list FILE` writes every entry of the run's journal, one a line: its
//! number, component, stage, parent and beta-steps in the run. The run
//! suggests an entry of a row's product, of a normalisation, of a head's
//! attention, and the largest it reduced within 10⁸ beta-steps;
//! `--write-suggested DIRECTORY` writes the term of each, rebuilt from the
//! journal and the model alone, in binary lambda calculus, and
//! `--write-entry N=FILE` that of entry `N`.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use lambda_diagram::{Dimensions, Height, Width};
use lambda_emulate::evidence::{Ledger, Requirement};
use lambda_emulate::float::argmax;
use lambda_emulate::huggingface::pipeline;
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::integer::{IntegerForward, IntegerModel};
use lambda_emulate::run::journal::{
    Argument, Entry, EntryIndex, HeldTable, Journal, Sources, Unpacker,
};
use lambda_emulate::run::timelapse::{TimelapseOptions, run_beta_steps, write_frames};
use lambda_emulate::run::window::{self, Drawing, IntegerPass, Progress, WindowOptions};
use lambda_emulate::run::{ComponentPolicy, IntegerChoice, RunOptions, Runner};
use lambda_emulate::{FloatForward, TokenId};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::Cycles;
use lambda_library::components::model::llama::ModelForward;
use lambda_library::components::model::llama::components::Sample;
use lambda_library::components::model::llama::{LlamaGeneration, ModelWeights};
use lambda_library::components::text::pipeline::Pipeline;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::HeldName;
use lambda_library::evaluation::{ComponentIdentity, Policy, Stage};
use lambda_library::{HeldTerm, Integer, Library, StandardLibrary};
use lambda_reduce::Fuel;
use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_syntax::blc;
use lambda_term::{NodeLimit, TermDigest, TermStore, term_digest};

use crate::reading::{parse_ids, read_file, read_model};
use crate::shown;
use crate::widths::Configuration;

pub fn token(directory: &str, options: &[String]) -> Result<(), String> {
    let mut ids = Vec::new();
    let mut configuration: Configuration = "smollm2-135m".parse()?;
    let mut rules = None;
    let mut list = None;
    let mut prompt = None;
    let mut generate = 0;
    let mut young = None;
    let mut suggested = None;
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut natives = vec!["model_llama_embed".to_owned()];
    let mut ledger_path = None;
    let mut float = false;
    let mut window = None;
    let mut end = None;
    let mut temperature = 0.0;
    let mut seed = 0;
    let mut check_last = false;
    let mut show = None;
    let mut show_frames = None;
    let mut show_cycles = None;
    let mut timelapse = None;
    let mut timelapse_options = TimelapseOptions {
        frames: 100,
        frame: Dimensions::new(Width::new(1280), Height::new(720)),
        limit: NodeLimit::nodes(1_000_000_000),
    };
    let mut options = options.iter();
    while let Some(option) = options.next() {
        match option.as_str() {
            "--reduce-all" => {
                natives.clear();
                continue;
            }
            "--float" => {
                float = true;
                continue;
            }
            "--check-last" => {
                check_last = true;
                continue;
            }
            _ => {}
        }
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--ids" => ids = parse_ids(value)?,
            "--prompt" => prompt = Some(value.clone()),
            "--generate" => {
                generate = value.parse().map_err(|_| format!("`{value}` is no count"))?;
            }
            "--configuration" => configuration = value.parse()?,
            "--policy" => rules = Some(value.clone()),
            "--native" => {
                natives =
                    value.split(',').filter(|name| !name.is_empty()).map(str::to_owned).collect();
            }
            "--ledger" => ledger_path = Some(value.clone()),
            "--window" => {
                let (width, keep) =
                    value.split_once(',').ok_or_else(|| format!("`{value}` is no window: W,K"))?;
                let count = |text: &str| text.parse().map_err(|_| format!("`{text}` is no count"));
                window = Some((count(width)?, count(keep)?));
            }
            "--end" => {
                end = match value.as_str() {
                    "none" => None,
                    id => {
                        Some(TokenId::new(id.parse().map_err(|_| format!("`{id}` is no token"))?))
                    }
                };
            }
            "--temperature" => {
                temperature = value.parse().map_err(|_| format!("`{value}` is no temperature"))?;
            }
            "--seed" => seed = value.parse().map_err(|_| format!("`{value}` is no seed"))?,
            "--list" => list = Some(value.clone()),
            "--show" => {
                let (columns, rows) =
                    value.split_once('x').ok_or_else(|| format!("`{value}` is no page"))?;
                let count = |text: &str| text.parse().map_err(|_| format!("`{text}` is no count"));
                show = Some(Shape { columns: count(columns)?, rows: count(rows)? });
            }
            "--show-frames" => show_frames = Some(value.clone()),
            "--show-cycles" => {
                let cycles = value.parse().map_err(|_| format!("`{value}` is no count"))?;
                show_cycles = Some(Cycles::new(cycles).map_err(|error| error.to_string())?);
            }
            "--young" => young = Some(value.parse().map_err(|_| format!("`{value}` is no count"))?),
            "--write-suggested" => suggested = Some(value.clone()),
            "--timelapse" => timelapse = Some(value.clone()),
            "--timelapse-frames" => {
                timelapse_options.frames =
                    value.parse().map_err(|_| format!("`{value}` is no count"))?;
                if timelapse_options.frames < 2 {
                    return Err("a timelapse has two frames or more".to_owned());
                }
            }
            "--timelapse-size" => {
                let (width, height) =
                    value.split_once('x').ok_or_else(|| format!("`{value}` is not WxH"))?;
                let pixels = |text: &str| text.parse().map_err(|_| format!("`{text}` is no size"));
                timelapse_options.frame =
                    Dimensions::new(Width::new(pixels(width)?), Height::new(pixels(height)?));
            }
            "--timelapse-limit" => {
                let nodes = value.parse().map_err(|_| format!("`{value}` is no count"))?;
                timelapse_options.limit = NodeLimit::nodes(nodes);
            }
            "--write-entry" => {
                let (entry, path) =
                    value.split_once('=').ok_or_else(|| format!("`{value}` is not N=FILE"))?;
                let entry = entry.parse().map_err(|_| format!("`{entry}` is no entry"))?;
                entries.push((entry, path.to_owned()));
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    let default =
        if window.is_some() { WINDOW_POLICY } else { "compare,model_llama_apply=descend" };
    let mut rules: ComponentPolicy =
        rules.as_deref().unwrap_or(default).parse().map_err(|error| format!("{error}"))?;
    memory("at the start");
    let (model, _) = read_model(directory)?;
    memory("the float model read");
    let pipeline = match (&prompt, generate) {
        (None, 0) => None,
        _ => {
            let file = read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
                .map_err(|error| format!("tokenizer.json: {error}"))?;
            Some(pipeline(&file).map_err(|error| format!("tokenizer.json: {error}"))?)
        }
    };
    if let (Some(text), Some(pipeline)) = (&prompt, &pipeline) {
        ids = pipeline.encode(text);
    }
    if ids.is_empty() {
        return Err("no prompt: --ids or --prompt".to_owned());
    }
    let name = configuration.name();
    let integer = IntegerModel::quantise(&model, configuration.options())
        .map_err(|error| format!("{name}: {error}"))?;
    memory("quantised");
    let float_model = if float {
        Some(model)
    } else {
        drop(model);
        None
    };
    let mut float_forward = float_model.as_ref().map(FloatForward::new);
    let weights = integer.model_weights().map_err(|error| format!("{name}: {error}"))?;
    if let Some((width, keep)) = window {
        let options = WindowOptions { count: generate as u64, end, width, keep };
        let show = show.map(|cells| Show {
            cells,
            frames: show_frames.as_deref(),
            text: prompt.as_deref(),
            cycles: show_cycles,
        });
        let settings = WindowSettings { options, temperature, seed, rules, check_last, show };
        return windowed(&integer, weights, &ids, pipeline.as_ref(), settings);
    }
    memory("the float model let go, the library's weights made");
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let stored = match &ledger_path {
        Some(path) if std::path::Path::new(path).exists() => {
            let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
            Ledger::read(&text).map_err(|error| format!("{path}: {error}"))?
        }
        _ => Ledger::new(),
    };
    let native = native_on_evidence(&library, &stored, &natives)?;
    let measuring = Rc::new(Cell::new(false));
    let policy = {
        let measuring = Rc::clone(&measuring);
        move |identity: &ComponentIdentity| {
            let earned = || {
                native
                    .iter()
                    .any(|(name, digest)| name == identity.name && *digest == identity.digest)
            };
            if !measuring.get() || earned() { Stage::Native } else { rules.stage(identity) }
        }
    };
    let forward = ModelForward::new(&weights);
    let collection = young.map_or(CollectionPolicy::DEFAULT, |young_objects| CollectionPolicy {
        young_objects,
        ..CollectionPolicy::DEFAULT
    });
    let options = RunOptions { collection, ..RunOptions::DEFAULT };
    let mut runner = Runner::new(&mut library, forward, None, policy, options);
    let mut check = IntegerForward::new(&integer);
    memory("the library and the run made");
    // With a generation every step is reduced; without one, the last.
    let steps = if generate > 0 { ids.len() + generate - 1 } else { ids.len() };
    let mut fed = ids.clone();
    let mut generated = Vec::new();
    let started = Instant::now();
    for position in 0..steps {
        let token = fed[position];
        let choosing = position + 1 >= ids.len();
        measuring.set(generate > 0 || position + 1 == ids.len());
        if !measuring.get() {
            runner.step(token).map_err(|error| format!("at {position}: {error}"))?;
            check.step(token).map_err(|error| format!("at {position}: {error}"))?;
            if let Some(forward) = &mut float_forward {
                forward.step(token).map_err(|error| format!("float, at {position}: {error}"))?;
            }
            continue;
        }
        if position > 0 && generate == 0 {
            println!("{position} positions natively in {:.1} s", started.elapsed().as_secs_f64());
        }
        reset_peak();
        let before = runner.session_metrics().beta_steps;
        let step = Instant::now();
        let logits = runner.step(token).map_err(|error| format!("at {position}: {error}"))?;
        let expected = check.step(token).map_err(|error| format!("at {position}: {error}"))?;
        let expected: Vec<Integer> = expected.iter().map(|&x| Integer::from(x)).collect();
        if logits != expected {
            return Err(format!("at position {position}: the logits differ from the integer pass"));
        }
        let float_choice = match &mut float_forward {
            Some(forward) => {
                let logits = forward
                    .step(token)
                    .map_err(|error| format!("float, at {position}: {error}"))?;
                argmax(logits)
            }
            None => None,
        };
        let mut next = String::new();
        if choosing {
            let chosen = runner
                .choose(&logits, &mut IntegerChoice::Greatest)
                .map_err(|error| format!("choice: {error}"))?;
            let greatest = (0..logits.len())
                .fold(0, |best, index| if logits[index] > logits[best] { index } else { best });
            if chosen.index() != greatest {
                return Err(format!(
                    "at position {position}: the choice is not the greatest logit"
                ));
            }
            next = format!(", next token {} (its first greatest logit)", chosen.index());
            if let Some(float) = float_choice {
                let same = if float == chosen.index() { "the same" } else { "NOT the same" };
                next.push_str(&format!("; the float pass chooses {float}, {same}"));
            }
            generated.push(chosen);
            fed.push(chosen);
        }
        let size = runner.session_size();
        println!(
            "position {position}, token {}: {} beta-steps in {:.1} s{next}, the logits the \
             integer pass's; the session {} nodes, {} instructions, {} objects on the heap",
            token.index(),
            runner.session_metrics().beta_steps - before,
            step.elapsed().as_secs_f64(),
            size.nodes,
            size.instructions,
            size.heap_objects,
        );
        let metrics = runner.session_metrics();
        println!(
            "the heap so far: {} objects at the most, {} surviving a collection at the most, \
             {} collections",
            metrics.peak_heap_objects, metrics.peak_survivors, metrics.collections
        );
        memory("after the step");
    }
    if let Some(pipeline) = &pipeline {
        let text = |tokens: &[TokenId]| {
            pipeline.decode(tokens).map_or_else(
                |error| format!("({error:?})"),
                |bytes| String::from_utf8_lossy(&bytes).into_owned(),
            )
        };
        println!(
            "the text: {:?} + {:?}, in {:.0} s",
            text(&ids),
            text(&generated),
            started.elapsed().as_secs_f64()
        );
    }
    let (journal, ledger) = runner.finish();
    let size = journal.size();
    let in_memory = size.entries * std::mem::size_of::<Entry>()
        + size.arguments * std::mem::size_of::<Argument>()
        + usize::try_from(size.value_bits.div_ceil(8)).unwrap_or(usize::MAX);
    println!("journal: about {:.1} MB in memory", in_memory as f64 / 1e6);
    println!(
        "journal: {} entries, {} arguments, {} components, {} values in {} bytes{}",
        size.entries,
        size.arguments,
        size.components,
        size.values,
        size.value_bits.div_ceil(8),
        journal.failure().map_or_else(String::new, |failure| format!("; {failure}"))
    );
    let (mut applications, mut reduced, mut agreed, mut disagreed) = (0, 0, 0, 0);
    for (component, evidence) in ledger.components() {
        applications += evidence.applications;
        reduced += evidence.reduced;
        agreed += evidence.agreements;
        disagreed += evidence.disagreements;
        if let Some((position, what)) = &evidence.first_disagreement {
            println!("{component} disagreed first at {position:?}: {what}");
        }
    }
    println!(
        "ledger: {applications} applications, {reduced} reduced, {agreed} agreed with the native \
         definition, {disagreed} disagreed"
    );
    if let Some(path) = &ledger_path {
        let mut stored = stored;
        stored.absorb(&ledger);
        let mut text = Vec::new();
        stored.write(&mut text).map_err(|error| format!("{path}: {error}"))?;
        std::fs::write(path, text).map_err(|error| format!("{path}: {error}"))?;
    }
    if let Some(path) = &list {
        write_list(&journal, path)?;
    }
    let held = HeldTable::llama(&weights);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    for (what, entry) in suggestions(&journal) {
        let cost = journal.entry(entry).cost_in_run.map_or(0, |cost| cost.beta_steps);
        println!("suggested, {what}: entry {}, {cost} beta-steps", entry.index());
        if let Some(directory) = &suggested {
            let name = journal.component(journal.entry(entry).component).name;
            let path = format!("{directory}/entry-{}-{name}.blc", entry.index());
            write_entry(&mut unpacker, sources, entry, &path)?;
        }
    }
    for (entry, path) in &entries {
        if *entry >= journal.len() {
            return Err(format!("the journal has no entry {entry}"));
        }
        write_entry(&mut unpacker, sources, EntryIndex::new(*entry), path)?;
    }
    if let Some(directory) = &timelapse {
        let total = run_beta_steps(&journal);
        reset_peak();
        let path = std::path::Path::new(directory);
        let costs = write_frames(&mut unpacker, sources, timelapse_options, path, |index, cost| {
            println!(
                "frame {index}: beta-step {} of {total}, its shared form built in {} nodes, the store \
                 {} nodes, {:.1} s",
                cost.beta_steps,
                cost.nodes,
                cost.store_nodes,
                cost.time.as_secs_f64()
            );
            memory(&format!("after frame {index}"));
        })
        .map_err(|error| error.to_string())?;
        println!("The timelapse: {} frames in {directory}.", costs.len());
    }
    Ok(())
}

/// The components of `names` that `stored` holds the evidence for, as the
/// library defines them now, by name and digest; it says of each whether it
/// will be computed natively, and on what evidence.
fn native_on_evidence(
    library: &Library,
    stored: &Ledger,
    names: &[String],
) -> Result<Vec<(String, TermDigest)>, String> {
    let mut native = Vec::new();
    for name in names {
        let term = library
            .lookup(name)
            .ok_or_else(|| format!("`{name}` is no component of the library"))?;
        let digest = term_digest(library.store(), term);
        let evidence = stored
            .components()
            .into_iter()
            .find(|(known, _)| known.name == name.as_str() && known.digest == digest)
            .map(|(_, evidence)| evidence)
            .filter(|evidence| Requirement::DEFAULT.met_by(evidence));
        match evidence {
            Some(evidence) => {
                println!(
                    "{name} {digest}: native, on {} agreeing comparisons at {} positions, {} after \
                     the first, none disagreeing, {:.0} beta-steps an application",
                    evidence.agreements,
                    evidence.positions.len(),
                    evidence.later_positions(),
                    evidence.beta_steps_an_application().unwrap_or(0.0),
                );
                native.push((name.clone(), digest));
            }
            None => println!(
                "{name} {digest}: reduced as the policy says, as the ledger holds no evidence \
                 that meets the requirement"
            ),
        }
    }
    Ok(native)
}

/// What a run in a window asks besides the model and the prompt, and
/// with `show` the page it shows its text on.
struct WindowSettings<'a> {
    options: WindowOptions,
    temperature: f64,
    seed: u64,
    rules: ComponentPolicy,
    check_last: bool,
    show: Option<Show<'a>>,
}

/// The page a run in a window shows its text on.
struct Show<'a> {
    /// Its cells.
    cells: Shape,
    /// The directory of its frames, if any.
    frames: Option<&'a str>,
    /// The prompt's text.
    text: Option<&'a str>,
    /// The cycles of an interleaved display, if the page is one.
    cycles: Option<Cycles>,
}

/// The policy of a run in a window unless `--policy` says otherwise: the
/// loop descended into, its bookkeeping, the choice and the draw reduced
/// as terms, the model's step native.
const WINDOW_POLICY: &str = "native,model_llama_window=descend,model_llama_drawn=descend,\
                             model_llama_shown=descend,model_llama_drawn_shown=descend,\
                             display_text_append=reduce,display_interleaved_append=reduce,\
                             generate_window_place=reduce,generate_window_next=reduce,\
                             model_llama_choose=reduce,sample_logits=reduce";

/// Generates after `prompt` in a rolling window as one application of the
/// library's loop, checks the tokens and the steps against the plain
/// integer pass rolled and drawn the same way, and says what the run and
/// its journal took; with `check_last`, rebuilds the last step from the
/// journal and reduces it alone.
fn windowed(
    integer: &IntegerModel,
    weights: ModelWeights,
    prompt: &[TokenId],
    pipeline: Option<&Pipeline>,
    settings: WindowSettings<'_>,
) -> Result<(), String> {
    let WindowSettings { options, temperature, seed, rules, check_last, show } = settings;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let started = Instant::now();
    let model = window::hold_model(&mut library, Rc::new(weights));
    println!(
        "the model held as a term in {:.1} s, the store {} nodes",
        started.elapsed().as_secs_f64(),
        library.store().len()
    );
    memory("the model held");
    let table = if temperature > 0.0 {
        let table_options =
            TableOptions { temperature, logits: integer.options().logits.0, power: 15 };
        let table = SamplingTable::exponential(table_options, LengthLimit::DEFAULT)
            .map_err(|error| error.to_string())?;
        let name = HeldName::new("sampling");
        Some(
            Sample::hold(name, table, library.store_mut(), DEFAULT_NODE_LIMIT)
                .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let drawing = match &table {
        None => Drawing::Greatest,
        Some(table) => Drawing::Drawn { table, seed },
    };
    let started = Instant::now();
    let native =
        window::natively(IntegerPass::new(integer), prompt, options, drawing.map(HeldTerm::value))
            .map_err(|error| error.to_string())?;
    let native_seconds = started.elapsed().as_secs_f64();
    memory("the native pass rolled");
    if let Some(Show { cells, frames, text, cycles }) = show {
        let pipeline = pipeline.ok_or("a run that shows its text needs the tokenizer")?;
        let text = text.ok_or("a run that shows its text needs --prompt")?;
        let prompt = (text.as_bytes(), prompt);
        let request = shown::ShowRequest { cells, cycles, frames, prompt, native: &native.tokens };
        println!("the native pass took {native_seconds:.1} s");
        let held = || window::held_table(&model, drawing);
        let progress = |progress| {
            if let Progress::Picked(token) = progress {
                let text = pipeline.decode(&[token]).unwrap_or_default();
                println!("token {}: {:?}", token.get(), String::from_utf8_lossy(&text));
            }
        };
        return shown::shown::<LlamaGeneration>(
            &mut library,
            (&model, pipeline),
            (options, drawing),
            &request,
            (rules, progress),
            held,
        );
    }
    let started = Instant::now();
    let mut run = window::staged::<LlamaGeneration>(
        &mut library,
        &model,
        prompt,
        options,
        drawing,
        rules,
        |_| (),
    )
    .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    memory("the run in the window");
    if let Some(pipeline) = pipeline {
        let text = |tokens: &[TokenId]| {
            pipeline.decode(tokens).map_or_else(
                |error| format!("({error:?})"),
                |bytes| String::from_utf8_lossy(&bytes).into_owned(),
            )
        };
        println!("the text: {:?} + {:?}", text(prompt), text(&run.tokens));
    }
    println!(
        "{} tokens in a window of {} keeping {}, {} rolls and {} steps, in {seconds:.1} s: {:.3} \
         tokens a second; the native pass took {native_seconds:.1} s",
        run.tokens.len(),
        options.width,
        options.keep,
        native.rolls,
        run.steps,
        run.tokens.len() as f64 / seconds
    );
    if run.tokens != native.tokens {
        return Err("the tokens are not the native pass's".to_owned());
    }
    if run.steps != native.steps {
        return Err(format!("the run took {} steps, the native pass {}", run.steps, native.steps));
    }
    println!("the same tokens as the native pass, rolled the same way, in as many steps");
    let size = run.journal.size();
    let in_memory = size.entries * std::mem::size_of::<Entry>()
        + size.arguments * std::mem::size_of::<Argument>()
        + usize::try_from(size.value_bits.div_ceil(8)).unwrap_or(usize::MAX);
    println!(
        "journal: {} entries, {} arguments, {} values in {} bytes, {} bytes a step; about {} bytes \
         a step in memory",
        size.entries,
        size.arguments,
        size.values,
        size.value_bits.div_ceil(8),
        size.value_bits.div_ceil(8) / run.steps.max(1),
        in_memory as u64 / run.steps.max(1)
    );
    if check_last {
        let held = window::held_table(&model, drawing);
        let started = Instant::now();
        let (last, cost) = window::check_last_step::<LlamaGeneration>(
            &mut run.journal,
            &library,
            &held,
            Fuel::UNLIMITED,
        )
        .map_err(|error| error.to_string())?;
        println!(
            "the last step, entry {}, rebuilt from the journal and reduced alone as its term, \
             reaches its recorded result in {} beta-steps ({:.1} s)",
            last.index(),
            cost.beta_steps,
            started.elapsed().as_secs_f64()
        );
        memory("the last step checked");
    }
    Ok(())
}

/// A line of `/proc/self/status`, in kilobytes.
fn status_kilobytes(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with(field))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// Prints the resident memory now and at its peak since it was last set
/// back.
fn memory(when: &str) {
    let megabytes =
        |field| status_kilobytes(field).map_or(0.0, |kilobytes| kilobytes as f64 / 1024.0);
    println!(
        "memory {when}: {:.0} MB resident, {:.0} MB at the peak",
        megabytes("VmRSS:"),
        megabytes("VmHWM:")
    );
}

/// Sets the process's peak resident memory back to what it holds now.
fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// Every entry of `journal`, one a line.
fn write_list(journal: &Journal, path: &str) -> Result<(), String> {
    use std::io::Write as _;
    let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
    let mut out = std::io::BufWriter::new(file);
    let mut write = || -> std::io::Result<()> {
        writeln!(out, "entry\tcomponent\tstage\tparent\tbeta-steps")?;
        for (index, entry) in journal.entries().iter().enumerate() {
            let parent =
                entry.parent.map_or_else(|| "-".to_owned(), |parent| parent.index().to_string());
            let cost = entry
                .cost_in_run
                .map_or_else(|| "-".to_owned(), |cost| cost.beta_steps.to_string());
            let name = journal.component(entry.component).name;
            writeln!(out, "{index}\t{name}\t{}\t{parent}\t{cost}", entry.stage)?;
        }
        out.flush()
    };
    write().map_err(|error| format!("{path}: {error}"))?;
    println!("listed {} entries in {path}", journal.len());
    Ok(())
}

/// A reduced entry of each kind worth watching: the one of median cost
/// among a row's products, the normalisations and the heads' attention,
/// and the largest reduced within 10⁸ beta-steps.
fn suggestions(journal: &Journal) -> Vec<(&'static str, EntryIndex)> {
    let reduced = |name: &str| {
        let mut found: Vec<(u64, EntryIndex)> = journal
            .entries()
            .iter()
            .enumerate()
            .filter(|(_, entry)| journal.component(entry.component).name == name)
            .filter_map(|(index, entry)| {
                entry.cost_in_run.map(|cost| (cost.beta_steps, EntryIndex::new(index)))
            })
            .collect();
        found.sort_unstable();
        found.get(found.len() / 2).map(|&(_, entry)| entry)
    };
    let mut chosen = Vec::new();
    for (what, name) in [
        ("a row's product", "integer_matrix_row_apply"),
        ("a normalisation", "model_llama_normalise"),
        ("a head's attention", "model_llama_attend"),
    ] {
        if let Some(entry) = reduced(name) {
            chosen.push((what, entry));
        }
    }
    let largest = journal
        .entries()
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| entry.cost_in_run.map(|cost| (cost.beta_steps, index)))
        .filter(|&(beta_steps, _)| beta_steps <= 100_000_000)
        .max();
    if let Some((_, index)) = largest {
        chosen.push(("the largest within 10⁸ beta-steps", EntryIndex::new(index)));
    }
    chosen
}

/// The term of `entry`, rebuilt alone, written to `path` in binary lambda
/// calculus.
fn write_entry(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    entry: EntryIndex,
    path: &str,
) -> Result<(), String> {
    let mut store = TermStore::new();
    let term = unpacker
        .unpack(sources, entry, &mut store)
        .map_err(|error| format!("entry {}: {error}", entry.index()))?;
    let bits = blc::encoded_length(&store, term);
    let limit = blc::BitLimit::DEFAULT;
    if bits > limit.get() {
        return Err(format!(
            "entry {} takes {bits} bits written out, more than the {} allowed",
            entry.index(),
            limit.get()
        ));
    }
    let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
    blc::write(&store, term, std::io::BufWriter::new(file))
        .map_err(|error| format!("{path}: {error}"))?;
    println!("wrote entry {} in {bits} bits to {path}", entry.index());
    Ok(())
}
