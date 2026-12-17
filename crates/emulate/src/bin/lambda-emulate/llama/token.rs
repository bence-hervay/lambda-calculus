//! `llama token`: one step of a Llama as terms, or a run of its steps,
//! in a rolling window or shown on a page. `--help` says what each option
//! does.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use clap::Args;

use lambda_diagram::{Dimensions, Height, Width};
use lambda_emulate::evidence::{Ledger, Requirement};
use lambda_emulate::float::argmax;
use lambda_emulate::huggingface::pipeline;
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::integer::{IntegerForward, IntegerModel};
use lambda_emulate::memory::{Resident, reset_peak};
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

use super::configuration::Configuration;
use super::reading::read_model;
use crate::failure::{Failure, check_failed, file_failed, refused};
use crate::files::read_file;
use crate::files::stored_ledger;
use crate::shown;
use crate::values::{self, End, Ids};

/// Run a step of a Llama as terms, or generate, in a window or on a page
///
/// The integer model is made into the library's Llama and run through a
/// staged run of the library: the positions before the last natively, and
/// the last as the policy says, by default every application reduced as
/// its term and compared with its native definition, and every product of
/// a matrix and a vector descended into, its rows and rescalings reduced.
/// The next token is chosen by the library's choice, reduced too. Every
/// position's logits must be the plain integer pass's, and the token its
/// first greatest.
///
/// With `--generate N` it reduces every step, the prompt's and those of
/// the `N` tokens it generates greedily, the cache carried from step to
/// step in the one session, and decodes the text. The resident memory is
/// printed as the run goes, its peak set back before every step reduced.
///
/// With `--window W,K` it generates in a rolling window as one application
/// of the library's loop, and with `--show` that loop shows its text on a
/// page. The journal rebuilds any application, a native one too, as a
/// term.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a Llama's directory, its tokenizer.json for --prompt (docs/models.md).\n\
                        Example: lambda-emulate llama token models/SmolLM2-135M --prompt 'Once upon a time'"
)]
pub struct Token {
    /// The model's directory
    directory: String,
    /// The prompt's ids, between commas
    #[arg(long, conflicts_with = "prompt")]
    ids: Option<Ids>,
    /// The prompt, encoded natively by the model's own tokenizer
    #[arg(long)]
    prompt: Option<String>,
    /// How many tokens to generate after the prompt, every step reduced
    #[arg(long, default_value_t = 0)]
    generate: usize,
    /// The configuration of the integer model, as `widths` takes it
    #[arg(long, default_value = "smollm2-135m")]
    configuration: Configuration,
    /// Components to compute natively at the steps reduced, between
    /// commas, each only on the evidence of `--ledger`: agreeing
    /// comparisons under the digest of its term as the library defines it
    /// now, at a position after the first, and none disagreeing
    #[arg(long = "native", value_delimiter = ',', default_value = "model_llama_embed")]
    natives: Vec<String>,
    /// Compute no component natively
    #[arg(long, conflicts_with = "natives")]
    reduce_all: bool,
    /// The ledger the evidence is read from; the run adds its own
    #[arg(long = "ledger")]
    ledger_path: Option<String>,
    /// Step the float pass beside the run and say whether it chooses the
    /// same tokens
    #[arg(long)]
    float: bool,
    /// Generate in a rolling window of `W` positions that keeps `K` tokens
    /// when it rolls, `W,K`: by default the loop's bookkeeping, the choice
    /// and the draw reduced as terms, and the model's step native
    #[arg(long, value_parser = values::window)]
    window: Option<(u64, u64)>,
    /// The token a run in a window stops before, or `none`, the default
    #[arg(long)]
    end: Option<End>,
    /// Draw every token in a window at this temperature
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    /// The seed of the draw
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Rebuild the window's last step from the journal and reduce it alone
    /// as its term
    #[arg(long)]
    check_last: bool,
    /// With `--prompt`, run the loop that shows its text on a page of
    /// `COLUMNSxROWS` cells in unscii-8's printable characters, the
    /// appends reduced as terms; the last page must be the native page of
    /// the same text
    #[arg(long, value_parser = values::page)]
    show: Option<Shape>,
    /// Draw the prompt's page and the page after every token, made from
    /// the journal, into this directory
    #[arg(long)]
    show_frames: Option<String>,
    /// Show the text on an interleaved display of this many cycles a pixel
    /// instead, whose display after every token must be the native
    /// display of the same text
    #[arg(long, value_parser = values::cycles)]
    show_cycles: Option<Cycles>,
    /// What each component is, `rest,name=rule,…`; by default every
    /// application compared and every product descended into, and in a
    /// window the loop's own policy
    #[arg(long = "policy")]
    rules: Option<String>,
    /// Collect the young objects of the session's heap alone in a window
    /// of this many between collections of the whole heap
    #[arg(long)]
    young: Option<usize>,
    /// Write every entry of the run's journal to this file, one a line:
    /// its number, component, stage, parent and beta-steps in the run
    #[arg(long)]
    list: Option<String>,
    /// Write the term of each entry the run suggests, rebuilt from the
    /// journal and the model alone, in binary lambda calculus, into this
    /// directory
    #[arg(long = "write-suggested")]
    suggested: Option<String>,
    /// Write the term of entry `N` to `FILE`, `N=FILE`; may be repeated
    #[arg(long = "write-entry", value_parser = values::entry_file)]
    entries: Vec<(usize, String)>,
    /// Draw the run's term, rebuilt from its journal, at evenly spaced
    /// beta-steps into PNG frames in this directory, as the machine
    /// reaches them; prints what each frame took
    #[arg(long)]
    timelapse: Option<String>,
    /// How many frames the timelapse draws, two or more
    #[arg(long, default_value_t = 100,
          value_parser = clap::builder::RangedU64ValueParser::<u64>::new().range(2..))]
    timelapse_frames: u64,
    /// The size of a timelapse frame, `WxH`
    #[arg(long, value_parser = values::size, default_value = "1280x720")]
    timelapse_size: (u32, u32),
    /// The most nodes the term of one frame may take
    #[arg(long, default_value_t = 1_000_000_000)]
    timelapse_limit: u64,
}

impl Token {
    /// Runs the step or the steps, and prints what they took.
    pub fn run(&self) -> Result<(), Failure> {
        let directory = self.directory.as_str();
        let mut ids = self.ids.clone().map(|ids| ids.0).unwrap_or_default();
        let Self { configuration, rules, prompt, generate, young, .. } = self;
        let (generate, young, float, check_last) = (*generate, *young, self.float, self.check_last);
        let (window, temperature, seed) = (self.window, self.temperature, self.seed);
        let (show, show_frames, show_cycles) = (self.show, &self.show_frames, self.show_cycles);
        let ledger_path = &self.ledger_path;
        let end = self.end.and_then(|end| end.0);
        let natives: Vec<String> = if self.reduce_all {
            Vec::new()
        } else {
            self.natives.iter().filter(|name| !name.is_empty()).cloned().collect()
        };
        let (width, height) = self.timelapse_size;
        let timelapse_options = TimelapseOptions {
            frames: self.timelapse_frames,
            frame: Dimensions::new(Width::new(width), Height::new(height)),
            limit: NodeLimit::nodes(self.timelapse_limit),
        };
        let default =
            if window.is_some() { WINDOW_POLICY } else { "compare,model_llama_apply=descend" };
        let rules: ComponentPolicy =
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
            return Err(Failure::from("no prompt: --ids or --prompt"));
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
            Some(path) => stored_ledger(path)?,
            None => Ledger::new(),
        };
        let native = native_on_evidence(&library, &stored, &natives)?;
        let float_forward = float_model.as_ref().map(FloatForward::new);
        let models = (&integer, &weights, float_forward);
        let run = (ids.as_slice(), generate, young);
        let (journal, ledger) =
            run_steps(&mut library, run, models, (rules, native), pipeline.as_ref())?;
        let stored = ledger_path.as_ref().map(|path| (path, stored));
        self.report(&journal, &ledger, stored, (&library, &weights), timelapse_options)
    }

    /// Says what the journal and the ledger hold, adds the ledger to the
    /// stored one, lists the journal, writes the entries asked for and
    /// draws the timelapse.
    fn report(
        &self,
        journal: &Journal,
        ledger: &Ledger,
        stored: Option<(&String, Ledger)>,
        (library, weights): (&Library, &ModelWeights),
        timelapse_options: TimelapseOptions,
    ) -> Result<(), Failure> {
        let Self { list, suggested, entries, timelapse, .. } = self;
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
        if let Some((path, mut stored)) = stored {
            stored.absorb(ledger);
            let mut text = Vec::new();
            stored.write(&mut text).map_err(|error| format!("{path}: {error}"))?;
            std::fs::write(path, text).map_err(|error| file_failed!("{path}: {error}"))?;
        }
        if let Some(path) = &list {
            let failed = |error: std::io::Error| format!("{path}: {error}");
            let mut writer = std::io::BufWriter::new(std::fs::File::create(path).map_err(failed)?);
            journal
                .write_list(&mut writer)
                .and_then(|()| std::io::Write::flush(&mut writer))
                .map_err(failed)?;
            println!("listed {} entries in {path}", journal.len());
        }
        let held = HeldTable::llama(weights);
        let sources = Sources { journal, library, held: &held };
        let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
        for (what, entry) in suggestions(journal) {
            let cost = journal.entry(entry).cost_in_run.map_or(0, |cost| cost.beta_steps);
            println!("suggested, {what}: entry {}, {cost} beta-steps", entry.index());
            if let Some(directory) = &suggested {
                let name = journal.component(journal.entry(entry).component).name;
                let path = format!("{directory}/entry-{}-{name}.blc", entry.index());
                write_entry(&mut unpacker, sources, entry, &path)?;
            }
        }
        for (entry, path) in entries {
            if *entry >= journal.len() {
                return Err(refused!("the journal has no entry {entry}"));
            }
            write_entry(&mut unpacker, sources, EntryIndex::new(*entry), path)?;
        }
        if let Some(directory) = &timelapse {
            let total = run_beta_steps(journal);
            let _ = reset_peak();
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
}

/// Runs the integer pass's steps on the library's components, natively
/// until the positions measured, checking every measured step's logits
/// against the native integer pass and its choice against the float
/// pass's, if one is given; the run's journal and ledger.
fn run_steps(
    library: &mut Library,
    (ids, generate, young): (&[TokenId], usize, Option<usize>),
    (integer, weights, mut float_forward): (&IntegerModel, &ModelWeights, Option<FloatForward<'_>>),
    (mut rules, native): (ComponentPolicy, Vec<(String, TermDigest)>),
    pipeline: Option<&Pipeline>,
) -> Result<(Journal, Ledger), Failure> {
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
    let forward = ModelForward::new(weights);
    let collection = young.map_or(CollectionPolicy::DEFAULT, |young_objects| CollectionPolicy {
        young_objects,
        ..CollectionPolicy::DEFAULT
    });
    let options = RunOptions { collection, ..RunOptions::DEFAULT };
    let mut runner = Runner::new(library, forward, None, policy, options);
    let mut check = IntegerForward::new(integer);
    memory("the library and the run made");
    // With a generation every step is reduced; without one, the last.
    let steps = if generate > 0 { ids.len() + generate - 1 } else { ids.len() };
    let mut fed = ids.to_vec();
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
        let _ = reset_peak();
        let before = runner.session_metrics().beta_steps;
        let step = Instant::now();
        let logits = runner.step(token).map_err(|error| format!("at {position}: {error}"))?;
        let expected = check.step(token).map_err(|error| format!("at {position}: {error}"))?;
        let expected: Vec<Integer> = expected.iter().map(|&x| Integer::from(x)).collect();
        if logits != expected {
            return Err(check_failed!(
                "at position {position}: the logits differ from the integer pass"
            ));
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
                return Err(refused!(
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
    if let Some(pipeline) = pipeline {
        let text = |tokens: &[TokenId]| {
            pipeline.decode(tokens).map_or_else(
                |error| format!("({error:?})"),
                |bytes| String::from_utf8_lossy(&bytes).into_owned(),
            )
        };
        println!(
            "the text: {:?} + {:?}, in {:.0} s",
            text(ids),
            text(&generated),
            started.elapsed().as_secs_f64()
        );
    }
    Ok(runner.finish())
}

/// The components of `names` that `stored` holds the evidence for, as the
/// library defines them now, by name and digest; it says of each whether it
/// will be computed natively, and on what evidence.
fn native_on_evidence(
    library: &Library,
    stored: &Ledger,
    names: &[String],
) -> Result<Vec<(String, TermDigest)>, Failure> {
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
) -> Result<(), Failure> {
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
        return Err(Failure::check("the tokens are not the native pass's"));
    }
    if run.steps != native.steps {
        return Err(refused!("the run took {} steps, the native pass {}", run.steps, native.steps));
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

/// Prints the resident memory now and at its peak since it was last set
/// back.
fn memory(when: &str) {
    let Resident { now, peak } = Resident::read().unwrap_or_default();
    println!(
        "memory {when}: {:.0} MB resident, {:.0} MB at the peak",
        now.megabytes(),
        peak.megabytes()
    );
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
) -> Result<(), Failure> {
    let mut store = TermStore::new();
    let term = unpacker
        .unpack(sources, entry, &mut store)
        .map_err(|error| format!("entry {}: {error}", entry.index()))?;
    let bits = blc::encoded_length(&store, term);
    let limit = blc::BitLimit::DEFAULT;
    if bits > limit.get() {
        return Err(refused!(
            "entry {} takes {bits} bits written out, more than the {} allowed",
            entry.index(),
            limit.get()
        ));
    }
    let file = std::fs::File::create(path).map_err(|error| file_failed!("{path}: {error}"))?;
    blc::write(&store, term, std::io::BufWriter::new(file))
        .map_err(|error| file_failed!("{path}: {error}"))?;
    println!("wrote entry {} in {bits} bits to {path}", entry.index());
    Ok(())
}
