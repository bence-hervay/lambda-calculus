//! `window`: generates in a rolling window as one application of the
//! library's loop for `BitNet`, `model_bitnet_float64_window` (or
//! `_drawn` with `--temperature T` and `--seed S`, or `float32` with
//! `--format binary32`). The loop's bookkeeping, the window's place and
//! next token, the choice and the draw are reduced as terms; the model's
//! step is descended into, and each of its components is computed
//! natively only on the evidence of the ledgers of `--ledger FILE,...` (an
//! agreeing comparison at a position after the first and none
//! disagreeing, under the digest of its term as the library defines it
//! now), and compared otherwise; the products and the classifier, too
//! large to reduce whole, are descended into as `token` does.
//!
//! The tokens and the steps must be those of the plain pass in the same
//! format, rolled and drawn the same way, which runs first. A window of
//! `--window W,K` positions (64,8 by default) keeps `K` tokens when it
//! rolls; the run generates `--generate N` tokens (16 by default) after
//! `--prompt TEXT` (or `--ids IDS`), stopping before `--end ID` (none by
//! default). It prints every step as it ends, with the time and the
//! memory; every token as it is picked, with whether it is the pass's;
//! and every component's stage and why when it is first met; at the end
//! what the journal holds, by stage, and with
//! `--check` it rebuilds every application the run reduced from the
//! journal and reduces it alone. `--list FILE` writes the journal's
//! entries, one a line; `--policy RULES` replaces the rules a component
//! without evidence is staged by; `--write-ledger FILE` adds what every
//! application of the run showed to the evidence in the file, made if it
//! does not exist, each step at a position of its own, so that a later run
//! can read it with `--ledger`, a disagreement too if the run ends on one.
//!
//! With `--show COLUMNSxROWS` the run is the loop that shows its text
//! instead, `model_bitnet_float64_shown` or its drawn or `float32` kin,
//! on a page of that many cells, every append reduced as a term; it needs
//! `--prompt`, and `--show-frames DIR` draws the page after every token
//! from the journal.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use lambda_emulate::bitnet::library::{HoldOptions, model_weights};
use lambda_emulate::bitnet::{BitNetModel, Float};
use lambda_emulate::evidence::{EvidencePolicy, Ledger, Requirement};
use lambda_emulate::memory::Resident;
use lambda_emulate::model::TokenId;
use lambda_emulate::run::ComponentPolicy;
use lambda_emulate::run::journal::{EntryIndex, Journal};
use lambda_emulate::run::window::{self, BitNetPass, Drawing, Progress, WindowOptions};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::model::bitnet::BitNetGeneration;
use lambda_library::components::model::bitnet::classifier::{ClassifyOptions, Reach};
use lambda_library::components::model::bitnet::components::DrawTable;
use lambda_library::components::text::pipeline::Pipeline;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{ComponentIdentity, Held, HeldName, Policy, Stage};
use lambda_library::number::FixedExponential;
use lambda_library::{Floating, StandardLibrary};
use lambda_reduce::Fuel;

use crate::format::Format;
use crate::reading::{encode, parse_ids, read_pipeline, with_model};
use crate::shown;

/// The components of the loop, staged by the rules whatever a ledger
/// holds, so that the loop, the window and the draw are always terms.
const LOOP: [&str; 13] = [
    "model_bitnet_float64_window",
    "model_bitnet_float64_drawn",
    "model_bitnet_float32_window",
    "model_bitnet_float32_drawn",
    "model_bitnet_float64_shown",
    "model_bitnet_float64_drawn_shown",
    "model_bitnet_float32_shown",
    "model_bitnet_float32_drawn_shown",
    "generate_window_place",
    "generate_window_next",
    "model_bitnet_choose",
    "model_bitnet_draw",
    "display_text_append",
];

/// The rules unless `--policy` says otherwise: the loop descended into,
/// its bookkeeping, choice and draw reduced; the step, the products and
/// the classifier descended into; everything else native, which the
/// evidence policy compares unless the ledger has its evidence.
const RULES: &str = "native,model_bitnet_float64_window=descend,model_bitnet_float64_drawn=descend,\
                     model_bitnet_float32_window=descend,model_bitnet_float32_drawn=descend,\
                     generate_window_place=reduce,generate_window_next=reduce,\
                     model_bitnet_choose=reduce,model_bitnet_draw=reduce,\
                     model_bitnet_float64_step=descend,model_bitnet_float32_step=descend,\
                     model_bitnet_ternary_apply=descend,model_bitnet_classify=descend,\
                     model_bitnet_scores=descend,integer_matrix_apply_formed=descend";

/// What a run is asked to do.
struct Settings {
    prompt: Vec<TokenId>,
    options: WindowOptions,
    temperature: f64,
    seed: u64,
    rules: ComponentPolicy,
    ledger: Ledger,
    check: bool,
    list: Option<String>,
    /// The file the run's ledger is added to.
    write_ledger: Option<String>,
    /// The page's cells, the frames' directory, and the prompt's text.
    show: Option<(Shape, Option<String>, Option<String>)>,
}

pub fn window(directory: &str, arguments: &[String]) -> Result<(), String> {
    let pipeline = read_pipeline(directory)?;
    let mut prompt = Vec::new();
    let mut options = WindowOptions { count: 16, end: None, width: 64, keep: 8 };
    let (mut temperature, mut seed, mut format) = (0.0, 0, Format::Binary64);
    let (mut rules, mut ledger, mut check, mut list) = (RULES.to_owned(), None, false, None);
    let (mut show, mut show_frames, mut text, mut write_ledger) = (None, None, None, None);
    let count = |value: &str| value.parse::<u64>().map_err(|_| format!("`{value}` is no count"));
    let mut arguments = arguments.iter();
    while let Some(option) = arguments.next() {
        if option == "--check" {
            check = true;
            continue;
        }
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--prompt" => {
                prompt = encode(&pipeline, value)?;
                text = Some(value.clone());
            }
            "--ids" => prompt = parse_ids(value)?,
            "--generate" => options.count = count(value)?,
            "--window" => {
                let (width, keep) =
                    value.split_once(',').ok_or_else(|| format!("`{value}` is not W,K"))?;
                (options.width, options.keep) = (count(width)?, count(keep)?);
                if options.keep == 0 || options.keep >= options.width {
                    return Err("a window keeps fewer tokens than it has positions".to_owned());
                }
            }
            "--end" => {
                options.end = match value.as_str() {
                    "none" => None,
                    id => {
                        Some(TokenId::new(id.parse().map_err(|_| format!("`{id}` is no token"))?))
                    }
                }
            }
            "--temperature" => {
                temperature = value.parse().map_err(|_| format!("`{value}` is no temperature"))?;
            }
            "--seed" => seed = count(value)?,
            "--format" => format = Format::parse(value)?,
            "--policy" => rules.clone_from(value),
            "--ledger" => ledger = Some(value.clone()),
            "--list" => list = Some(value.clone()),
            "--show" => {
                let (columns, rows) =
                    value.split_once('x').ok_or_else(|| format!("`{value}` is no page"))?;
                let count = |text: &str| text.parse().map_err(|_| format!("`{text}` is no count"));
                show = Some(Shape { columns: count(columns)?, rows: count(rows)? });
            }
            "--show-frames" => show_frames = Some(value.clone()),
            "--write-ledger" => write_ledger = Some(value.clone()),
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    if prompt.is_empty() {
        return Err("no prompt: --prompt or --ids".to_owned());
    }
    let mut evidence = Ledger::new();
    for path in ledger.iter().flat_map(|paths| paths.split(',')) {
        let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        evidence.absorb(&Ledger::read(&text).map_err(|error| format!("{path}: {error}"))?);
    }
    let ledger = evidence;
    let rules = rules.parse().map_err(|error| format!("{error}"))?;
    if show.is_none() && show_frames.is_some() {
        return Err("--show-frames draws the pages of a run with --show".to_owned());
    }
    let show = show.map(|cells| (cells, show_frames, text));
    if show.is_some() && write_ledger.is_some() {
        return Err("--write-ledger writes the ledger of a run without --show".to_owned());
    }
    let settings = Settings {
        prompt,
        options,
        temperature,
        seed,
        rules,
        ledger,
        check,
        list,
        write_ledger,
        show,
    };
    with_model(directory, |model| match format {
        Format::Binary64 => run::<f64, 53, 11>(model, &pipeline, settings),
        Format::Binary32 => run::<f32, 24, 8>(model, &pipeline, settings),
    })
}

/// The run in `F`, binary`P`,`W` in the library.
fn run<F: Float, const P: usize, const W: usize>(
    model: &BitNetModel<'_>,
    pipeline: &Pipeline,
    settings: Settings,
) -> Result<(), String>
where
    Floating<P, W>: FixedExponential,
{
    let Settings {
        prompt,
        options,
        temperature,
        seed,
        mut rules,
        ledger,
        check,
        list,
        write_ledger,
        show,
    } = settings;
    let decode = |tokens: &[TokenId]| {
        pipeline.decode(tokens).map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
    };
    println!(
        "prompt: {} tokens {:?}, {:?}; a window of {} positions keeping {}",
        prompt.len(),
        prompt.iter().map(|id| id.index()).collect::<Vec<_>>(),
        decode(&prompt).map_err(|error| error.to_string())?,
        options.width,
        options.keep
    );
    let table_options = TableOptions { temperature, ..TableOptions::DEFAULT };
    let table = if temperature > 0.0 {
        Some(
            SamplingTable::exponential(table_options, LengthLimit::DEFAULT)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let native_drawing = match &table {
        Some(table) => Drawing::Drawn { table, seed },
        None => Drawing::Greatest,
    };
    let started = Instant::now();
    let pass = BitNetPass::<F>::new(model, table_options.logits);
    let native = window::natively(pass, &prompt, options, native_drawing)
        .map_err(|error| format!("the pass: {error}"))?;
    println!(
        "the pass in {}: {} tokens in {} steps and {} rolls, {:.1} s",
        F::NAME,
        native.tokens.len(),
        native.steps,
        native.rolls,
        started.elapsed().as_secs_f64()
    );
    println!("{:?}", decode(&native.tokens).map_err(|error| error.to_string())?);
    let started = Instant::now();
    let reach = table.as_ref().map_or(Reach::BEST, |table| Reach::of(table, table_options.logits));
    let hold = HoldOptions {
        classify: ClassifyOptions { reach, ..ClassifyOptions::DEFAULT },
        ..HoldOptions::DEFAULT
    };
    let weights = model_weights::<F, P, W>(model, hold).map_err(|error| error.to_string())?;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let drawn = match table {
        Some(table) => Some(
            DrawTable::new(table, table_options.logits, &weights)
                .map_err(|error| error.to_string())?
                .hold(HeldName::new("sampling"), library.store_mut(), DEFAULT_NODE_LIMIT)
                .map_err(|error| error.to_string())?,
        ),
        None => None,
    };
    let held = Held::new(HeldName::new("model"), weights);
    println!(
        "held the library's model in {:.1} s; {:.2} GB resident",
        started.elapsed().as_secs_f64(),
        Resident::read().map_or(0.0, |memory| memory.now.gigabytes())
    );
    let natives = Cell::new(0_u64);
    let mut evidence =
        EvidencePolicy::new(&ledger, Requirement::DEFAULT, |identity: &ComponentIdentity| {
            rules.stage(identity)
        });
    let mut seen = BTreeSet::new();
    let policy = |identity: &ComponentIdentity| {
        let (stage, why) = if LOOP.contains(&identity.name) {
            let stage = match identity.name {
                "generate_window_place"
                | "generate_window_next"
                | "model_bitnet_choose"
                | "model_bitnet_draw"
                | "display_text_append" => Stage::Reduce,
                _ => Stage::Descend,
            };
            (stage, "the loop's")
        } else if evidence.has_evidence(identity) {
            (Stage::Native, "on the ledger's evidence")
        } else {
            (evidence.stage(identity), "by the rules, without evidence")
        };
        if stage == Stage::Native {
            natives.set(natives.get() + 1);
        }
        if seen.insert(identity.name) {
            println!("{}: {stage:?}, {why}", identity.name);
        }
        stage
    };
    let drawing = match &drawn {
        Some(table) => Drawing::Drawn { table, seed },
        None => Drawing::Greatest,
    };
    let started = Instant::now();
    let mut last = Instant::now();
    let mut picked = 0;
    let progress = |progress| match progress {
        Progress::Stepped(steps) => {
            println!(
                "step {steps}: {:.1} s, {:.2} GB resident",
                last.elapsed().as_secs_f64(),
                Resident::read().map_or(0.0, |memory| memory.now.gigabytes())
            );
            last = Instant::now();
        }
        Progress::Picked(token) => {
            let expected = native.tokens.get(picked);
            let agrees = if expected == Some(&token) { "the pass's" } else { "NOT the pass's" };
            let text = decode(&[token]).unwrap_or_default();
            println!("token {picked}: {} {text:?}, {agrees}", token.index());
            picked += 1;
        }
    };
    if let Some((cells, frames, text)) = &show {
        let text = text.as_deref().ok_or("a run that shows its text needs --prompt")?;
        let request = shown::ShowRequest {
            cells: *cells,
            cycles: None,
            frames: frames.as_deref(),
            prompt: (text.as_bytes(), &prompt),
            native: &native.tokens,
        };
        let result = shown::shown::<BitNetGeneration<P, W>>(
            &mut library,
            (&held, pipeline),
            (options, drawing),
            &request,
            (policy, progress),
            || window::bitnet_held_table(&held, drawing),
        );
        if let Some(memory) = Resident::read() {
            println!("peak resident memory: {:.2} GB", memory.peak.gigabytes());
        }
        return result;
    }
    let mut written = Ledger::new();
    let run = window::staged_into_ledger::<BitNetGeneration<P, W>>(
        &mut library,
        &held,
        &prompt,
        (options, drawing),
        (policy, progress),
        &mut written,
    );
    if let Some(path) = &write_ledger {
        add_to_ledger(&written, path)?;
    }
    let mut run = run.map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    println!(
        "the run: {} tokens in {} steps, {seconds:.1} s, {:.1} s a step; {} applications native \
         on evidence",
        run.tokens.len(),
        run.steps,
        seconds / run.steps.max(1) as f64,
        natives.get()
    );
    println!("{:?}", decode(&run.tokens).map_err(|error| error.to_string())?);
    if (run.tokens.as_slice(), run.steps) != (native.tokens.as_slice(), native.steps) {
        return Err(format!(
            "the run generated {:?} in {} steps where the pass generated {:?} in {}",
            run.tokens, run.steps, native.tokens, native.steps
        ));
    }
    println!("the tokens and the steps are the pass's");
    report(&run.journal);
    if let Some(path) = &list {
        write_list(&run.journal, path)?;
    }
    if check {
        let table = window::bitnet_held_table(&held, drawing);
        let started = Instant::now();
        let (reduced, beta_steps) =
            window::check_reduced(&mut run.journal, &library, &table, Fuel::UNLIMITED)
                .map_err(|error| error.to_string())?;
        println!(
            "rebuilt {reduced} reduced applications from the journal and reduced each alone to its \
             result: {beta_steps} beta-steps, {:.1} s",
            started.elapsed().as_secs_f64()
        );
    }
    if let Some(memory) = Resident::read() {
        println!("peak resident memory: {:.2} GB", memory.peak.gigabytes());
    }
    Ok(())
}

/// What the journal holds: its size, and its applications by component and
/// stage.
fn report(journal: &Journal) {
    let size = journal.size();
    println!(
        "journal: {} entries, {} arguments, {} values of {} bytes",
        size.entries,
        size.arguments,
        size.values,
        size.value_bits / 8
    );
    let mut by: BTreeMap<(&str, &str), (u64, u64)> = BTreeMap::new();
    for index in 0..journal.len() {
        let entry = journal.entry(EntryIndex::new(index));
        let name = journal.component(entry.component).name;
        let stage = if entry.cost_in_run.is_some() { "reduced" } else { "native or descended" };
        let counted = by.entry((name, stage)).or_default();
        counted.0 += 1;
        counted.1 += entry.cost_in_run.map_or(0, |cost| cost.beta_steps);
    }
    for ((name, stage), (count, beta_steps)) in by {
        println!("  {name}, {stage}: {count} applications, {beta_steps} beta-steps");
    }
}

/// Adds `ledger` to the evidence in the file at `path`, made if it does not
/// exist.
fn add_to_ledger(ledger: &Ledger, path: &str) -> Result<(), String> {
    let failed = |error: &dyn std::fmt::Display| format!("{path}: {error}");
    let mut stored = if std::path::Path::new(path).exists() {
        let text = std::fs::read_to_string(path).map_err(|error| failed(&error))?;
        Ledger::read(&text).map_err(|error| failed(&error))?
    } else {
        Ledger::new()
    };
    stored.absorb(ledger);
    let mut text = Vec::new();
    stored.write(&mut text).map_err(|error| failed(&error))?;
    std::fs::write(path, text).map_err(|error| failed(&error))?;
    for (component, evidence) in ledger.components() {
        if evidence.agreements > 0 || evidence.disagreements > 0 {
            println!(
                "ledger: {} compared {} times at {} later positions, {} disagreeing",
                component.name,
                evidence.agreements + evidence.disagreements,
                evidence.later_positions(),
                evidence.disagreements
            );
        }
    }
    println!("the run's ledger added to {path}");
    Ok(())
}

/// Every entry of `journal`, one a line.
fn write_list(journal: &Journal, path: &str) -> Result<(), String> {
    use std::io::Write as _;
    let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
    let mut file = std::io::BufWriter::new(file);
    let failed = |error: std::io::Error| format!("{path}: {error}");
    writeln!(file, "entry\tcomponent\tbeta-steps").map_err(failed)?;
    for index in 0..journal.len() {
        let entry = journal.entry(EntryIndex::new(index));
        let cost = entry.cost_in_run.map_or("-".to_owned(), |cost| cost.beta_steps.to_string());
        writeln!(file, "{index}\t{}\t{cost}", journal.component(entry.component).name)
            .map_err(failed)?;
    }
    println!("listed {} entries in {path}", journal.len());
    Ok(())
}
