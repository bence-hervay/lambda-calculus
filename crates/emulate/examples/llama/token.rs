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

use lambda_emulate::evidence::{Ledger, Requirement};
use lambda_emulate::float::argmax;
use lambda_emulate::huggingface::pipeline;
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::integer::{IntegerForward, IntegerModel};
use lambda_emulate::run::journal::{
    Argument, Entry, EntryIndex, HeldTable, Journal, Sources, Unpacker,
};
use lambda_emulate::run::{ComponentPolicy, IntegerChoice, RunOptions, Runner};
use lambda_emulate::{FloatForward, TokenId};
use lambda_library::components::model::llama::ModelForward;
use lambda_library::evaluation::{ComponentIdentity, Policy, Stage};
use lambda_library::{Integer, Library, StandardLibrary};
use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_syntax::blc;
use lambda_term::{TermDigest, TermStore, term_digest};

use crate::reading::{parse_ids, read_file, read_model};
use crate::widths::Configuration;

pub fn token(directory: &str, options: &[String]) -> Result<(), String> {
    let mut ids = Vec::new();
    let mut configuration: Configuration = "smollm2-135m".parse()?;
    let mut rules = "compare,model_llama_apply=descend".to_owned();
    let mut list = None;
    let mut prompt = None;
    let mut generate = 0;
    let mut young = None;
    let mut suggested = None;
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut natives = vec!["model_llama_embed".to_owned()];
    let mut ledger_path = None;
    let mut float = false;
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
            "--policy" => rules.clone_from(value),
            "--native" => {
                natives =
                    value.split(',').filter(|name| !name.is_empty()).map(str::to_owned).collect();
            }
            "--ledger" => ledger_path = Some(value.clone()),
            "--list" => list = Some(value.clone()),
            "--young" => young = Some(value.parse().map_err(|_| format!("`{value}` is no count"))?),
            "--write-suggested" => suggested = Some(value.clone()),
            "--write-entry" => {
                let (entry, path) =
                    value.split_once('=').ok_or_else(|| format!("`{value}` is not N=FILE"))?;
                let entry = entry.parse().map_err(|_| format!("`{entry}` is no entry"))?;
                entries.push((entry, path.to_owned()));
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    let mut rules: ComponentPolicy = rules.parse().map_err(|error| format!("{error}"))?;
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
