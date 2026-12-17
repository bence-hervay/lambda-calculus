//! `bitnet token`: one step of the model as terms. The model is made into the
//! library's `BitNet` ([`model_weights`]), its matrices, the classifier's
//! rows and the embedding held natively and entered a row at a time for
//! the application that reads it, and run through a staged run of the
//! library: the positions before the last natively, and the last as the
//! policy says, by default every application reduced and compared with
//! its native definition, and every product of a matrix and a vector, the
//! classifier and its first pass descended into, their rows and parts
//! reduced and compared; the lookup of the token's row of the embedding is
//! computed natively, and the run says why. Every position's final
//! normalised stream must be the pass's to the bit, and the token its
//! first greatest score.
//!
//! `--prompt TEXT` gives the prompt as text, made tokens by the model's
//! tokenizer, in place of `--ids`; a prompt of several tokens reduces its
//! last position, whose attention reads the cache the earlier ones left.
//! `--ledger FILE` adds the run's ledger to the evidence in the file, made
//! if it is not there, so that a later run computes natively only what
//! has been compared on every path.
//!
//! `--young OBJECTS` collects the young objects of the session's heap
//! alone in a window of that many between collections of the whole heap.
//! `--list FILE` writes every entry of the run's journal, one a line.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Instant;

use clap::Args;
use lambda_emulate::bitnet::library::{HoldOptions, model_weights};
use lambda_emulate::bitnet::{BitNetForward, BitNetModel, Float, StreamStage};
use lambda_emulate::evidence::Ledger;
use lambda_emulate::memory::Resident;
use lambda_emulate::model::{Position, TokenId};
use lambda_emulate::run::journal::{EntryIndex, Journal};
use lambda_emulate::run::{Both, ComponentPolicy};
use lambda_library::components::model::bitnet::components::Lookup;
use lambda_library::components::model::bitnet::{BfloatRows, BitNetForward as Step, Embedding};
use lambda_library::evaluation::{
    Component, ComponentIdentity, Evaluator, Held, HeldName, Policy, Stage, Staged,
};
use lambda_library::number::FixedExponential;
use lambda_library::{Encoding, Floating, StandardLibrary};
use lambda_reduce::{CollectionPolicy, CompactionPolicy, Fuel, MachineOptions, SessionOptions};
use lambda_syntax::graph::ByteLimit;
use lambda_term::TermStore;

use super::format::Format;
use super::reading::{encode, read_ids, read_pipeline, with_model};
use crate::failure::{Failure, check_failed, file_failed};
use crate::values::Ids;

/// The run's rules unless `--policy` says otherwise.
const RULES: &str = "compare,model_bitnet_ternary_apply=descend,model_bitnet_classify=descend,\
                     integer_matrix_apply_formed=descend,model_llama_embed=native";

/// The positions on either side of the token in the cut of the embedding
/// the lookup is reduced on.
const NEIGHBOURS: usize = 8;

/// Run a step of a `BitNet` as terms, every application reduced and compared
///
/// The model is made into the library's `BitNet`, its matrices, the
/// classifier's rows and the embedding held natively and entered a row at
/// a time for the application that reads it, and run through a staged run
/// of the library: the positions before the last natively, and the last as
/// the policy says, by default every application reduced and compared with
/// its native definition, and every product of a matrix and a vector, the
/// classifier and its first pass descended into, their rows and parts
/// reduced and compared; the lookup of the token's row of the embedding is
/// computed natively, and the run says why. Every position's final
/// normalised stream must be the pass's to the bit, and the token its
/// first greatest score. A prompt of several tokens reduces its last
/// position, whose attention reads the cache the earlier ones left.
#[derive(Args, Debug)]
#[command(after_help = "Needs: a BitNet's directory (docs/models.md).\n\
                        Example: lambda-emulate bitnet token models/bitnet-b1.58-2B-4T --ids 128000")]
pub struct Token {
    /// The model's directory
    directory: String,
    /// The prompt's ids, between commas
    #[arg(long, group = "given")]
    ids: Option<Ids>,
    /// A reference's case, whose `ids.txt` gives the prompt
    #[arg(long, group = "given")]
    case: Option<String>,
    /// The prompt, made tokens by the model's own tokenizer
    #[arg(long, group = "given")]
    prompt: Option<String>,
    /// Add the run's ledger to the evidence in this file, made if it is not
    /// there, so that a later run computes natively only what has been
    /// compared on every path
    #[arg(long)]
    ledger: Option<String>,
    /// The format the pass runs in
    #[arg(long, default_value_t = Format::Binary64)]
    format: Format,
    /// What each component is, `rest,name=rule,…`
    #[arg(long = "policy", default_value = RULES)]
    rules: String,
    /// Write every entry of the run's journal to this file, one a line
    #[arg(long)]
    list: Option<String>,
    /// Collect the young objects of the session's heap alone in a window
    /// of this many between collections of the whole heap
    #[arg(long)]
    young: Option<usize>,
}

impl Token {
    /// Runs the step and prints what it took.
    pub fn run(&self) -> Result<(), Failure> {
        let directory = self.directory.as_str();
        let ids = match (&self.ids, &self.case, &self.prompt) {
            (Some(ids), _, _) => ids.0.clone(),
            (None, Some(case), _) => read_ids(case)?.0,
            (None, None, Some(text)) => encode(&read_pipeline(directory)?, text)?,
            (None, None, None) => Vec::new(),
        };
        let (format, rules, list, young, ledger) =
            (self.format, self.rules.clone(), self.list.clone(), self.young, self.ledger.clone());
        if ids.is_empty() {
            return Err(Failure::from("no prompt: --ids or --case"));
        }
        let rules: ComponentPolicy = rules.parse().map_err(|error| format!("{error}"))?;
        let collection = young.map_or(CollectionPolicy::DEFAULT, |young_objects| {
            CollectionPolicy { young_objects, ..CollectionPolicy::DEFAULT }
        });
        println!(
            "prompt: {} tokens, {:?}",
            ids.len(),
            ids.iter().map(|id| id.index()).collect::<Vec<_>>()
        );
        let run =
            Run { ids: &ids, rules, collection, list: list.as_deref(), ledger: ledger.as_deref() };
        with_model(directory, |model| match format {
            Format::Binary64 => run.run::<f64, 53, 11>(model),
            Format::Binary32 => run.run::<f32, 24, 8>(model),
        })
    }
}

/// What a run is asked to do.
struct Run<'a> {
    ids: &'a [TokenId],
    rules: ComponentPolicy,
    collection: CollectionPolicy,
    list: Option<&'a str>,
    ledger: Option<&'a str>,
}

impl Run<'_> {
    fn run<F: Float, const P: usize, const W: usize>(
        self,
        model: &BitNetModel<'_>,
    ) -> Result<(), Failure>
    where
        Floating<P, W>: FixedExponential,
    {
        let Self { ids, mut rules, collection, list, ledger: ledger_path } = self;
        let started = Instant::now();
        let weights = model_weights::<F, P, W>(model, HoldOptions::DEFAULT)
            .map_err(|error| error.to_string())?;
        println!(
            "held the library's model in {:.1} s ({}, matrices, first pass and embedding held for \
             each application); {:.2} GB resident",
            started.elapsed().as_secs_f64(),
            F::NAME,
            Resident::read().map_or(0.0, |memory| memory.now.gigabytes())
        );
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let last = *ids.last().unwrap_or_else(|| unreachable!("ids were checked"));
        why_the_lookup_is_native(&mut library, weights.classifier().embedding.value(), last)?;
        let measuring = Rc::new(Cell::new(false));
        let policy = {
            let measuring = Rc::clone(&measuring);
            move |identity: &ComponentIdentity| {
                if measuring.get() { rules.stage(identity) } else { Stage::Native }
            }
        };
        let observers = Both { first: Journal::new(ByteLimit::DEFAULT), second: Ledger::new() };
        let session = SessionOptions {
            machine: MachineOptions { collection, ..MachineOptions::DEFAULT },
            compaction: CompactionPolicy::DEFAULT,
        };
        let mut staged = Staged::with_observer(&mut library, policy, observers, Fuel::UNLIMITED)
            .in_session(session);
        let mut step = Step::new(&weights);
        let mut pass = BitNetForward::<F>::new(model);
        let started = Instant::now();
        for (position, &token) in ids.iter().enumerate() {
            measuring.set(position + 1 == ids.len());
            if measuring.get() {
                println!(
                    "{position} positions natively in {:.1} s",
                    started.elapsed().as_secs_f64()
                );
            }
            let at = Position(u32::try_from(position).expect("a position within a u32"));
            staged.observer().first.set_position(at);
            staged.observer().second.set_position(at);
            let timer = Instant::now();
            let stepped = step
                .step_with(&mut staged, token)
                .map_err(|error| format!("at position {position}: {error}"))?;
            let seconds = timer.elapsed().as_secs_f64();
            let mut final_stream = Vec::new();
            let scores = pass
                .step_observed(token, |stage, stream| {
                    if stage == StreamStage::Final {
                        final_stream = stream.to_vec();
                    }
                })
                .map_err(|error| format!("the pass at position {position}: {error}"))?;
            let expected: Vec<u64> = final_stream
                .iter()
                .map(|x| Floating::<53, 11>::from_f64(x.to_f64()).convert::<P, W>().to_bits())
                .collect();
            let found: Vec<u64> = stepped.stream.iter().map(|x| x.to_bits()).collect();
            if found != expected {
                return Err(check_failed!(
                    "at position {position}: the stream differs from the pass's"
                ));
            }
            let greatest = (0..scores.len())
                .fold(0, |best, index| if scores[index] > scores[best] { index } else { best });
            if stepped.token.index() != greatest {
                return Err(check_failed!(
                    "at position {position}: token {} where the pass's greatest score is {greatest}",
                    stepped.token.index()
                ));
            }
            if measuring.get() {
                let metrics = *staged.session_metrics();
                let size = staged.session_size();
                println!(
                    "position {position}, token {token}: {} beta-steps in {seconds:.1} s, next token \
                     {}, the pass's first greatest score; the final stream the pass's to the bit",
                    metrics.beta_steps,
                    stepped.token.index()
                );
                println!(
                    "the session at the end: {} nodes, {} instructions, {} objects on the heap, {} \
                     roots",
                    size.nodes, size.instructions, size.heap_objects, size.root_entries
                );
            }
        }
        let Both { first: journal, second: ledger } = staged.into_observer();
        report(&journal, &ledger);
        if let Some(path) = list {
            let failed = |error: std::io::Error| format!("{path}: {error}");
            let mut writer = std::io::BufWriter::new(std::fs::File::create(path).map_err(failed)?);
            journal
                .write_list(&mut writer)
                .and_then(|()| std::io::Write::flush(&mut writer))
                .map_err(failed)?;
            println!("listed {} entries in {path}", journal.len());
        }
        if let Some(path) = ledger_path {
            let mut stored = if std::path::Path::new(path).exists() {
                let text = std::fs::read_to_string(path)
                    .map_err(|error| file_failed!("{path}: {error}"))?;
                Ledger::read(&text).map_err(|error| file_failed!("{path}: {error}"))?
            } else {
                Ledger::new()
            };
            stored.absorb(&ledger);
            let mut text = Vec::new();
            stored.write(&mut text).map_err(|error| format!("{path}: {error}"))?;
            std::fs::write(path, text).map_err(|error| file_failed!("{path}: {error}"))?;
            println!("the ledger added to {path}");
        }
        if let Some(memory) = Resident::read() {
            println!("peak resident memory: {:.2} GB", memory.peak.gigabytes());
        }
        Ok(())
    }
}

/// Says why the lookup of a row of the embedding is computed natively,
/// and reduces it once, compared, on a cut of the table around `token`.
fn why_the_lookup_is_native(
    library: &mut lambda_library::Library,
    embedding: &Embedding,
    token: TokenId,
) -> Result<(), Failure> {
    let token = token.index();
    let start = token.saturating_sub(NEIGHBOURS);
    let end = (token + NEIGHBOURS + 1).min(embedding.rows());
    let cut = Embedding::new((start..end).map(|row| embedding.row(row)))
        .map_err(|error| error.to_string())?;
    let mut store = TermStore::new();
    let timer = Instant::now();
    BfloatRows::encode(&cut, &mut store);
    let seconds = timer.elapsed().as_secs_f64();
    let scale = embedding.rows() as f64 / (end - start) as f64;
    let identity = ComponentIdentity::of::<Lookup>(library)
        .ok_or_else(|| format!("the library has no `{}`", Lookup::NAME))?;
    println!(
        "{} (the lookup of a token's row) is computed natively, by evidence: it is the Llama's \
         lookup, {identity}, reduced and compared over SmolLM2-135M's table of 28 million entries \
         at 19 positions and more with no disagreement. It is not reduced here because its term \
         enters the whole table, {} × {} = {:.2e} entries: about {:.1e} nodes, built in about \
         {:.0} s, as measured on a cut of {} rows ({:.0} nodes a row)",
        Lookup::NAME,
        embedding.rows(),
        embedding.columns(),
        (embedding.rows() * embedding.columns()) as f64,
        store.len() as f64 * scale,
        seconds * scale,
        end - start,
        store.len() as f64 / (end - start) as f64,
    );
    let held = Held::new(HeldName::new("embedding, rows around the token"), cut);
    let offset = (token - start) as u64;
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let mut staged = Staged::new(library, compare, Fuel::UNLIMITED);
    let row = staged.apply::<Lookup>((&held, &offset)).map_err(|error| error.to_string())?;
    if row != embedding.row(token) {
        return Err(Failure::check("the lookup on the cut is not the token's row"));
    }
    println!(
        "{} reduced and compared on a cut of the table, rows {start} to {} around token {token}: \
         the token's row, agreeing with the native lookup; the whole table was not entered",
        Lookup::NAME,
        end - 1
    );
    Ok(())
}

/// What a component's beta-steps are counted under in the report.
fn category(journal: &Journal, entry: EntryIndex) -> &'static str {
    let name = journal.component(journal.entry(entry).component).name;
    let mut parent = journal.entry(entry).parent;
    while let Some(above) = parent {
        if journal.component(journal.entry(above).component).name == "model_bitnet_classify" {
            return "classifier";
        }
        parent = journal.entry(above).parent;
    }
    match name {
        "integer_matrix_row_apply" | "float_dequantize" => "ternary maps",
        "float64_attention_head"
        | "float32_attention_head"
        | "model_bitnet_rotate_halves"
        | "model_bitnet_slice"
        | "append" => "attention",
        "float_rms_norm" | "float_quantize" => "norms and quantisation",
        "float_vector_add" | "float_squared_gated_unit" => "residuals and the squared gate",
        "model_bitnet_embed" | "model_llama_embed" => "embedding",
        _ => "other",
    }
}

/// The journal's size, the ledger's agreements and the beta-steps of the
/// run by part of the model.
fn report(journal: &Journal, ledger: &Ledger) {
    let size = journal.size();
    println!(
        "journal: {} entries, {} arguments, {} components, {} values in {} bytes{}",
        size.entries,
        size.arguments,
        size.components,
        size.values,
        size.value_bits.div_ceil(8),
        journal.failure().map_or_else(String::new, |failure| format!("; {failure}"))
    );
    let (mut applications, mut reduced, mut agreed, mut disagreed, mut native) = (0, 0, 0, 0, 0);
    for (component, evidence) in ledger.components() {
        applications += evidence.applications;
        reduced += evidence.reduced;
        agreed += evidence.agreements;
        disagreed += evidence.disagreements;
        native += evidence.native;
        if let Some((position, what)) = &evidence.first_disagreement {
            println!("{} disagreed first at {position:?}: {what}", component.name);
        }
    }
    println!(
        "ledger: {applications} applications, {reduced} reduced, {agreed} agreed with the native \
         definition, {disagreed} disagreed, {native} computed natively"
    );
    let mut split: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    let mut total = 0;
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        if let Some(cost) = journal.entry(entry).cost_in_run {
            let part = split.entry(category(journal, entry)).or_default();
            part.0 += cost.beta_steps;
            part.1 += 1;
            total += cost.beta_steps;
        }
    }
    for (part, (beta_steps, entries)) in &split {
        println!(
            "  {part}: {beta_steps} beta-steps ({:.1}%) in {entries} reduced applications",
            100.0 * *beta_steps as f64 / total.max(1) as f64
        );
    }
}
