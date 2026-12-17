//! `llama2c staged`: a llama2.c model run staged on the library's
//! components, applied one by one or as the loop of a rolling window,
//! with its journal checked, drawn and written as one term on request.
//! `--help` says what each option does.

mod journal;
mod request;
mod show;
mod timelapse;
mod touched;
mod windowed;

use std::io::Write;
use std::rc::Rc;
use std::time::{Duration, Instant};

use lambda_emulate::FloatModel;
use lambda_emulate::evidence::{EvidencePolicy, Ledger, Requirement};
use lambda_emulate::float::{FloatComponentForward, FloatForward, HeldFloatModel, Mathematics};
use lambda_emulate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::run::journal::{HeldTable, Journal};
use lambda_emulate::run::{
    ComponentPolicy, IntegerChoice, Pass, RunOptions, RunTokenizer, Runner, hold_vocabulary,
};
use lambda_emulate::{Choice, Sampler, TokenId};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::components::{HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{ModelForward, ModelWeights};
use lambda_library::components::text::token::{Entry, HeldVocabulary, Vocabulary};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{ComponentIdentity, HeldName, Policy, Stage};
use lambda_library::number::Natural;
use lambda_library::{Library, StandardLibrary};

use crate::failure::{Failure, file_failed};
use crate::files::stored_ledger;
use journal::{check_journal, write_chain};
use request::Definition;
pub use request::Staged;
use timelapse::draw_timelapse;
use windowed::windowed;

/// llama2.c's framing of a decoded token: after [`BEGINNING`], a text or
/// special token loses its leading space.
fn framed<'b>(
    vocabulary: &Vocabulary,
    previous: TokenId,
    token: TokenId,
    bytes: &'b [u8],
) -> &'b [u8] {
    match vocabulary.entry(token) {
        Some(Entry::Text { .. } | Entry::Special(_)) if previous == BEGINNING => {
            bytes.strip_prefix(b" ").unwrap_or(bytes)
        }
        _ => bytes,
    }
}

/// The policy's rules alone, or under the evidence of earlier runs.
enum Staging<'l, F> {
    /// The rules.
    Rules(ComponentPolicy),
    /// The evidence, and the rules for what has none.
    Evidence(EvidencePolicy<'l, F>),
}

impl<F: FnMut(&ComponentIdentity) -> Stage> Policy for Staging<'_, F> {
    fn stage(&mut self, component: &ComponentIdentity) -> Stage {
        match self {
            Self::Rules(rules) => rules.stage(component),
            Self::Evidence(evidence) => evidence.stage(component),
        }
    }
}

/// The tokens of a prompt as llama2.c frames them, the beginning token and
/// the library's encoding of a space and the text, the encoding an
/// application of the run.
fn prompt<Q: Policy, P: Pass>(
    runner: &mut Runner<'_, Q, P>,
    vocabulary: &Vocabulary,
    text: &[u8],
) -> Result<Vec<TokenId>, Failure> {
    let mut tokens = vec![BEGINNING];
    if !text.is_empty() {
        let spaced: Vec<u8> = b" ".iter().chain(text).copied().collect();
        tokens.extend(runner.encode(&spaced).map_err(|error| error.to_string())?);
    }
    if tokens != encode(vocabulary, text, EncodeOptions::PROMPT) {
        return Err(Failure::check("the staged prompt is not the native one"));
    }
    Ok(tokens)
}

/// Runs the prompt and `tokens` more through `runner`, checking each
/// position's scores with `check` and choosing the next token after the
/// prompt with `choose`, the text decoded into `text`: how many positions
/// it ran.
fn generate<Q: Policy, P: Pass>(
    runner: &mut Runner<'_, Q, P>,
    vocabulary: &Vocabulary,
    (prompt, tokens): (&[TokenId], usize),
    text: &mut Vec<u8>,
    mut check: impl FnMut(TokenId, &[P::Score]) -> Result<(), Failure>,
    mut choose: impl FnMut(&mut Runner<'_, Q, P>, &[P::Score]) -> Result<TokenId, Failure>,
) -> Result<usize, Failure> {
    let mut token = prompt[0];
    let positions = prompt.len() - 1 + tokens;
    for position in 0..positions {
        let started = Instant::now();
        let scores = runner.step(token).map_err(|error| format!("position {position}: {error}"))?;
        check(token, &scores).map_err(|failure| failure.at(&format!("position {position}")))?;
        let next = match prompt.get(position + 1) {
            Some(&forced) => forced,
            None => choose(runner, &scores)?,
        };
        if next == BEGINNING {
            return Ok(position + 1);
        }
        let decoded = runner.decode(&[next]).map_err(|error| error.to_string())?;
        text.extend_from_slice(framed(vocabulary, token, next, &decoded));
        eprintln!(
            "position {position}: token {next} after {:.2} s: {}",
            started.elapsed().as_secs_f64(),
            String::from_utf8_lossy(text)
        );
        token = next;
    }
    Ok(positions)
}

/// What a staged run reads and holds before its first step.
struct Held {
    model: FloatModel,
    integer: IntegerModel,
    weights: ModelWeights,
    vocabulary: Rc<Vocabulary>,
    library: Library,
    held_vocabulary: HeldVocabulary,
    table: Option<HeldSamplingTable>,
}

/// What a run of its steps leaves to report.
struct Steps {
    text: Vec<u8>,
    positions: usize,
    journal: Journal,
    ledger: Ledger,
    stored: Ledger,
    session: u64,
    taken: Duration,
}

fn run(request: &Staged) -> Result<(), Failure> {
    let Held { model, integer, weights, vocabulary, mut library, held_vocabulary, table } =
        read(request)?;
    if let Some(window) = request.window {
        let held = (&vocabulary, &held_vocabulary);
        return windowed(request, window, (&integer, weights, table.as_ref()), held, &mut library);
    }
    let held_float = HeldFloatModel::new(&model);
    let held = (&held_float, &held_vocabulary, table.as_ref());
    let steps = run_steps(request, (&model, &integer, &weights), &vocabulary, held, &mut library)?;
    report(request, steps, (&weights, &held_float, &held_vocabulary, table.as_ref()), &library)
}

/// Reads the model and its tokenizer and holds what every run needs.
fn read(request: &Staged) -> Result<Held, Failure> {
    let read = |path: &str| std::fs::read(path).map_err(|error| file_failed!("{path}: {error}"));
    let model = read_checkpoint(&read(&request.checkpoint)?)
        .map_err(|error| file_failed!("{}: {error}", request.checkpoint))?
        .model;
    let pieces = read_tokenizer(&read(&request.tokenizer)?, model.shape().vocabulary())
        .map_err(|error| format!("{}: {error}", request.tokenizer))?;
    let vocabulary = Rc::new(vocabulary(&pieces).map_err(|error| error.to_string())?);
    let integer = IntegerModel::quantise(&model, QuantiseOptions::STORIES_260K)
        .map_err(|error| error.to_string())?;
    let weights = integer.model_weights().map_err(|error| error.to_string())?;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let held_vocabulary = hold_vocabulary(
        &mut library,
        HeldName::new("vocabulary"),
        Rc::clone(&vocabulary),
        DEFAULT_NODE_LIMIT,
    )
    .map_err(|error| error.to_string())?;
    let drawn = request.temperature > 0.0;
    let table = if drawn {
        let options = TableOptions {
            temperature: request.temperature,
            logits: integer.options().logits.0,
            power: request.power,
        };
        let table = SamplingTable::exponential(options, LengthLimit::DEFAULT)
            .map_err(|error| error.to_string())?;
        let table =
            Sample::hold(HeldName::new("sampling"), table, library.store_mut(), DEFAULT_NODE_LIMIT)
                .map_err(|error| error.to_string())?;
        Some(table)
    } else {
        None
    };
    Ok(Held { model, integer, weights, vocabulary, library, held_vocabulary, table })
}

/// Runs the model's steps on the library's components, checking every
/// position against the native pass.
fn run_steps(
    request: &Staged,
    (model, integer, weights): (&FloatModel, &IntegerModel, &ModelWeights),
    vocabulary: &Vocabulary,
    (held_float, held_vocabulary, table): (
        &HeldFloatModel,
        &HeldVocabulary,
        Option<&HeldSamplingTable>,
    ),
    library: &mut Library,
) -> Result<Steps, Failure> {
    let drawn = table.is_some();
    let mut choice = match table {
        Some(table) => IntegerChoice::Drawn { table, state: Natural::from(request.seed) },
        None => IntegerChoice::Greatest,
    };
    let float_choice =
        if drawn { Choice::Temperature(request.temperature) } else { Choice::Greedy };
    let mut sampler = Sampler::new(float_choice, request.seed);
    let stored = match &request.ledger {
        Some(path) => stored_ledger(path)?,
        None => Ledger::new(),
    };
    let rules = request.policy();
    let policy = if request.ledger.is_some() {
        let mut rules = rules;
        let otherwise = move |component: &ComponentIdentity| rules.stage(component);
        Staging::Evidence(EvidencePolicy::new(&stored, Requirement::DEFAULT, otherwise))
    } else {
        Staging::Rules(rules)
    };
    let options = RunOptions::DEFAULT;
    let tokenizer = Some(RunTokenizer::Vocabulary(held_vocabulary));
    let text_bytes = request.prompt.as_bytes();
    let mut text = Vec::new();
    let started = Instant::now();
    let (positions, journal, ledger, session) = match request.definition {
        Definition::Integer => {
            let pass = ModelForward::new(weights);
            let mut runner = Runner::new(library, pass, tokenizer, policy, options);
            let prompt = prompt(&mut runner, vocabulary, text_bytes)?;
            let mut native = IntegerForward::new(integer);
            let positions = generate(
                &mut runner,
                vocabulary,
                (&prompt, request.tokens),
                &mut text,
                |token, logits| {
                    let expected = native.step(token).map_err(|error| error.to_string())?;
                    if logits == expected { Ok(()) } else { Err("the staged logits differ".into()) }
                },
                |runner, logits| {
                    Ok(runner.choose(logits, &mut choice).map_err(|error| error.to_string())?)
                },
            )?;
            let session = runner.session_metrics().beta_steps;
            let (journal, ledger) = runner.finish();
            (positions, journal, ledger, session)
        }
        Definition::Float => {
            let pass = FloatComponentForward::new(held_float);
            let mut runner = Runner::new(library, pass, tokenizer, policy, options);
            let prompt = prompt(&mut runner, vocabulary, text_bytes)?;
            let mut native = FloatForward::new_with(model, Mathematics::Defined);
            let positions = generate(
                &mut runner,
                vocabulary,
                (&prompt, request.tokens),
                &mut text,
                |token, scores| {
                    let expected = native.step(token).map_err(|error| error.to_string())?;
                    let same = scores.len() == expected.len()
                        && scores.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits());
                    if same { Ok(()) } else { Err("the staged scores differ".into()) }
                },
                |_, scores| Ok(sampler.choose(scores)),
            )?;
            let session = runner.session_metrics().beta_steps;
            let (journal, ledger) = runner.finish();
            (positions, journal, ledger, session)
        }
    };
    let taken = started.elapsed();
    Ok(Steps { text, positions, journal, ledger, stored, session, taken })
}

/// Prints the text, what the run took and its ledger, adds the ledger to
/// the stored one, and does what the request asks of the journal.
fn report(
    request: &Staged,
    steps: Steps,
    (weights, held_float, held_vocabulary, table): (
        &ModelWeights,
        &HeldFloatModel,
        &HeldVocabulary,
        Option<&HeldSamplingTable>,
    ),
    library: &Library,
) -> Result<(), Failure> {
    let Steps { text, positions, journal, ledger, mut stored, session, taken } = steps;
    println!("{}\n", String::from_utf8_lossy(&text));
    println!(
        "{positions} positions of the {} pass in {:.1} s; the library's store holds {} nodes\n",
        request.definition,
        taken.as_secs_f64(),
        library.store().len()
    );
    print!("{ledger}");
    if let Some(path) = &request.ledger {
        stored.absorb(&ledger);
        let file = std::fs::File::create(path).map_err(|error| file_failed!("{path}: {error}"))?;
        stored
            .write(std::io::BufWriter::new(file))
            .map_err(|error| file_failed!("{path}: {error}"))?;
        println!("\nThe evidence of this run and those before is in {path}.");
    }
    if request.checks_journal() || request.write_chain.is_some() || request.timelapse.is_some() {
        let mut held = match request.definition {
            Definition::Integer => HeldTable::llama(weights),
            Definition::Float => HeldTable::float_llama(held_float),
        };
        held.vocabulary(held_vocabulary, DEFAULT_NODE_LIMIT);
        if let Some(table) = table {
            held.sampling(table, DEFAULT_NODE_LIMIT);
        }
        if let Some(path) = &request.write_chain {
            write_chain(request, path, &journal, library, &held)?;
        }
        if let Some(directory) = &request.timelapse {
            draw_timelapse(request, directory, &journal, library, &held)?;
        }
        if request.checks_journal() {
            check_journal(request, journal, session, library, &held)?;
        }
    }
    std::io::stdout().flush().map_err(|error| file_failed!("standard output: {error}"))
}

impl Staged {
    /// Runs the model staged as the options say.
    pub fn run(&self) -> Result<(), Failure> {
        run(self)
    }
}
