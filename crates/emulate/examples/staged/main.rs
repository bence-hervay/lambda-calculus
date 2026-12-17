//! Runs a llama2.c model staged on the library: every operation of the
//! model's integer or float definition a component application, the
//! prompt encoded and every token decoded by the library's tokenizer, and
//! the integer pass's next token chosen by the library's components,
//! each application computed natively, reduced as its term, or both and
//! compared, as the policy says. Prints the text as it goes, then the
//! ledger of every component.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example staged -- \
//!     stories260K.bin tok512.bin --prompt "Once upon a time" --tokens 2 --pass float
//! ```
//!
//! `--pass` is `integer` (the default), the library's Llama at
//! stories260K's widths, or `float`, the float pass on the library's
//! binary32 components with the library's exponential. `--policy` is
//! `rest,name=rule,…`, a rule for every component not named and one for
//! each named, a rule `native`, `reduce`, `compare`, `descend` or
//! `sample:N`; by default every product of a matrix with a vector, the
//! tokenizer's two components and the integer pass's choice are compared
//! and the rest is native. Every position's scores are also computed by
//! the plain native pass and must be the same, bit for bit. The integer
//! pass chooses the first greatest logit, or with `--temperature T` and
//! `--seed S` a token drawn by the library's sampler, its table of weights
//! made with `--power P` bits (15 by default). The float pass chooses
//! natively: the library has no component that chooses from binary32
//! scores.
//!
//! `--ledger FILE` reads the evidence of earlier runs from FILE, if it
//! exists: every component that has agreed at a position after the first
//! and never disagreed is computed natively, and every other one the
//! policy would compute natively is compared instead; the run's ledger is
//! added to it and written back.
//!
//! `--journal check` then rebuilds from the run's journal every
//! application no descent encloses and every one the run reduced, reduces
//! each on its own and checks it reaches the recorded result; it states
//! what the run's reductions took in the run's session and what they take
//! each alone, and how many nodes the whole run takes as one term, the
//! program the session ran. `--chain-limit NODES` builds that term if it
//! takes no more and reduces it, checking it takes what the run did and
//! one beta-step a binding; `--term-at BETA-STEPS` builds the run's term
//! at that beta-step of the run, and `--write-term FILE` writes it in
//! binary lambda calculus if it takes no more than 2²⁹ bits.
//!
//! `--journal touched`, with `--show` and `--show-cycles`, reduces every
//! application the run reduced twice in a row, in a session made from the
//! run's term, and states which touched the session: forced something of
//! it that the applications after them found forced, so that the second
//! time took fewer beta-steps; and, at evenly spaced beta-steps of the
//! run, the touched applications before it and the one under way.
//!
//! `--timelapse DIRECTORY` draws the run's term, rebuilt from the
//! journal, at `--timelapse-frames N` (100 by default) evenly spaced
//! beta-steps of the run, from its start to its results, each into a PNG
//! frame of `--timelapse-size WxH` (1280x720 by default) at the one scale
//! of the largest, cut into bands, as the machine reaches it; it states
//! what each frame took: the nodes of its shared form, those of the store,
//! the time and the resident memory.
//!
//! `--write-chain FILE` writes the run's term at its start, the program
//! the session ran, in packed binary lambda calculus, then reads the file
//! back and reduces it on the plain machine, checking it reaches the
//! run's results in the run's beta-steps and one a binding. With one token
//! from the beginning, every application reduced and products descended
//! into, it holds the whole forward pass and the choice of the token:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example staged -- \
//!     stories260K.bin tok512.bin --prompt "" --tokens 1 \
//!     --policy reduce,model_llama_apply=descend,token_decode=native --write-chain chain.blc
//! ```
//!
//! `--window W,K` generates in a rolling window of `W` positions that
//! keeps `K` tokens when it rolls, as `model_llama_window`, one
//! application of the integer pass's whole loop: by default its window is
//! reduced as terms and the model's step and choice are native. With
//! `--temperature T` and `--seed S` every token is drawn by the library's
//! sampler instead, as `model_llama_drawn`, the generator carried across
//! the rolls. It stops after `--tokens` tokens or before `--end TOKEN`,
//! the beginning token by default, or `none`. The tokens must be those of
//! the native pass rolled and drawn the same way, and the run takes the
//! steps it does. The run keeps a journal, in which every step adds one
//! entry of the model's log; `--journal check` rebuilds from it the last
//! step and every application the run reduced, and reduces each alone to
//! its recorded result.
//! `--write-program FILE` writes, first, the model with the same options
//! as a program in binary lambda calculus, as the characters `0` and `1`,
//! that reads its prompt and writes its continuation as bytes:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example staged -- \
//!     stories260K.bin tok512.bin --window 64,32 --tokens 256 \
//!     --write-program stories260K-program.blc
//! printf 'Once upon a time' | lambda run --file stories260K-program.blc
//! ```
//!
//! `--show COLUMNSxROWS` runs the loop that shows its text instead,
//! `model_llama_shown` or `model_llama_drawn_shown`, on a page of that
//! many cells of unscii-8's printable characters in the default
//! terminal's pixels, from the page that shows the prompt: every token
//! decoded and appended to the page, the append reduced as its term by
//! default, and the page scrolled when it is full. The last page must be
//! the native page of the same text; what every token's append took is
//! stated. `--show-frames DIRECTORY` writes those numbers to
//! `appends.tsv` there and draws the prompt's page and the page after
//! every token, made from the journal, averaged in boxes of an eighth of
//! a cell, into `frame-NNNN.png`, and the last at full resolution, whole
//! and its top left ninth, into `last-full.png` and `last-crop.png`.
//! `--show-cycles S` shows the text on an interleaved display of `S`
//! cycles a pixel instead, its append reduced as its term by default: the
//! page after every token, made from the journal, must show the native
//! display of the same text, the same term; `--show-frames` draws each in
//! blocks of a pixel, and then makes the run's term once each append is
//! reduced, checks that it holds the display whole and writes where, in
//! its diagram, the display's grid begins (`displays.tsv`).
//! `--write-program FILE` with `--show` makes the program that shows the
//! same text on the same page, whose normal form is the last page, writes
//! it and reads it back if binary lambda calculus writes it in no more
//! than 2³³ bits (the terminal's shared pixels are written once a use, so
//! a page of any size takes more), applies it to the prompt and reduces it
//! on the plain machine, checking it reaches the run's last page, which it
//! draws into `program-page.png`. With every component reduced, the whole
//! generation is terms twice over, applied by applied and as one term:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example staged -- \
//!     stories260K.bin tok512.bin --window 64,8 --tokens 48 --show 24x6 --show-frames frames \
//!     --policy reduce,model_llama_shown=descend --write-program stories260K-shown.blc
//! ```

mod journal;
mod request;
mod show;
mod timelapse;
mod touched;
mod windowed;

use std::io::Write;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use lambda_emulate::evidence::{EvidencePolicy, Ledger, Requirement};
use lambda_emulate::float::{FloatComponentForward, FloatForward, HeldFloatModel, Mathematics};
use lambda_emulate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::run::journal::HeldTable;
use lambda_emulate::run::{
    ComponentPolicy, IntegerChoice, Pass, RunOptions, RunTokenizer, Runner, hold_vocabulary,
};
use lambda_emulate::{Choice, Sampler, TokenId};
use lambda_library::StandardLibrary;
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::model::llama::ModelForward;
use lambda_library::components::model::llama::components::Sample;
use lambda_library::components::text::token::{Entry, Vocabulary};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{ComponentIdentity, HeldName, Policy, Stage};
use lambda_library::number::Natural;

use journal::{check_journal, write_chain};
use request::{Definition, Request, request};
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
) -> Result<Vec<TokenId>, String> {
    let mut tokens = vec![BEGINNING];
    if !text.is_empty() {
        let spaced: Vec<u8> = b" ".iter().chain(text).copied().collect();
        tokens.extend(runner.encode(&spaced).map_err(|error| error.to_string())?);
    }
    if tokens != encode(vocabulary, text, EncodeOptions::PROMPT) {
        return Err("the staged prompt is not the native one".to_owned());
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
    mut check: impl FnMut(TokenId, &[P::Score]) -> Result<(), String>,
    mut choose: impl FnMut(&mut Runner<'_, Q, P>, &[P::Score]) -> Result<TokenId, String>,
) -> Result<usize, String> {
    let mut token = prompt[0];
    let positions = prompt.len() - 1 + tokens;
    for position in 0..positions {
        let started = Instant::now();
        let scores = runner.step(token).map_err(|error| format!("position {position}: {error}"))?;
        check(token, &scores).map_err(|error| format!("position {position}: {error}"))?;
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

fn run(request: &Request) -> Result<(), String> {
    let read = |path: &str| std::fs::read(path).map_err(|error| format!("{path}: {error}"));
    let model = read_checkpoint(&read(&request.checkpoint)?)
        .map_err(|error| format!("{}: {error}", request.checkpoint))?
        .model;
    let pieces = read_tokenizer(&read(&request.tokenizer)?, model.shape().vocabulary())
        .map_err(|error| format!("{}: {error}", request.tokenizer))?;
    let vocabulary = Rc::new(vocabulary(&pieces).map_err(|error| error.to_string())?);
    let integer = IntegerModel::quantise(&model, QuantiseOptions::STORIES_260K)
        .map_err(|error| error.to_string())?;
    let weights = integer.model_weights().map_err(|error| error.to_string())?;
    let held_float = HeldFloatModel::new(&model);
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
    if let Some(window) = request.window {
        let held = (&vocabulary, &held_vocabulary);
        return windowed(request, window, (&integer, weights, table.as_ref()), held, &mut library);
    }
    let mut choice = match &table {
        Some(table) => IntegerChoice::Drawn { table, state: Natural::from(request.seed) },
        None => IntegerChoice::Greatest,
    };
    let float_choice =
        if drawn { Choice::Temperature(request.temperature) } else { Choice::Greedy };
    let mut sampler = Sampler::new(float_choice, request.seed);
    let mut stored = match &request.ledger {
        Some(path) if std::path::Path::new(path).exists() => {
            let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
            Ledger::read(&text).map_err(|error| format!("{path}: {error}"))?
        }
        Some(_) | None => Ledger::new(),
    };
    let rules = request.policy.clone();
    let policy = if request.ledger.is_some() {
        let mut rules = rules;
        let otherwise = move |component: &ComponentIdentity| rules.stage(component);
        Staging::Evidence(EvidencePolicy::new(&stored, Requirement::DEFAULT, otherwise))
    } else {
        Staging::Rules(rules)
    };
    let options = RunOptions::DEFAULT;
    let tokenizer = Some(RunTokenizer::Vocabulary(&held_vocabulary));
    let text_bytes = request.prompt.as_bytes();
    let mut text = Vec::new();
    let started = Instant::now();
    let (positions, journal, ledger, session) = match request.definition {
        Definition::Integer => {
            let pass = ModelForward::new(&weights);
            let mut runner = Runner::new(&mut library, pass, tokenizer, policy, options);
            let prompt = prompt(&mut runner, &vocabulary, text_bytes)?;
            let mut native = IntegerForward::new(&integer);
            let positions = generate(
                &mut runner,
                &vocabulary,
                (&prompt, request.tokens),
                &mut text,
                |token, logits| {
                    let expected = native.step(token).map_err(|error| error.to_string())?;
                    if logits == expected { Ok(()) } else { Err("the staged logits differ".into()) }
                },
                |runner, logits| {
                    runner.choose(logits, &mut choice).map_err(|error| error.to_string())
                },
            )?;
            let session = runner.session_metrics().beta_steps;
            let (journal, ledger) = runner.finish();
            (positions, journal, ledger, session)
        }
        Definition::Float => {
            let pass = FloatComponentForward::new(&held_float);
            let mut runner = Runner::new(&mut library, pass, tokenizer, policy, options);
            let prompt = prompt(&mut runner, &vocabulary, text_bytes)?;
            let mut native = FloatForward::new_with(&model, Mathematics::Defined);
            let positions = generate(
                &mut runner,
                &vocabulary,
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
    println!("{}\n", String::from_utf8_lossy(&text));
    println!(
        "{positions} positions of the {} pass in {:.1} s; the library's store holds {} nodes\n",
        request.definition,
        started.elapsed().as_secs_f64(),
        library.store().len()
    );
    print!("{ledger}");
    if let Some(path) = &request.ledger {
        stored.absorb(&ledger);
        let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
        stored.write(std::io::BufWriter::new(file)).map_err(|error| format!("{path}: {error}"))?;
        println!("\nThe evidence of this run and those before is in {path}.");
    }
    if request.journal || request.write_chain.is_some() || request.timelapse.is_some() {
        let mut held = match request.definition {
            Definition::Integer => HeldTable::llama(&weights),
            Definition::Float => HeldTable::float_llama(&held_float),
        };
        held.vocabulary(&held_vocabulary, DEFAULT_NODE_LIMIT);
        if let Some(table) = &table {
            held.sampling(table, DEFAULT_NODE_LIMIT);
        }
        if let Some(path) = &request.write_chain {
            write_chain(request, path, &journal, &library, &held)?;
        }
        if let Some(directory) = &request.timelapse {
            draw_timelapse(request, directory, &journal, &library, &held)?;
        }
        if request.journal {
            check_journal(request, journal, session, &library, &held)?;
        }
    }
    std::io::stdout().flush().map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match request(&arguments).and_then(|request| run(&request)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("staged: {message}");
            ExitCode::FAILURE
        }
    }
}
