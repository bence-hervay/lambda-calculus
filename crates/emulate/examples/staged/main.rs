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

mod show;
mod touched;

use std::io::Write;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use lambda_diagram::{Dimensions, Height, Width};
use lambda_emulate::evidence::{EvidencePolicy, Ledger, Requirement};
use lambda_emulate::float::{FloatComponentForward, FloatForward, HeldFloatModel, Mathematics};
use lambda_emulate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, decode_all, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::run::journal::{Checked, EntryIndex, HeldTable, Journal, Sources, Unpacker};
use lambda_emulate::run::timelapse::{TimelapseOptions, run_beta_steps, write_frames};
use lambda_emulate::run::window::{self, Drawing, IntegerPass, WindowOptions};
use lambda_emulate::run::{
    ComponentPolicy, IntegerChoice, Pass, RunOptions, RunTokenizer, Runner, hold_vocabulary,
};
use lambda_emulate::{Choice, Sampler, TokenId};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::Cycles;
use lambda_library::components::model::llama::components::{HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{
    LlamaGeneration, LlamaModel, ModelForward, ModelWeights, ProgramOptions, program,
};
use lambda_library::components::text::token::HeldVocabulary;
use lambda_library::components::text::token::{Entry, Vocabulary};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{ComponentIdentity, HeldName, Policy, Stage};
use lambda_library::number::Natural;
use lambda_library::{HeldTerm, Library, StandardLibrary};
use lambda_reduce::{Fuel, MachineOptions, Normalizer, ReadBackLimit};
use lambda_syntax::blc;
use lambda_term::NodeLimit;
use lambda_term::option::named_option;

/// The definition of the model a run computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Definition {
    /// The library's Llama on integers.
    Integer,
    /// The float pass on the library's binary32 components.
    Float,
}

named_option! {
    Definition: "pass" {
        Integer => "integer",
        Float => "float",
    }
}

/// What a run in a window is, by default: its loop, chosen or drawn,
/// descended into, the window's bookkeeping reduced as terms, the step and
/// the choice or the draw native.
const WINDOW_POLICY: &str = "native,model_llama_window=descend,model_llama_drawn=descend,\
                             model_llama_shown=descend,model_llama_drawn_shown=descend,\
                             generate_window_place=reduce,generate_window_next=reduce,\
                             display_text_append=reduce,display_interleaved_append=reduce";

/// What every product, the tokenizer and the choice are, by default.
const POLICY: &str = "native,model_llama_apply=compare,float_matrix_apply=compare,\
                      token_encode=compare,token_decode=compare,model_llama_choose=compare,\
                      sample_logits=compare";

/// What the run is asked for.
struct Request {
    checkpoint: String,
    tokenizer: String,
    prompt: String,
    tokens: usize,
    policy: ComponentPolicy,
    definition: Definition,
    temperature: f64,
    seed: u64,
    power: u32,
    ledger: Option<String>,
    journal: bool,
    touched: bool,
    chain_limit: Option<u64>,
    term_at: Option<u64>,
    write_term: Option<String>,
    write_chain: Option<String>,
    timelapse: Option<String>,
    timelapse_frames: u64,
    timelapse_size: (u32, u32),
    window: Option<(u64, u64)>,
    end: Option<TokenId>,
    write_program: Option<String>,
    show: Option<Shape>,
    show_frames: Option<String>,
    show_cycles: Option<Cycles>,
}

fn request(arguments: &[String]) -> Result<Request, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("CHECKPOINT TOKENIZER [--prompt TEXT] [--tokens N] [--pass PASS] \
                    [--policy POLICY] [--temperature T] [--seed S] [--power P] \
                    [--ledger FILE] [--journal check|touched] [--chain-limit NODES] \
                    [--term-at BETA-STEPS] [--write-term FILE] [--write-chain FILE] \
                    [--timelapse DIRECTORY [--timelapse-frames N] [--timelapse-size WxH]] \
                    [--window W,K] [--end TOKEN|none] [--write-program FILE] \
                    [--show COLUMNSxROWS [--show-frames DIRECTORY] [--show-cycles S]]"
            .to_owned());
    };
    let mut request = Request {
        checkpoint: checkpoint.clone(),
        tokenizer: tokenizer.clone(),
        prompt: "Once upon a time".to_owned(),
        tokens: 4,
        policy: POLICY.parse().map_err(|error| format!("{error}"))?,
        definition: Definition::Integer,
        temperature: 0.0,
        seed: 1,
        power: TableOptions::DEFAULT.power,
        ledger: None,
        journal: false,
        touched: false,
        chain_limit: None,
        term_at: None,
        write_term: None,
        write_chain: None,
        timelapse: None,
        timelapse_frames: 100,
        timelapse_size: (1280, 720),
        window: None,
        end: Some(BEGINNING),
        write_program: None,
        show: None,
        show_frames: None,
        show_cycles: None,
    };
    let mut policy_given = false;
    fn count<T: std::str::FromStr>(value: &str) -> Result<T, String> {
        value.parse().map_err(|_| format!("`{value}` is no count"))
    }
    for pair in options.chunks(2) {
        let [option, value] = pair else {
            return Err(format!("`{}` needs a value", pair[0]));
        };
        match option.as_str() {
            "--prompt" => request.prompt.clone_from(value),
            "--tokens" => request.tokens = count(value)?,
            "--pass" => request.definition = value.parse().map_err(|error| format!("{error}"))?,
            "--policy" => {
                request.policy = value.parse().map_err(|error| format!("{error}"))?;
                policy_given = true;
            }
            "--temperature" => {
                request.temperature =
                    value.parse().map_err(|_| format!("`{value}` is no temperature"))?;
            }
            "--seed" => request.seed = count(value)?,
            "--power" => request.power = count(value)?,
            "--ledger" => request.ledger = Some(value.clone()),
            "--journal" if value == "check" => request.journal = true,
            "--journal" if value == "touched" => request.touched = true,
            "--chain-limit" => request.chain_limit = Some(count(value)?),
            "--term-at" => request.term_at = Some(count(value)?),
            "--write-term" => request.write_term = Some(value.clone()),
            "--write-chain" => request.write_chain = Some(value.clone()),
            "--timelapse" => request.timelapse = Some(value.clone()),
            "--timelapse-frames" => request.timelapse_frames = count(value)?,
            "--timelapse-size" => {
                let (width, height) =
                    value.split_once('x').ok_or_else(|| format!("`{value}` is not WxH"))?;
                let pixels = |text: &str| text.parse().map_err(|_| format!("`{text}` is no size"));
                request.timelapse_size = (pixels(width)?, pixels(height)?);
            }
            "--window" => {
                let Some((width, keep)) = value.split_once(',') else {
                    return Err(format!("`{value}` is no window: W,K"));
                };
                request.window = Some((count(width)?, count(keep)?));
            }
            "--end" if value == "none" => request.end = None,
            "--end" => request.end = Some(TokenId::new(count(value)?)),
            "--write-program" => request.write_program = Some(value.clone()),
            "--show" => {
                let Some((columns, rows)) = value.split_once('x') else {
                    return Err(format!("`{value}` is no page: COLUMNSxROWS"));
                };
                request.show = Some(Shape { columns: count(columns)?, rows: count(rows)? });
            }
            "--show-frames" => request.show_frames = Some(value.clone()),
            "--show-cycles" => {
                let cycles = Cycles::new(count(value)?).map_err(|error| error.to_string())?;
                request.show_cycles = Some(cycles);
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    if request.window.is_some() && !policy_given {
        request.policy = WINDOW_POLICY.parse().map_err(|error| format!("{error}"))?;
    }
    Ok(request)
}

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

/// Rebuilds and reduces every application of `journal` no descent
/// encloses and every one the run reduced, checks each reduces to the
/// recorded result, states what they cost in the run's session, which
/// took `session` beta-steps, and alone, then writes the run as one term
/// if the request asks.
fn check_journal(
    request: &Request,
    mut journal: Journal,
    session: u64,
    library: &Library,
    held: &HeldTable<'_>,
) -> Result<(), String> {
    let size = journal.size();
    println!(
        "\nThe journal: {} entries, {} arguments, {} components, {} names, {} values in {} bytes.",
        size.entries,
        size.arguments,
        size.components,
        size.names,
        size.values,
        size.value_bits.div_ceil(8)
    );
    let started = Instant::now();
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let (mut reduced, mut in_run, mut alone) = (0, 0_u64, 0_u64);
    let (mut native, mut native_alone) = (0, 0_u64);
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        let recorded = *journal.entry(entry);
        if recorded.parent.is_some() && recorded.cost_in_run.is_none() {
            continue;
        }
        let checked = unpacker
            .check(&mut journal, library, held, entry, Fuel::UNLIMITED)
            .map_err(|error| format!("entry {index}: {error}"))?;
        let Checked::Agrees(cost) = checked else {
            return Err(format!("entry {index} ran out of unlimited fuel"));
        };
        if let Some(run) = recorded.cost_in_run {
            reduced += 1;
            in_run += run.beta_steps;
            alone += cost.beta_steps;
        } else {
            native += 1;
            native_alone += cost.beta_steps;
        }
    }
    println!(
        "Rebuilt and reduced {} applications in {:.1} s, every one to its recorded result. \
         The {reduced} the run reduced took {in_run} beta-steps in the run's session \
         ({session} in all), and take {alone} rebuilt each alone; the {native} it did not \
         take {native_alone} alone.",
        reduced + native,
        started.elapsed().as_secs_f64()
    );
    let sources = Sources { journal: &journal, library, held };
    let nodes = unpacker.chain_nodes(sources).map_err(|error| error.to_string())?;
    println!("The run as one term takes at least {nodes} nodes besides its constants.");
    let Some(limit) = request.chain_limit else { return Ok(()) };
    let limit = NodeLimit::nodes(limit);
    let started = Instant::now();
    let mut chain = unpacker.chain(sources, limit).map_err(|error| error.to_string())?;
    let built = chain.store.len();
    let mut normalizer = Normalizer::new(MachineOptions::DEFAULT);
    let reduction = normalizer
        .normalize(&mut chain.store, chain.term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
        .map_err(|error| error.to_string())?;
    let result =
        unpacker.chain_result(sources, &mut chain.store).map_err(|error| error.to_string())?;
    if reduction.outcome.finished() != Some(result) {
        return Err("the run's term reduces to something else than its results".to_owned());
    }
    let bindings = chain.bindings as u64;
    let taken = reduction.metrics.beta_steps;
    println!(
        "Built it in {built} nodes, {bindings} roots bound, and reduced it to the tuple of the \
         {} results in {taken} beta-steps ({:.1} s): {bindings} to bind its roots and {} \
         against the {in_run} the run took.",
        chain.applications.len(),
        started.elapsed().as_secs_f64(),
        taken.saturating_sub(bindings)
    );
    if taken != bindings + in_run {
        return Err("the run's term costs other than the run and its bindings".to_owned());
    }
    let Some(beta_steps) = request.term_at else { return Ok(()) };
    let chain = unpacker.chain_at(sources, limit, beta_steps).map_err(|error| error.to_string())?;
    // The length saturates: a tree can be longer than 2⁶⁴ bits.
    let bits = blc::encoded_length(&chain.store, chain.term);
    let written = if bits == u64::MAX { "2⁶⁴ or more".to_owned() } else { bits.to_string() };
    println!(
        "At beta-step {beta_steps} of the run, {} of its {} applications have their normal \
         forms; its term takes {} nodes, and {written} bits written out.",
        chain.finished,
        chain.applications.len(),
        chain.store.len()
    );
    if let Some(path) = &request.write_term {
        // Written out, the term is its tree, which the graph can be
        // exponentially smaller than.
        let limit = blc::BitLimit::DEFAULT;
        if bits > limit.get() {
            return Err(format!(
                "the term takes {bits} bits written out, more than the {} allowed",
                limit.get()
            ));
        }
        let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
        blc::write(&chain.store, chain.term, std::io::BufWriter::new(file))
            .map_err(|error| format!("{path}: {error}"))?;
        println!("Wrote it to {path} in binary lambda calculus.");
    }
    Ok(())
}

/// Draws the timelapse of the run into `directory`, a PNG file a frame, and
/// states what each frame took.
fn draw_timelapse(
    request: &Request,
    directory: &str,
    journal: &Journal,
    library: &Library,
    held: &HeldTable<'_>,
) -> Result<(), String> {
    let sources = Sources { journal, library, held };
    let total = run_beta_steps(journal);
    let (width, height) = request.timelapse_size;
    let options = TimelapseOptions {
        frames: request.timelapse_frames.max(2),
        frame: Dimensions::new(Width::new(width), Height::new(height)),
        limit: request.chain_limit.map_or(DEFAULT_NODE_LIMIT, NodeLimit::nodes),
    };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let started = Instant::now();
    let path = std::path::Path::new(directory);
    let costs = write_frames(&mut unpacker, sources, options, path, |index, cost| {
        println!(
            "frame {index}: beta-step {} of {total}, its shared form built in {} nodes, the \
             store {} nodes, {:.2} s; {:.2} GB resident",
            cost.beta_steps,
            cost.nodes,
            cost.store_nodes,
            cost.time.as_secs_f64(),
            resident_gigabytes()
        );
    })
    .map_err(|error| error.to_string())?;
    println!(
        "The timelapse: {} frames of {width}x{height} in {directory}, in {:.1} s, the run's \
         term measured once and drawn once.",
        costs.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The resident memory of the process now, in gigabytes.
fn resident_gigabytes() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kilobytes = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);
    kilobytes / 1024.0 / 1024.0
}

/// Writes the run's term at its start to `path` in packed binary lambda
/// calculus, reads it back and reduces it on the plain machine, and checks
/// it reaches the run's results in the run's beta-steps and one a binding.
fn write_chain(
    request: &Request,
    path: &str,
    journal: &Journal,
    library: &Library,
    held: &HeldTable<'_>,
) -> Result<(), String> {
    let sources = Sources { journal, library, held };
    let limit = request.chain_limit.map_or(DEFAULT_NODE_LIMIT, NodeLimit::nodes);
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let chain = unpacker.chain(sources, limit).map_err(|error| error.to_string())?;
    let in_run: u64 = chain
        .applications
        .iter()
        .map(|&entry| journal.entry(entry).cost_in_run.map_or(0, |cost| cost.beta_steps))
        .sum();
    // Written out, the term is its tree, which the graph can be
    // exponentially smaller than.
    let bits = blc::encoded_length(&chain.store, chain.term);
    let allowed = blc::BitLimit::DEFAULT.get() << 4;
    if bits > allowed {
        return Err(format!("the run's term takes {bits} bits, more than the {allowed} allowed"));
    }
    let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
    let mut writer = std::io::BufWriter::new(file);
    blc::write(&chain.store, chain.term, &mut writer)
        .map_err(|error| format!("{path}: {error}"))?;
    writer.flush().map_err(|error| format!("{path}: {error}"))?;
    println!(
        "The run as one term: {} applications, {} roots bound, {} nodes, {bits} bits; \
         written to {path} in {} bytes.",
        chain.applications.len(),
        chain.bindings,
        chain.store.len(),
        bits.div_ceil(8)
    );
    let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    let mut store = lambda_term::TermStore::new();
    let (term, _) = blc::decode_prefix(&blc::Bits::from_bytes(&bytes), &mut store)
        .map_err(|error| format!("{path}: {error:?}"))?;
    let started = Instant::now();
    let mut normalizer = Normalizer::new(MachineOptions::DEFAULT);
    let reduction = normalizer
        .normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
        .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let result = unpacker.chain_result(sources, &mut store).map_err(|error| error.to_string())?;
    if reduction.outcome.finished() != Some(result) {
        return Err("the term read back reduces to something else than the run's results".into());
    }
    let (taken, bindings) = (reduction.metrics.beta_steps, chain.bindings as u64);
    println!(
        "Read back and reduced on the plain machine to the run's results in {taken} beta-steps \
         ({bindings} to bind its roots and the {in_run} the run took) in {seconds:.1} s, at \
         most {} heap objects.",
        reduction.metrics.peak_heap_objects
    );
    // A session that collects its whole heap may give up a computation a
    // root entered later starts again; the one term keeps it.
    match taken.cmp(&(bindings + in_run)) {
        std::cmp::Ordering::Equal => {}
        std::cmp::Ordering::Less => println!(
            "The session's collections gave up computations it started again, {} beta-steps \
             the one term shares.",
            bindings + in_run - taken
        ),
        std::cmp::Ordering::Greater => {
            return Err("the term read back costs more than the run and its bindings".to_owned());
        }
    }
    Ok(())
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

/// Generates in a rolling window as `model_llama_window`, or as
/// `model_llama_drawn` with a sampling table, one application of the loop,
/// checks the tokens against the native pass rolled the same way and the
/// steps the run took against the steps it takes, states what the
/// journal holds and checks it if the request asks, and writes the model
/// as a program first if the request asks.
fn windowed(
    request: &Request,
    (width, keep): (u64, u64),
    (integer, weights, table): (&IntegerModel, ModelWeights, Option<&HeldSamplingTable>),
    (vocabulary, held_vocabulary): (&Rc<Vocabulary>, &HeldVocabulary),
    library: &mut Library,
) -> Result<(), String> {
    if request.definition != Definition::Integer {
        return Err("a window runs the integer pass alone".to_owned());
    }
    let weights = Rc::new(weights);
    let store = library.store_mut();
    let model = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), store);
    if let (Some(path), None) = (&request.write_program, request.show) {
        if table.is_some() {
            return Err("a program chooses the first greatest score".to_owned());
        }
        let options = ProgramOptions {
            count: request.tokens as u64,
            end: request.end,
            width,
            keep,
            begin: BEGINNING,
        };
        let made = program(library, &model, held_vocabulary, options)
            .map_err(|error| error.to_string())?;
        let linked = library.link(made.term());
        let bits = blc::encoded_length(library.store(), linked.term);
        let allowed = blc::BitLimit::DEFAULT.get() << 4;
        if bits > allowed {
            return Err(format!("the program takes {bits} bits, more than the {allowed} allowed"));
        }
        let file = std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?;
        let mut writer = std::io::BufWriter::new(file);
        blc::write_text(library.store(), linked.term, &mut writer)
            .map_err(|error| format!("{path}: {error}"))?;
        writer.flush().map_err(|error| format!("{path}: {error}"))?;
        println!(
            "The program, {} definitions bound once each, takes {bits} bits; written to {path} \
             as {bits} characters.",
            linked.bindings
        );
    }
    let text = request.prompt.as_bytes();
    let prompt = encode(vocabulary, text, EncodeOptions::PROMPT);
    let options = WindowOptions { count: request.tokens as u64, end: request.end, width, keep };
    let drawing = match table {
        None => Drawing::Greatest,
        Some(table) => Drawing::Drawn { table, seed: request.seed },
    };
    let started = Instant::now();
    let native =
        window::natively(IntegerPass::new(integer), &prompt, options, drawing.map(HeldTerm::value))
            .map_err(|error| error.to_string())?;
    let native_seconds = started.elapsed().as_secs_f64();
    if let Some(cells) = request.show {
        let frames = request.show_frames.as_deref();
        let program = request.write_program.as_deref();
        let cycles = request.show_cycles;
        let touched = request.touched;
        let show = show::ShowRequest { cells, cycles, prompt: text, frames, program, touched };
        let held = (&model, vocabulary);
        let policy = request.policy.clone();
        let run = (prompt.as_slice(), options, drawing);
        return show::shown(library, held, run, &show, policy, &native.tokens);
    }
    let started = Instant::now();
    let policy = request.policy.clone();
    let mut run = window::staged::<LlamaGeneration>(
        library,
        &model,
        &prompt,
        options,
        drawing,
        policy,
        |_| (),
    )
    .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let previous = prompt.last().copied();
    let decoded =
        decode_all(vocabulary, previous, &run.tokens).map_err(|error| error.to_string())?;
    println!("{}{}\n", request.prompt, String::from_utf8_lossy(&decoded));
    let rolls = native.rolls;
    let rolled = if rolls == 1 { "1 roll".to_owned() } else { format!("{rolls} rolls") };
    println!(
        "{} tokens in a window of {width} keeping {keep}, {rolled} and {} steps, \
         in {seconds:.1} s: {:.1} tokens a second; the native pass took {native_seconds:.1} s.",
        run.tokens.len(),
        run.steps,
        run.tokens.len() as f64 / seconds
    );
    if run.tokens != native.tokens {
        return Err("the staged tokens are not the native pass's".to_owned());
    }
    if run.steps != native.steps {
        return Err(format!("the run took {} steps, the native pass {}", run.steps, native.steps));
    }
    println!("The same tokens as the native pass, rolled the same way, in as many steps.");
    let size = run.journal.size();
    println!(
        "The journal: {} entries, {} arguments, {} values in {} bytes, {} bytes a step.",
        size.entries,
        size.arguments,
        size.values,
        size.value_bits.div_ceil(8),
        size.value_bits.div_ceil(8) / run.steps.max(1)
    );
    if request.journal {
        let held = window::held_table(&model, drawing);
        let started = Instant::now();
        let (last, cost) = window::check_last_step::<LlamaGeneration>(
            &mut run.journal,
            library,
            &held,
            Fuel::UNLIMITED,
        )
        .map_err(|error| error.to_string())?;
        println!(
            "The last step, entry {}, rebuilt from the journal and reduced alone as its term, \
             reaches its recorded result in {} beta-steps ({:.1} s).",
            last.index(),
            cost.beta_steps,
            started.elapsed().as_secs_f64()
        );
        let (reduced, alone) =
            window::check_reduced(&mut run.journal, library, &held, Fuel::UNLIMITED)
                .map_err(|error| error.to_string())?;
        println!("So do the {reduced} applications the run reduced, in {alone} beta-steps alone.");
    }
    std::io::stdout().flush().map_err(|error| error.to_string())
}
