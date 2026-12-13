//! Runs a llama2.c model staged: every step a component application,
//! the prompt encoded and every token decoded by the library's tokenizer
//! as terms, and the products of matrices and vectors of the model's
//! integer or float definition reduced as the library's terms and compared
//! with the native pass; the other steps run natively until they have
//! terms. Prints the text as it goes, then the report of every kind of
//! step and the cost of every shape of product.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example staged -- \
//!     stories260K.bin tok512.bin --prompt "Once upon a time" --tokens 2 --pass float
//! ```
//!
//! `--pass` is `integer` (the default) or `float`; the float pass takes
//! its exponential from `--mathematics`, by default `defined`, the
//! library's, which has a term. `--reduce` names the
//! kinds of step that follow `--policy` (by default the products of the
//! weights, the tokenizer's two kinds and the choice of the integer
//! pass's next token, under `compare`); every other
//! kind runs natively. A policy is `compare`, `lambda`, `native` or
//! `sample:N`. Every position's scores are also computed by the plain
//! native pass and must be the same, bit for bit. The integer pass
//! chooses the next token as a step with a term (`sample`): the first
//! greatest logit, or with `--temperature T` and `--seed S` a token drawn
//! by the library's sampler, its table of weights made with
//! `--power P` bits (15 by default). The float pass chooses natively
//! (`float-sample`).
//!
//! `--journal check` then unpacks every step of the run's journal, the
//! natively computed ones included, reduces it on its own and checks it
//! reaches the recorded result at the recorded cost; it reports how many
//! nodes the whole run takes as one term. `--chain-limit NODES` builds that
//! term if it takes no more and reduces it to the results of all the
//! steps; `--term-at BETA-STEPS` builds the run's term at that beta-step,
//! and `--write-term FILE` writes it in binary lambda calculus if it
//! takes no more than 2²⁹ bits.

use std::io::Write;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use lambda_emulate::float::{FloatForward, Mathematics};
use lambda_emulate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use lambda_emulate::journal::{EntryIndex, Journal, Reached, Unpacker, WeightSource};
use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::staged::{
    FloatTermSteps, IntegerTermSteps, Policies, Policy, RunOptions, Runner, SampleSteps, Sampling,
    Step, TokenSteps,
};
use lambda_emulate::{Choice, Sampler};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::{Library, StandardLibrary};
use lambda_reduce::{Fuel, ReadBackLimit};
use lambda_syntax::blc;
use lambda_term::NodeLimit;
use lambda_term::option::named_option;

/// The definition of the model a run computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pass {
    /// The integer definition, its products reduced as
    /// `integer_matrix_apply`.
    Integer,
    /// The float definition, its products reduced as `float_matrix_apply`.
    Float,
}

named_option! {
    Pass: "pass" {
        Integer => "integer",
        Float => "float",
    }
}

/// What the run is asked for.
struct Request {
    checkpoint: String,
    tokenizer: String,
    prompt: String,
    tokens: usize,
    reduce: Vec<Step>,
    policy: Policy,
    pass: Pass,
    mathematics: Mathematics,
    temperature: f64,
    seed: u64,
    power: u32,
    journal: bool,
    chain_limit: Option<usize>,
    term_at: Option<u64>,
    write_term: Option<String>,
}

fn request(arguments: &[String]) -> Result<Request, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("CHECKPOINT TOKENIZER [--prompt TEXT] [--tokens N] [--pass PASS] \
                    [--mathematics M] [--reduce STEP,STEP] [--policy POLICY] \
                    [--temperature T] [--seed S] [--power P] [--journal check] \
                    [--chain-limit NODES] [--term-at BETA-STEPS] [--write-term FILE]"
            .to_owned());
    };
    let mut request = Request {
        checkpoint: checkpoint.clone(),
        tokenizer: tokenizer.clone(),
        prompt: "Once upon a time".to_owned(),
        tokens: 4,
        reduce: vec![
            Step::TokenEncode,
            Step::WeightProduct,
            Step::FloatWeightProduct,
            Step::Sample,
            Step::TokenDecode,
        ],
        policy: Policy::Compare,
        pass: Pass::Integer,
        mathematics: Mathematics::Defined,
        temperature: 0.0,
        seed: 1,
        power: TableOptions::DEFAULT.power,
        journal: false,
        chain_limit: None,
        term_at: None,
        write_term: None,
    };
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--prompt" => request.prompt.clone_from(value),
            "--tokens" => {
                request.tokens = value.parse().map_err(|_| format!("`{value}` is no count"))?;
            }
            "--reduce" => {
                request.reduce = value
                    .split(',')
                    .map(|name| name.parse().map_err(|error| format!("{error}")))
                    .collect::<Result<_, String>>()?;
            }
            "--pass" => request.pass = value.parse().map_err(|error| format!("{error}"))?,
            "--mathematics" => {
                request.mathematics = value.parse().map_err(|error| format!("{error}"))?;
            }
            "--policy" => request.policy = value.parse().map_err(|error| format!("{error}"))?,
            "--temperature" => {
                request.temperature =
                    value.parse().map_err(|_| format!("`{value}` is no temperature"))?;
            }
            "--seed" => {
                request.seed = value.parse().map_err(|_| format!("`{value}` is no seed"))?;
            }
            "--power" => {
                request.power = value.parse().map_err(|_| format!("`{value}` is no power"))?;
            }
            "--journal" if value == "check" => request.journal = true,
            "--chain-limit" => {
                request.chain_limit =
                    Some(value.parse().map_err(|_| format!("`{value}` is no count"))?);
            }
            "--term-at" => {
                request.term_at =
                    Some(value.parse().map_err(|_| format!("`{value}` is no count"))?);
            }
            "--write-term" => request.write_term = Some(value.clone()),
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    Ok(request)
}

/// The two passes of the run's definition: one staged, one plain.
enum Passes<'model> {
    Integer { staged: Box<IntegerForward<'model>>, native: Box<IntegerForward<'model>> },
    Float { staged: Box<FloatForward<'model>>, native: Box<FloatForward<'model>> },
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
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let policies =
        request.reduce.iter().fold(Policies::uniform(Policy::Native), |policies, &step| {
            policies.with(step, request.policy)
        });
    let mut runner = Runner::new(RunOptions { policies, ..RunOptions::DEFAULT });
    let tokenizer =
        TokenSteps::new(&vocabulary, library.store_mut(), &components, DEFAULT_NODE_LIMIT)
            .map_err(|error| error.to_string())?;
    let mut passes = match request.pass {
        Pass::Integer => Passes::Integer {
            staged: Box::new(IntegerForward::new(&integer)),
            native: Box::new(IntegerForward::new(&integer)),
        },
        Pass::Float => Passes::Float {
            staged: Box::new(FloatForward::new_with(&model, request.mathematics)),
            native: Box::new(FloatForward::new_with(&model, request.mathematics)),
        },
    };
    let sampling = if request.temperature > 0.0 {
        let options = TableOptions {
            temperature: request.temperature,
            logits: integer.options().logits.0,
            power: request.power,
        };
        Sampling::Drawn(
            SamplingTable::exponential(options, LengthLimit::DEFAULT)
                .map_err(|error| error.to_string())?,
        )
    } else {
        Sampling::Greatest
    };
    let mut integer_sampler =
        SampleSteps::new(sampling, request.seed, &components, DEFAULT_NODE_LIMIT)
            .map_err(|error| error.to_string())?;
    let choice = if request.temperature > 0.0 {
        Choice::Temperature(request.temperature)
    } else {
        Choice::Greedy
    };
    let mut float_sampler = Sampler::new(choice, request.seed);
    let bytes = request.prompt.as_bytes();
    let prompt = tokenizer
        .encode(&mut runner, &library, bytes, EncodeOptions::PROMPT)
        .map_err(|error| error.to_string())?;
    if prompt != encode(&vocabulary, bytes, EncodeOptions::PROMPT) {
        return Err("the staged prompt is not the native one".to_owned());
    }
    let mut token = prompt[0];
    let mut text = Vec::new();
    let positions = prompt.len() - 1 + request.tokens;
    let started = Instant::now();
    for position in 0..positions {
        let step_started = Instant::now();
        let forced = prompt.get(position + 1).copied();
        let next = match &mut passes {
            Passes::Integer { staged, native } => {
                let mut steps = IntegerTermSteps::new(&mut runner, &library, &components);
                let logits =
                    staged.step_with(token, &mut steps).map_err(|error| error.to_string())?;
                if logits != native.step(token).map_err(|error| error.to_string())? {
                    return Err(format!("position {position}: the staged logits differ"));
                }
                match forced {
                    Some(forced) => forced,
                    None => integer_sampler
                        .choose(&mut runner, &library, logits)
                        .map_err(|error| error.to_string())?,
                }
            }
            Passes::Float { staged, native } => {
                let mut steps = FloatTermSteps::new(&mut runner, &library, &components);
                let logits =
                    staged.step_with(token, &mut steps).map_err(|error| error.to_string())?;
                let expected = native.step(token).map_err(|error| error.to_string())?;
                if logits
                    .iter()
                    .zip(expected)
                    .any(|(left, right)| left.to_bits() != right.to_bits())
                {
                    return Err(format!("position {position}: the staged logits differ"));
                }
                // A comparison a token, and the draw.
                let operations = logits.len() as u64 + 1;
                forced.unwrap_or_else(|| {
                    runner.native(Step::FloatSample, operations, || float_sampler.choose(logits))
                })
            }
        };
        if next == BEGINNING {
            break;
        }
        tokenizer
            .decode(&mut runner, &library, token, next, &mut text)
            .map_err(|error| error.to_string())?;
        eprintln!(
            "position {position}: token {next} after {:.2} s: {}",
            step_started.elapsed().as_secs_f64(),
            String::from_utf8_lossy(&text)
        );
        token = next;
    }
    println!("{}\n", String::from_utf8_lossy(&text));
    println!(
        "{positions} positions of the {} pass in {:.1} s; the library's store holds {} nodes\n",
        request.pass,
        started.elapsed().as_secs_f64(),
        library.store().len()
    );
    print!("{}", runner.report());
    if request.journal {
        let mut journal = runner.take_journal();
        let sources: [&dyn WeightSource; 3] = match request.pass {
            Pass::Integer => [&integer, &tokenizer, &integer_sampler],
            Pass::Float => [&model, &tokenizer, &integer_sampler],
        };
        check_journal(request, &mut journal, &library, &sources)?;
    }
    std::io::stdout().flush().map_err(|error| error.to_string())
}

/// Unpacks and reduces every entry of `journal` that has an application,
/// checks it reduces to the recorded result at the recorded cost, then
/// writes the run as one term if the request asks.
fn check_journal(
    request: &Request,
    journal: &mut Journal,
    library: &Library,
    sources: &dyn WeightSource,
) -> Result<(), String> {
    let size = journal.size();
    println!(
        "\nThe journal: {} entries, {} nodes of recipes, {} components, {} values in {} bytes.",
        size.entries,
        size.nodes,
        size.components,
        size.values,
        size.value_bits.div_ceil(8)
    );
    let started = Instant::now();
    let mut unpacker = Unpacker::new(journal.machine());
    let (mut checked, mut beta_steps, mut costs_found) = (0, 0_u64, 0);
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        let Some(application) = journal.entry(entry).application else { continue };
        let mut unpacked =
            unpacker.unpack(journal, entry, library, sources).map_err(|error| error.to_string())?;
        let reached =
            unpacker.reduce(&mut unpacked, Fuel::UNLIMITED).map_err(|error| error.to_string())?;
        let Reached::Finished { normal_form, cost } = reached else {
            return Err(format!("entry {index} has no normal form"));
        };
        if normal_form != journal.value(application.result).term(&mut unpacked.store) {
            return Err(format!("entry {index} unpacks to another result"));
        }
        match journal.record_cost(entry, cost) {
            None => costs_found += 1,
            Some(recorded) if recorded == cost => {}
            Some(recorded) => {
                return Err(format!(
                    "entry {index} cost {recorded:?} in the run, {cost:?} unpacked"
                ));
            }
        }
        checked += 1;
        beta_steps += cost.beta_steps;
    }
    println!(
        "Unpacked and reduced {checked} entries in {:.1} s: every one to its recorded result, \
         {beta_steps} beta-steps in all; {costs_found} were not reduced in the run, the others \
         at the cost the run recorded.",
        started.elapsed().as_secs_f64()
    );
    let nodes =
        unpacker.chain_nodes(journal, library, sources).map_err(|error| error.to_string())?;
    println!("The run as one term takes at most {nodes} nodes.");
    let Some(limit) = request.chain_limit else { return Ok(()) };
    let limit = NodeLimit::nodes(limit as u64);
    let started = Instant::now();
    let mut chain =
        unpacker.chain(journal, library, sources, limit).map_err(|error| error.to_string())?;
    let built = chain.store.len();
    let reduction = lambda_reduce::normalize_with(
        &mut chain.store,
        chain.term,
        Fuel::UNLIMITED,
        ReadBackLimit::UNLIMITED,
        journal.machine(),
    )
    .map_err(|error| error.to_string())?;
    let result = Unpacker::chain_result(journal, &mut chain.store);
    if reduction.outcome.finished() != Some(result) {
        return Err("the run's term reduces to something else than its results".to_owned());
    }
    println!(
        "Built it in {built} nodes, and reduced it to the tuple of all {} results in {} \
         beta-steps ({:.1} s), against {beta_steps} for its bindings one at a time.",
        chain.bindings.len(),
        reduction.metrics.beta_steps,
        started.elapsed().as_secs_f64()
    );
    let Some(beta_steps) = request.term_at else { return Ok(()) };
    let chain = unpacker
        .chain_at(journal, library, sources, limit, beta_steps)
        .map_err(|error| error.to_string())?;
    // The length saturates: a tree can be longer than 2⁶⁴ bits.
    let bits = blc::encoded_length(&chain.store, chain.term);
    let written = if bits == u64::MAX { "2⁶⁴ or more".to_owned() } else { bits.to_string() };
    println!(
        "At beta-step {beta_steps} the run's term has {} of {} bindings substituted; it takes \
         {} nodes, and {written} bits written out.",
        chain.finished,
        chain.bindings.len(),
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
