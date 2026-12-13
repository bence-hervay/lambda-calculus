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
//! weights, and the tokenizer's two kinds, under `compare`); every other
//! kind runs natively. A policy is `compare`, `lambda`, `native` or
//! `sample:N`. Every position's scores are also computed by the plain
//! native pass and must be the same, bit for bit.
//!
//! `--journal check` then unpacks every step of the run's journal, the
//! natively computed ones included, reduces it on its own and checks it
//! reaches the recorded result at the recorded cost.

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
    FloatTermSteps, IntegerTermSteps, Policies, Policy, RunOptions, Runner, Step, TokenSteps,
};
use lambda_emulate::{Choice, Sampler};
use lambda_library::cost::NodeLimit;
use lambda_library::{Library, StandardLibrary};
use lambda_reduce::Fuel;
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
    journal: bool,
}

fn request(arguments: &[String]) -> Result<Request, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("CHECKPOINT TOKENIZER [--prompt TEXT] [--tokens N] [--pass PASS] \
                    [--mathematics M] [--reduce STEP,STEP] [--policy POLICY] \
                    [--journal check]"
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
            Step::TokenDecode,
        ],
        policy: Policy::Compare,
        pass: Pass::Integer,
        mathematics: Mathematics::Defined,
        journal: false,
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
            "--journal" if value == "check" => request.journal = true,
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
    let integer = IntegerModel::quantise(&model, QuantiseOptions::DEFAULT)
        .map_err(|error| error.to_string())?;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let policies =
        request.reduce.iter().fold(Policies::uniform(Policy::Native), |policies, &step| {
            policies.with(step, request.policy)
        });
    let mut runner = Runner::new(RunOptions { policies, ..RunOptions::DEFAULT });
    let tokenizer =
        TokenSteps::new(&vocabulary, library.store_mut(), &components, NodeLimit::DEFAULT)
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
    let mut sampler = Sampler::new(Choice::Greedy, 0);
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
        let scores: Vec<f32> = match &mut passes {
            Passes::Integer { staged, native } => {
                let mut steps = IntegerTermSteps::new(&mut runner, &library, &components);
                let logits =
                    staged.step_with(token, &mut steps).map_err(|error| error.to_string())?;
                if logits != native.step(token).map_err(|error| error.to_string())? {
                    return Err(format!("position {position}: the staged logits differ"));
                }
                logits.iter().map(|&logit| logit as f32).collect()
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
                logits.to_vec()
            }
        };
        let next = match prompt.get(position + 1) {
            Some(&forced) => forced,
            None => sampler.choose(&scores),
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
        let sources: [&dyn WeightSource; 2] = match request.pass {
            Pass::Integer => [&integer, &tokenizer],
            Pass::Float => [&model, &tokenizer],
        };
        check_journal(&mut journal, &library, &sources)?;
    }
    std::io::stdout().flush().map_err(|error| error.to_string())
}

/// Unpacks and reduces every entry of `journal` that has an application,
/// and checks it reduces to the recorded result at the recorded cost.
fn check_journal(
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
