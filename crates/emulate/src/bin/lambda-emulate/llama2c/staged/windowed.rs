//! A run in a rolling window: the integer pass's whole loop as one
//! application.

use std::io::Write;
use std::rc::Rc;
use std::time::Instant;

use lambda_emulate::integer::IntegerModel;
use lambda_emulate::llama2c::{BEGINNING, EncodeOptions, decode_all, encode};
use lambda_emulate::run::window::{self, Drawing, IntegerPass, WindowOptions};
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{
    LlamaGeneration, LlamaModel, ModelWeights, ProgramOptions, program,
};
use lambda_library::components::text::token::HeldVocabulary;
use lambda_library::components::text::token::Vocabulary;
use lambda_library::evaluation::HeldName;
use lambda_library::{HeldTerm, Library};
use lambda_reduce::Fuel;
use lambda_syntax::blc;

use super::request::{Definition, Staged};
use super::show;
use crate::failure::{Failure, check_failed, file_failed, refused};

/// Generates in a rolling window as `model_llama_window`, or as
/// `model_llama_drawn` with a sampling table, one application of the loop,
/// checks the tokens against the native pass rolled the same way and the
/// steps the run took against the steps it takes, states what the
/// journal holds and checks it if the request asks, and writes the model
/// as a program first if the request asks.
pub fn windowed(
    request: &Staged,
    (width, keep): (u64, u64),
    (integer, weights, table): (&IntegerModel, ModelWeights, Option<&HeldSamplingTable>),
    (vocabulary, held_vocabulary): (&Rc<Vocabulary>, &HeldVocabulary),
    library: &mut Library,
) -> Result<(), Failure> {
    if request.definition != Definition::Integer {
        return Err(Failure::from("a window runs the integer pass alone"));
    }
    let weights = Rc::new(weights);
    let store = library.store_mut();
    let model = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), store);
    if let (Some(path), None) = (&request.write_program, request.show) {
        if table.is_some() {
            return Err(Failure::from("a program chooses the first greatest score"));
        }
        let options = ProgramOptions {
            count: request.tokens as u64,
            end: request.end(),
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
            return Err(refused!("the program takes {bits} bits, more than the {allowed} allowed"));
        }
        let file = std::fs::File::create(path).map_err(|error| file_failed!("{path}: {error}"))?;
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
    let options = WindowOptions { count: request.tokens as u64, end: request.end(), width, keep };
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
        let touched = request.touched();
        let show = show::ShowRequest { cells, cycles, prompt: text, frames, program, touched };
        let held = (&model, vocabulary);
        let policy = request.policy();
        let run = (prompt.as_slice(), options, drawing);
        return show::shown(library, held, run, &show, policy, &native.tokens);
    }
    let started = Instant::now();
    let policy = request.policy();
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
        return Err(Failure::check("the staged tokens are not the native pass's"));
    }
    if run.steps != native.steps {
        return Err(check_failed!(
            "the run took {} steps, the native pass {}",
            run.steps,
            native.steps
        ));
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
    if request.checks_journal() {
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
    std::io::stdout().flush().map_err(|error| file_failed!("standard output: {error}"))
}
