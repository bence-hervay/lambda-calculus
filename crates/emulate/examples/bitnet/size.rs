//! `size`: how long the term of the model is in binary lambda calculus, as
//! the library's `BitNet` holds it for a staged run in `--format`
//! (binary64 by default): every constant the run binds, its matrices, its
//! norms' gains, its rotary angles, its classifier and its embedding,
//! measured a row at a time without building the whole; then the term of
//! the tokenizer's vocabulary, which a run that shows its text holds too,
//! and the step's definition as the library links it.

use std::time::Instant;

use lambda_emulate::bitnet::library::{HoldOptions, model_weights};
use lambda_emulate::bitnet::size::model_bits;
use lambda_emulate::bitnet::{BitNetModel, Float};
use lambda_library::components::model::bitnet::step::Step;
use lambda_library::evaluation::{Component, HeldName};
use lambda_library::number::FixedExponential;
use lambda_library::{Floating, StandardLibrary};
use lambda_syntax::blc::encoded_length;
use lambda_term::NodeLimit;

use crate::format::Format;
use crate::reading::{read_pipeline, with_model};

/// The most nodes the vocabulary's term takes.
const VOCABULARY_LIMIT: NodeLimit = NodeLimit::nodes(50_000_000);

pub fn size(directory: &str, arguments: &[String]) -> Result<(), String> {
    let mut format = Format::Binary64;
    let mut arguments = arguments.iter();
    while let Some(option) = arguments.next() {
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--format" => format = Format::parse(value)?,
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    with_model(directory, |model| match format {
        Format::Binary64 => measure::<f64, 53, 11>(model, directory),
        Format::Binary32 => measure::<f32, 24, 8>(model, directory),
    })
}

/// Measures the model held in `F`, binary`P`,`W` in the library.
fn measure<F: Float, const P: usize, const W: usize>(
    model: &BitNetModel<'_>,
    directory: &str,
) -> Result<(), String>
where
    Floating<P, W>: FixedExponential,
{
    let started = Instant::now();
    let options = HoldOptions::DEFAULT;
    let weights = model_weights::<F, P, W>(model, options).map_err(|error| error.to_string())?;
    let bits = model_bits(&weights, options.form);
    let parts = [
        ("ternary matrices", bits.matrices),
        ("norms' gains", bits.gains),
        ("rotary angles", bits.rotary),
        ("classifier", bits.classifier),
        ("embedding", bits.embedding),
    ];
    println!("the model's term in {}, measured a row at a time:", F::NAME);
    for (part, length) in parts {
        println!("  {part}: {length} bits");
    }
    println!(
        "  the whole: {} bits, {:.2} GB written out; {:.1} s",
        bits.total(),
        bits.total() as f64 / 8e9,
        started.elapsed().as_secs_f64()
    );
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let pipeline = read_pipeline(directory)?;
    let vocabulary = pipeline
        .hold_vocabulary(HeldName::new("vocabulary"), library.store_mut(), VOCABULARY_LIMIT)
        .map_err(|error| error.to_string())?;
    let term = vocabulary.term(library.store()).term();
    println!("the tokenizer's vocabulary: {} bits", encoded_length(library.store(), term));
    let name = <Step<P, W> as Component>::NAME;
    let step = library.lookup(name).ok_or_else(|| format!("no definition {name}"))?;
    println!("the step's definition, {name}: {} bits", encoded_length(library.store(), step));
    Ok(())
}
