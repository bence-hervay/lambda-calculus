//! Released language models, read from their own files and run as
//! lambda-calculus reduction, step by step.
//!
//! The way there has three stations, each checked against the one before:
//!
//! 1. the model as released, in `f32`, run by [`float`] in a fixed order
//!    of operations and checked against the model's own reference
//!    implementation ([`validation`]);
//! 2. the same model defined in integers, every rounding stated, which is
//!    what the terms compute;
//! 3. that integer model run as lambda terms, component application by
//!    component application, each reduced to its normal form before the
//!    next begins: a reduction strategy of the one term that the whole
//!    model applied to a prompt is.
//!
//! # From a model's files to a run as terms
//!
//! 1. The files are read by this crate's own readers: [`llama2c`]'s
//!    checkpoints and tokenizers, or a Hugging Face directory through
//!    [`huggingface`], [`safetensors`] and [`json`].
//! 2. The weights become the library's: [`integer::IntegerModel`] for a
//!    Llama in integers, or [`bitnet::library::model_weights`] for `BitNet`
//!    in binary64 or binary32, each held by name so that a run passes it
//!    without copying it.
//! 3. A staged run ([`run::Runner`] for a pass, [`run::window`] for the
//!    library's loop in a rolling window) applies the library's components,
//!    each reduced as its term, computed natively, both and compared, or
//!    descended into, as a policy says; [`evidence`] makes that policy of
//!    what earlier runs showed.
//! 4. Its [`run::journal`] holds an entry an application, from which any
//!    application is rebuilt as a term and reduced alone, and the whole run
//!    as one term, which [`run::timelapse`] draws and [`run::pages`] reads
//!    the pages of.
//!
//! The `lambda-emulate` program takes these steps on a model's files, a
//! family of commands a format (`llama2c`, `llama`, `bitnet`) and
//! `continuations`, what a model's plain pass writes after each prompt of
//! a file; `lambda-emulate --help` lists them, and `docs/models.md` says
//! where each model's files come from.
//!
//! # The parts
//!
//! | module         | what it is for                                                        |
//! |----------------|-----------------------------------------------------------------------|
//! | [`agreement`]  | teacher forcing: how closely an integer model follows the float one   |
//! | [`bitnet`]     | the forward pass of `BitNet` b1.58 in binary64 and binary32, with its specification |
//! | [`evidence`]   | what a run showed of each component, and a policy made of it          |
//! | [`model`]      | a Llama-style model: [`Shape`], [`TokenId`], [`Position`], weights in `f32` |
//! | [`llama2c`]    | llama2.c's checkpoint and tokenizer files, and its way of tokenizing  |
//! | [`huggingface`] | a Llama's `config.json`, weights and `tokenizer.json` from Hugging Face |
//! | [`json`]       | a strict reader of JSON, for the files models are released with       |
//! | [`safetensors`] | tensors by name from a safetensors file, as views of its bytes       |
//! | [`float`]      | the forward pass in `f32`, one position at a time                     |
//! | [`integer`]    | the model defined in integers: what the terms compute                 |
//! | [`memory`]     | the process's resident memory, now and at its peak, for the tools to print |
//! | [`run`]        | a pass as the library's components applied by a policy, journaled to rebuild and reduce any application again, and saved with its journal for later processes |
//! | [`sampling`]   | choosing the next token, greedily or at a temperature                 |
//! | [`validation`] | files of logits from a reference implementation, and comparing them   |
//! | [`Error`]      | the union of the errors of all stages                                 |
//!
//! # A model from its files
//!
//! ```no_run
//! use lambda_emulate::llama2c::{
//!     BEGINNING, EncodeOptions, decode_all, encode, read_checkpoint, read_tokenizer, vocabulary,
//! };
//! use lambda_emulate::{Choice, FloatForward, Sampler};
//!
//! let checkpoint = read_checkpoint(&std::fs::read("stories260K.bin")?)?;
//! let model = checkpoint.model;
//! let pieces = read_tokenizer(&std::fs::read("tok512.bin")?, model.shape().vocabulary())?;
//! let vocabulary = vocabulary(&pieces)?;
//! let mut forward = FloatForward::new(&model);
//! let mut sampler = Sampler::new(Choice::Greedy, 0);
//! let prompt = encode(&vocabulary, b"Once upon a time", EncodeOptions::PROMPT);
//! for &token in &prompt[..prompt.len() - 1] {
//!     forward.step(token)?;
//! }
//! let mut token = prompt[prompt.len() - 1];
//! let mut story = Vec::new();
//! for _ in 0..64 {
//!     let next = sampler.choose(forward.step(token)?);
//!     story.push(next);
//!     token = next;
//! }
//! let text = decode_all(&vocabulary, Some(BEGINNING), &story)?;
//! println!("{}", String::from_utf8_lossy(&text));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod agreement;
pub mod bitnet;
mod error;
pub mod evidence;
pub mod float;
pub mod huggingface;
pub mod integer;
pub mod json;
pub mod llama2c;
pub mod model;
pub mod run;
pub mod safetensors;
pub mod sampling;
#[cfg(test)]
mod testing;
pub mod validation;

pub use error::Error;
pub use float::{FloatForward, ForwardError, Mathematics};
/// What the process holds in memory, kept in `lambda-term` for every tool.
pub use lambda_term::memory;
pub use model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Position, Shape,
    ShapeError, Size, Sizes, Tensor, TokenId, WeightsDoNotFit, WrongEntryCount,
};
pub use sampling::{Choice, Sampler, SplitMix64};

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
