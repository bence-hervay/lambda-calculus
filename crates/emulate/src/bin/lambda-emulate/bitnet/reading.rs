//! Reading a `BitNet`'s directory and a reference's cases.

use crate::seconds::seconds;
use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::bitnet::BitNetModel;
use lambda_emulate::huggingface::bitnet::{self, BitNetConfig, BitNetTensors};
use lambda_emulate::huggingface::pipeline;
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::memory::Resident;
use lambda_library::components::text::pipeline::Pipeline;

use crate::failure::{Failure, file_failed, refused};
use crate::files::{self, read_file};
use crate::huggingface::{read_checkpoint, read_checkpoint_bytes};

/// The configuration of the model of `directory`.
pub fn read_config(directory: &str) -> Result<BitNetConfig, Failure> {
    bitnet::read_config(&read_file(directory, "config.json")?)
        .map_err(|error| refused!("config.json: {error}"))
}

/// The library's tokenizer, converted from the `tokenizer.json` of
/// `directory`.
pub fn read_pipeline(directory: &str) -> Result<Pipeline, Failure> {
    let file = read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| format!("{directory}/tokenizer.json: {error}"))?;
    pipeline(&file).map_err(|error| refused!("{directory}/tokenizer.json: {error}"))
}

/// The tokens of `text` by `pipeline`, refused if there are none.
pub fn encode(pipeline: &Pipeline, text: &str) -> Result<Vec<TokenId>, Failure> {
    let tokens = pipeline.encode(text);
    if tokens.is_empty() {
        return Err(refused!("`{text}` has no tokens"));
    }
    Ok(tokens)
}

/// The tokens of a case's `prompt.txt`, without the line's end the file
/// closes with.
pub fn read_prompt(case: &str, pipeline: &Pipeline) -> Result<Vec<TokenId>, Failure> {
    let text = String::from_utf8(read_file(case, "prompt.txt")?)
        .map_err(|_| format!("{case}/prompt.txt is not UTF-8"))?;
    encode(pipeline, text.strip_suffix('\n').unwrap_or(&text))
}

/// Reads the model of `directory` and hands it to `work`.
pub fn with_model<T>(
    directory: &str,
    work: impl FnOnce(&BitNetModel<'_>) -> Result<T, Failure>,
) -> Result<T, Failure> {
    let started = Instant::now();
    let config = read_config(directory)?;
    let bytes = read_checkpoint_bytes(directory)?;
    let (_files, checkpoint) = read_checkpoint(&bytes)?;
    let tensors = BitNetTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
    let model = BitNetModel::new(&config, &tensors).map_err(|error| error.to_string())?;
    let resident = Resident::read().map_or(0.0, |memory| memory.now.gigabytes());
    eprintln!("read {directory} in {}; {resident:.2} GB resident", seconds(started.elapsed()));
    work(&model)
}

/// The two lines of a case's `ids.txt`: the prompt's ids and the ids
/// generated after it, neither empty.
pub fn read_ids(case: &str) -> Result<(Vec<TokenId>, Vec<TokenId>), Failure> {
    let (prompt, generated) = files::read_ids(case)?;
    if generated.is_empty() {
        return Err(refused!("{case}/ids.txt needs a prompt and generated ids"));
    }
    Ok((prompt, generated))
}

/// The names of the `case-*` directories of `reference`, sorted, only
/// those of `chosen` if it is given.
pub fn case_names(reference: &str, chosen: Option<&[String]>) -> Result<Vec<String>, Failure> {
    let mut names: Vec<String> = std::fs::read_dir(reference)
        .map_err(|error| file_failed!("{reference}: {error}"))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("case-"))
        .filter(|name| chosen.is_none_or(|chosen| chosen.contains(name)))
        .collect();
    names.sort();
    Ok(names)
}
