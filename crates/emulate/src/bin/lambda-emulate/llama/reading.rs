//! Reading a Llama's directory and prose.

use crate::seconds::seconds;
use std::time::Instant;

use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{Checkpoint, LlamaTensors, read_config, tokenizer_parts};
use lambda_emulate::{FloatModel, TokenId, safetensors};

use crate::failure::{Failure, file_failed, refused};
use crate::files::{parse_ids, read_file};

/// The model of `directory`, and each token's bytes.
pub fn read_model(directory: &str) -> Result<(FloatModel, Vec<Vec<u8>>), Failure> {
    let started = Instant::now();
    let config =
        read_config(&read_file(directory, "config.json")?).map_err(|error| error.to_string())?;
    let bytes = read_file(directory, "model.safetensors")?;
    let file = safetensors::read(&bytes).map_err(|error| format!("model.safetensors: {error}"))?;
    let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file))
        .map_err(|error| format!("model.safetensors: {error}"))?;
    let model =
        tensors.float_model(&config).map_err(|error| format!("model.safetensors: {error}"))?;
    let tokenizer = read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| format!("tokenizer.json: {error}"))?;
    let parts = tokenizer_parts(&tokenizer).map_err(|error| format!("tokenizer.json: {error}"))?;
    eprintln!("read {directory} in {}", seconds(started.elapsed()));
    Ok((model, parts.tokens))
}

/// A window of prose: what kind of text it is, and its ids.
pub struct Prose {
    pub category: String,
    pub ids: Vec<TokenId>,
}

/// The windows of a prose file: one a line, its category, origin and
/// character offset, then its ids, separated by tabs.
pub fn read_prose(path: &str) -> Result<Vec<Prose>, Failure> {
    let text = std::fs::read_to_string(path).map_err(|error| file_failed!("{path}: {error}"))?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(number, line)| {
            let fields: Vec<&str> = line.split('\t').collect();
            let [category, _, _, ids] = fields.as_slice() else {
                return Err(refused!("{path}:{}: not four fields", number + 1));
            };
            let ids = parse_ids(ids).map_err(|error| format!("{path}:{}: {error}", number + 1))?;
            if ids.is_empty() {
                return Err(refused!("{path}:{}: no ids", number + 1));
            }
            Ok(Prose { category: (*category).to_owned(), ids })
        })
        .collect()
}
