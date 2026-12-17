//! A llama2.c model's files, read by the crate's own readers.

use std::path::Path;

use lambda_emulate::FloatModel;
use lambda_emulate::llama2c::{read_checkpoint, read_tokenizer, vocabulary};
use lambda_library::components::text::token::Vocabulary;

use crate::failure::{Failure, file_failed};

/// The bytes of the file at `path`.
pub fn read(path: &Path) -> Result<Vec<u8>, Failure> {
    std::fs::read(path).map_err(|error| file_failed!("{}: {error}", path.display()))
}

/// The model of the checkpoint at `path`.
pub fn read_model(path: &Path) -> Result<FloatModel, Failure> {
    let checkpoint =
        read_checkpoint(&read(path)?).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(checkpoint.model)
}

/// The vocabulary of `tokens` tokens of the tokenizer at `path`.
pub fn read_vocabulary(path: &Path, tokens: usize) -> Result<Vocabulary, Failure> {
    let pieces = read_tokenizer(&read(path)?, tokens)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(vocabulary(&pieces).map_err(|error| format!("{}: {error}", path.display()))?)
}
