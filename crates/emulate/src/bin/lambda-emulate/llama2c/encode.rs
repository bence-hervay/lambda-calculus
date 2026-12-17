//! `llama2c encode`: lines of text made tokens as llama2.c makes a prompt.

use std::path::PathBuf;

use clap::Args;
use lambda_emulate::llama2c::{EncodeOptions, encode};

use super::reading::read_vocabulary;
use crate::failure::Failure;
use crate::files::read;

/// Encode every line of a file as a prompt, as llama2.c does
///
/// Prints the tokens of each line on a line of their own: the beginning
/// token, then the tokens of a space and the line.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: models/stories260K/tok512.bin (docs/models.md) and a file of lines.\n\
                        Example: lambda-emulate llama2c encode models/stories260K/tok512.bin 512 lines.txt"
)]
pub struct Encode {
    /// The tokenizer, llama2.c's format
    tokenizer: PathBuf,
    /// How many tokens the tokenizer holds: the model's vocabulary
    tokens: usize,
    /// The file of lines
    lines: PathBuf,
}

impl Encode {
    /// Prints the tokens of every line.
    pub fn run(&self) -> Result<(), Failure> {
        let vocabulary = read_vocabulary(&self.tokenizer, self.tokens)?;
        let text = read(&self.lines)?;
        let mut lines: Vec<&[u8]> = text.split(|&byte| byte == b'\n').collect();
        if lines.last().is_some_and(|line| line.is_empty()) {
            lines.pop();
        }
        for line in lines {
            let tokens = encode(&vocabulary, line, EncodeOptions::PROMPT);
            let numbers: Vec<String> = tokens.iter().map(ToString::to_string).collect();
            println!("{}", numbers.join(" "));
        }
        Ok(())
    }
}
