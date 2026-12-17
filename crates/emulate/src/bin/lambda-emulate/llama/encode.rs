//! `llama encode`: a text made tokens by a model's own tokenizer.

use clap::Args;

use crate::failure::Failure;
use crate::huggingface::{build, read_tokenizer};

/// Write the tokens of a text, by the tokenizer of a model's directory
///
/// Builds the library's tokenizer from the directory's `tokenizer.json`
/// alone and writes the tokens of the text on one line.
#[derive(Args, Debug)]
#[command(after_help = "Needs: the tokenizer.json of a model's directory (docs/models.md).\n\
                        Example: lambda-emulate llama encode models/SmolLM2-135M 'The capital of France is'")]
pub struct Encode {
    /// The model's directory
    directory: String,
    /// The text
    text: String,
}

impl Encode {
    /// Prints the tokens.
    pub fn run(&self) -> Result<(), Failure> {
        let tokens = build(&read_tokenizer(&self.directory)?)?.encode(&self.text);
        let numbers: Vec<String> = tokens.iter().map(|token| token.get().to_string()).collect();
        println!("{}", numbers.join(" "));
        Ok(())
    }
}
