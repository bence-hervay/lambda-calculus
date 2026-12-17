//! The commands on `BitNet` b1.58, read from its directory by this
//! crate's own readers and run with the forward pass of
//! `lambda_emulate::bitnet`. A prompt is text, made tokens by the
//! library's tokenizer, converted from the model's `tokenizer.json` by
//! [`pipeline`](lambda_emulate::huggingface::pipeline).

mod classifier;
mod compare;
mod format;
mod generate;
mod inspect;
mod reading;
mod size;
mod threads;
mod token;
mod window;

use clap::Subcommand;

use crate::failure::Failure;

/// A command on a `BitNet`.
#[derive(Subcommand, Debug)]
pub enum Command {
    Inspect(inspect::Inspect),
    Generate(generate::Generate),
    Compare(compare::Compare),
    Classifier(classifier::Classifier),
    Token(token::Token),
    Window(Box<window::Window>),
    Size(size::Size),
    Continuations(crate::continuations::Bitnet),
}

impl Command {
    /// Runs the command.
    pub fn run(&self) -> Result<(), Failure> {
        match self {
            Self::Inspect(command) => command.run(),
            Self::Generate(command) => command.run(),
            Self::Compare(command) => command.run(),
            Self::Classifier(command) => command.run(),
            Self::Token(command) => command.run(),
            Self::Window(command) => command.run(),
            Self::Size(command) => command.run(),
            Self::Continuations(command) => command.run(),
        }
    }
}
