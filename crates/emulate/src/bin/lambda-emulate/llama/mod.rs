//! The commands on a Llama released on Hugging Face, read from its
//! directory by this crate's own readers: its configuration, its
//! checkpoint of one file or several and its `tokenizer.json`.

mod compare;
mod configuration;
mod count;
mod encode;
mod forms;
mod generate;
mod inspect;
mod project;
mod reading;
mod token;
mod widths;

use clap::Subcommand;

use crate::failure::Failure;

/// A command on a Llama.
#[derive(Subcommand, Debug)]
pub enum Command {
    Inspect(inspect::Inspect),
    Encode(encode::Encode),
    Generate(generate::Generate),
    Compare(compare::Compare),
    Widths(widths::Widths),
    Project(project::Project),
    Forms(Box<forms::Request>),
    Token(Box<token::Token>),
    Continuations(crate::continuations::Llama),
}

impl Command {
    /// Runs the command.
    pub fn run(&self) -> Result<(), Failure> {
        match self {
            Self::Inspect(command) => command.run(),
            Self::Encode(command) => command.run(),
            Self::Generate(command) => command.run(),
            Self::Compare(command) => command.run(),
            Self::Widths(command) => command.run(),
            Self::Project(command) => command.run(),
            Self::Forms(command) => command.run(),
            Self::Token(command) => command.run(),
            Self::Continuations(command) => command.run(),
        }
    }
}
