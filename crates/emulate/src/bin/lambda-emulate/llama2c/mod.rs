//! The commands on a llama2.c model: its checkpoint and its tokenizer.

mod compare;
mod encode;
mod generate;
mod reading;
mod staged;
mod sweep;

use clap::Subcommand;

use crate::failure::Failure;

/// A command on a llama2.c model.
#[derive(Subcommand, Debug)]
pub enum Command {
    Generate(generate::Generate),
    Encode(encode::Encode),
    Compare(compare::Compare),
    Sweep(sweep::Sweep),
    Staged(Box<staged::Staged>),
    Continuations(crate::continuations::Llama2c),
}

impl Command {
    /// Runs the command.
    pub fn run(&self) -> Result<(), Failure> {
        match self {
            Self::Generate(command) => command.run(),
            Self::Encode(command) => command.run(),
            Self::Compare(command) => command.run(),
            Self::Sweep(command) => command.run(),
            Self::Staged(command) => command.run(),
            Self::Continuations(command) => command.run(),
        }
    }
}
