//! `lambda-emulate`: released language models read from their own files
//! by this crate's readers, and run natively, as the library's components
//! applied one by one, or as one lambda term. Each family of model files
//! has its commands; `docs/models.md` says where the files come from.

mod bitnet;
mod continuations;
mod failure;
mod files;
mod huggingface;
mod llama;
mod llama2c;
mod seconds;
mod shown;
mod values;

use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{CommandFactory, Parser, Subcommand};

/// Run released language models as lambda-calculus reduction
#[derive(Parser, Debug)]
#[command(name = "lambda-emulate", version)]
struct CommandLine {
    /// The family of the model's files, and what to do with them
    #[command(subcommand)]
    command: Command,
}

/// The families of model files.
#[derive(Subcommand, Debug)]
enum Command {
    /// A llama2.c model: a checkpoint and a tokenizer file
    #[command(subcommand)]
    Llama2c(llama2c::Command),
    /// A Llama released on Hugging Face: a directory of its configuration,
    /// checkpoint and tokenizer
    #[command(subcommand)]
    Llama(llama::Command),
    /// `BitNet` b1.58 released on Hugging Face: a directory of its
    /// configuration, checkpoint and tokenizer
    #[command(subcommand)]
    Bitnet(bitnet::Command),
    /// What a model writes after each prompt of a file, from its plain pass
    /// alone, as its run as terms writes it
    #[command(subcommand)]
    Continuations(continuations::Command),
}

fn main() -> ExitCode {
    let command_line = CommandLine::parse();
    if let Command::Llama2c(llama2c::Command::Staged(staged)) = &command_line.command
        && let Some(conflict) = staged.conflict()
    {
        CommandLine::command().error(ErrorKind::ArgumentConflict, conflict).exit();
    }
    let outcome = match &command_line.command {
        Command::Llama2c(command) => command.run(),
        Command::Llama(command) => command.run(),
        Command::Bitnet(command) => command.run(),
        Command::Continuations(command) => command.run(),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("lambda-emulate: {}", failure.message);
            ExitCode::from(failure.status.code())
        }
    }
}
