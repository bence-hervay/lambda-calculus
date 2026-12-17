//! `lambda-film`: films of reductions, drawn from a storyboard. `render`
//! draws a film, `run` makes and measures a run a storyboard names, and
//! `exhibits` lists the components a film can show; `docs/models.md` says
//! where the files of a run's model come from.

mod exhibits;
mod failure;
mod models;
mod render;
mod run;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// Draw films of lambda-calculus reductions from storyboards
#[derive(Parser, Debug)]
#[command(name = "lambda-film", version, after_help = failure::HELP)]
struct CommandLine {
    /// What to do
    #[command(subcommand)]
    command: Command,
}

/// The commands.
#[derive(Subcommand, Debug)]
enum Command {
    /// Draw a storyboard into a video, or some of its frames into PNG files
    Render(render::Render),
    /// Make a run a storyboard names, and measure it
    Run(run::Run),
    /// List the exhibits a storyboard can show, and what each costs
    Exhibits(exhibits::Exhibits),
}

fn main() -> ExitCode {
    let command_line = CommandLine::parse();
    let outcome = match &command_line.command {
        Command::Render(command) => command.run(),
        Command::Run(command) => command.run(),
        Command::Exhibits(command) => command.run(),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("lambda-film: {}", failure.message);
            ExitCode::from(failure.status.code())
        }
    }
}
