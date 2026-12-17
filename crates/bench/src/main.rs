//! The `lambda-bench` command: see [`lambda_bench`].

use std::io::{self, Write};
use std::process::ExitCode;

use lambda_bench::Error;
use lambda_bench::command::execute;

fn main() -> ExitCode {
    let mut output = io::stdout().lock();
    let mut progress = io::stderr();
    let status = execute(std::env::args().skip(1), &mut output, &mut progress);
    let flushed = output.flush();
    match (status, flushed) {
        (Ok(status), Ok(())) => ExitCode::from(status.code()),
        // clap's message names the program and ends its own line.
        (Err(error @ Error::Arguments(_)), _) => {
            eprint!("{error}");
            ExitCode::from(error.code())
        }
        (Err(error), _) => {
            eprintln!("lambda-bench: {error}");
            ExitCode::from(error.code())
        }
        (Ok(_), Err(error)) => {
            let problem = Error::Write { destination: "the output".to_owned(), error };
            eprintln!("lambda-bench: {problem}");
            ExitCode::from(problem.code())
        }
    }
}
