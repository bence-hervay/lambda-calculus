//! The `lambda-bench` command: see [`lambda_bench`].

use std::io::{self, Write};
use std::process::ExitCode;

use lambda_bench::command::{Status, execute};

fn main() -> ExitCode {
    let mut output = io::stdout().lock();
    let mut progress = io::stderr();
    let status = execute(std::env::args().skip(1), &mut output, &mut progress);
    let flushed = output.flush();
    match (status, flushed) {
        (Ok(Status::Succeeded), Ok(())) => ExitCode::SUCCESS,
        (Ok(Status::WorkloadsFailed), Ok(())) => ExitCode::from(1),
        (Err(error), _) => {
            eprintln!("lambda-bench: {error}");
            ExitCode::from(2)
        }
        (Ok(_), Err(error)) => {
            eprintln!("lambda-bench: cannot write to the output: {error}");
            ExitCode::from(2)
        }
    }
}
