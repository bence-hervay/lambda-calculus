//! The `lambda` command. Everything it does lives in the library next to
//! this file; here the process is connected to it.

use std::io::{self, BufWriter};
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut input = io::stdin().lock();
    // Commands write many short lines; `run` flushes before it returns.
    let mut output = BufWriter::new(io::stdout().lock());
    let mut error = io::stderr().lock();
    lambda_cli::run(std::env::args_os(), &mut input, &mut output, &mut error).into()
}
