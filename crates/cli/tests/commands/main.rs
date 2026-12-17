//! Every command of `lambda`, driven in-process through `lambda_cli::run`
//! with buffers for its streams.
//!
//! One module per subcommand, one for what the subcommands share in
//! reading a term, one for the help, and one for the examples of the
//! READMEs. The expected outputs are written
//! out in full on small terms; `tests/binary.rs` runs the built program.

mod convert;
mod corpus;
mod diagram;
mod example;
mod frames;
mod help;
mod input;
mod library;
mod measure;
mod program;
mod readme;
mod reduce;
mod run;
mod support;
mod tokens;
