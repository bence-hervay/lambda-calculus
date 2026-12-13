//! Every command of `lambda`, driven in-process through `lambda_cli::run`
//! with buffers for its streams.
//!
//! One module per subcommand, one for what the subcommands share in
//! reading a term, and one for the help. The expected outputs are written
//! out in full on small terms; `tests/binary.rs` runs the built program.

mod convert;
mod corpus;
mod diagram;
mod frames;
mod help;
mod input;
mod library;
mod measure;
mod program;
mod reduce;
mod run;
mod support;
mod tokens;
