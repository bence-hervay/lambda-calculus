//! The subcommands, one directory each.
//!
//! A subcommand is an `Arguments` struct, which is its command line, and a
//! `run` function, which carries it out on the streams it is given and
//! says how the process should exit.
//!
//! | directory  | command          | what it does                                         |
//! |------------|------------------|------------------------------------------------------|
//! | `convert`  | `lambda convert` | one format to another                                |
//! | `reduce`   | `lambda reduce`  | reduction, with metrics and a trace                  |
//! | `diagram`  | `lambda diagram` | one picture of one term                              |
//! | `frames`   | `lambda frames`  | one picture per step of a reduction                  |
//! | `measure`  | `lambda measure` | sizes of a term, and costs of reducing it            |
//! | `library`  | `lambda library` | the catalogue, a component, the costs and their laws |
//! | `corpus`   | `lambda corpus`  | the suites, and an engine checked against them       |
//! | `program`  | `lambda program` | a program run natively and as a term, or compiled    |
//! | `tokens`   | `lambda tokens`  | bytes to tokens and back, natively and as a term     |
//! | `run`      | `lambda run`     | a program applied to bytes, and the bytes it writes  |

pub mod convert;
pub mod corpus;
pub mod diagram;
pub mod frames;
pub mod library;
pub mod measure;
pub mod program;
pub mod reduce;
pub mod run;
pub mod tokens;
