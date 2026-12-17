//! Runs `BitNet` b1.58, read from its directory by this crate's own
//! readers, with the forward pass of `lambda_emulate::bitnet`: holds it
//! against a reference's scores and streams, and measures whether its
//! classifier can be scored in integers first.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example bitnet -- compare \
//!     bitnet-b1.58-2B-4T reference/bitnet-b1.58-2B-4T-binary64
//! cargo run --release -p lambda-emulate --example bitnet -- generate \
//!     bitnet-b1.58-2B-4T --prompt "The capital of France is" --tokens 16
//! cargo run --release -p lambda-emulate --example bitnet -- classifier \
//!     bitnet-b1.58-2B-4T reference/bitnet-b1.58-2B-4T-binary64
//! cargo run --release -p lambda-emulate --example bitnet -- token \
//!     bitnet-b1.58-2B-4T --ids 128000
//! ```
//!
//! A prompt is text, made tokens by the library's tokenizer, converted
//! from the model's `tokenizer.json` by
//! [`pipeline`](lambda_emulate::huggingface::pipeline).
//!
//! `compare` reads every `case-*` directory of the reference: `prompt.txt`
//! (the prompt's text, and a line's end after it), `ids.txt` (the
//! prompt's ids on the first line, which its text must encode to, and the
//! ids generated after it on the second), and, little-endian binary64, `prompt.f64` (the scores of every
//! token after each position of the prompt), `steps.f64` (the scores
//! before each generated id) and `hidden.f64` (the stream after the
//! embedding and after each layer, at every position of the prompt). It
//! feeds the same ids to the pass in each format named by `--format`
//! (`binary64,binary32` by default) and reports, case by case: the largest
//! difference of a score on the prompt and on the steps; the first stream
//! that differs by more than `--threshold` (10⁻⁹ by default), and the
//! largest difference of each stream with `--layers`, where the streams
//! are those after the embedding, after each layer but the last, and the
//! last normalised with the final gains, which is what the reference's
//! last stream is; at how many positions the best token is the reference's;
//! and the seconds a position took. With both formats it holds binary32
//! against binary64 at every position compared. Cases run on `--threads`
//! threads (one by default, so that a position's time is that of one
//! core); the peak memory of the process is printed at the end. With
//! `--classifier` it also runs the library's classifier in two passes
//! (eight bits a weight with a scale a row, ten fractional bits) on the
//! final normalised stream at every position, natively, and reports at
//! how many it gave the pass's best token and how many candidates its
//! first pass left.
//!
//! `generate` feeds the tokens of `--prompt` (or of a case's `prompt.txt`
//! with `--case`) to the pass in `--format` (binary64 by default), then
//! each best token, the first of the greatest scores, until `--tokens` of
//! them (16 by default) or one that ends a text by the configuration,
//! and writes the prompt and what follows it as text.
//!
//! `classifier` reads only the reference's `ids.txt`, runs the binary64
//! pass on the same positions, and measures there how many tokens a bound
//! on integer scores leaves to be scored in binary64; its module says how.
//!
//! `token` runs one position of the library's `BitNet` as terms, every
//! application reduced and compared; its module says how.
//!
//! `window` generates in a rolling window as one application of the
//! library's loop, the loop, the window and the draw as terms and the
//! model's components native on the evidence of a ledger; its module
//! says how.
//!
//! `size` measures how long the model's term is in binary lambda calculus,
//! a row at a time; its module says what it counts.
//!
//! The files are read by this crate's own readers; nothing in the
//! directories is executed.

use std::process::ExitCode;

mod classifier;
mod compare;
mod format;
mod generate;
mod reading;
#[path = "../llama/shown.rs"]
mod shown;
mod size;
mod threads;
mod token;
mod window;

use self::classifier::classifier;
use self::compare::compare;
use self::generate::generate;
use self::size::size;
use self::token::token;
use self::window::window;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.as_slice() {
        [command, directory, reference, rest @ ..] if command == "compare" => {
            compare(directory, reference, rest)
        }
        [command, directory, reference, rest @ ..] if command == "classifier" => {
            classifier(directory, reference, rest)
        }
        [command, directory, rest @ ..] if command == "generate" => generate(directory, rest),
        [command, directory, rest @ ..] if command == "token" => token(directory, rest),
        [command, directory, rest @ ..] if command == "window" => window(directory, rest),
        [command, directory, rest @ ..] if command == "size" => size(directory, rest),
        _ => Err(concat!(
            "usage: bitnet compare MODEL_DIRECTORY REFERENCE_DIRECTORY [--format binary64,binary32] [--threads N] [--threshold X] [--cases case-00,...] [--layers] [--classifier]\n",
            "       bitnet generate MODEL_DIRECTORY (--prompt TEXT | --case CASE_DIRECTORY) [--format binary64|binary32] [--tokens N]\n",
            "       bitnet classifier MODEL_DIRECTORY REFERENCE_DIRECTORY [--threads N] [--fractions 6,8,10,12,14] [--widths 8,10,12] [--row-widths 4,5,6,7,8,10,12] [--second 14|none] [--sizes] [--cases case-00,...]\n",
            "       bitnet token MODEL_DIRECTORY (--ids IDS | --case CASE_DIRECTORY | --prompt TEXT) [--ledger FILE] [--format binary64|binary32] [--policy RULES] [--young OBJECTS] [--list FILE]\n",
            "       bitnet window MODEL_DIRECTORY (--prompt TEXT | --ids IDS) [--generate N] [--window W,K] [--end ID|none] [--temperature T] [--seed S] [--format binary64|binary32] [--ledger FILE,...] [--policy RULES] [--check] [--list FILE] [--write-ledger FILE] [--show COLUMNSxROWS [--show-frames DIR]]\n",
            "       bitnet size MODEL_DIRECTORY [--format binary64|binary32]"
        )
        .to_owned()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bitnet: {error}");
            ExitCode::FAILURE
        }
    }
}
