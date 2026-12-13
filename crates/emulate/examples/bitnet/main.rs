//! Runs `BitNet` b1.58, read from its directory by this crate's own
//! readers, with the forward pass of `lambda_emulate::bitnet`: holds it
//! against a reference's scores and streams, and measures whether its
//! classifier can be scored in integers first.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example bitnet -- compare \
//!     bitnet-b1.58-2B-4T reference/bitnet-b1.58-2B-4T-binary64
//! cargo run --release -p lambda-emulate --example bitnet -- classifier \
//!     bitnet-b1.58-2B-4T reference/bitnet-b1.58-2B-4T-binary64
//! ```
//!
//! `compare` reads every `case-*` directory of the reference: `ids.txt`
//! (the prompt's ids on the first line, the ids generated after it on the
//! second), and, little-endian binary64, `prompt.f64` (the scores of every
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
//! core); the peak memory of the process is printed at the end.
//!
//! `classifier` reads only the reference's `ids.txt`, runs the binary64
//! pass on the same positions, and measures there how many tokens a bound
//! on integer scores leaves to be scored in binary64; its module says how.
//!
//! The files are read by this crate's own readers; nothing in the
//! directories is executed.

use std::process::ExitCode;

mod classifier;
mod compare;
mod reading;
mod threads;

use self::classifier::classifier;
use self::compare::compare;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.as_slice() {
        [command, directory, reference, rest @ ..] if command == "compare" => {
            compare(directory, reference, rest)
        }
        [command, directory, reference, rest @ ..] if command == "classifier" => {
            classifier(directory, reference, rest)
        }
        _ => Err(concat!(
            "usage: bitnet compare MODEL_DIRECTORY REFERENCE_DIRECTORY [--format binary64,binary32] [--threads N] [--threshold X] [--cases case-00,...] [--layers]\n",
            "       bitnet classifier MODEL_DIRECTORY REFERENCE_DIRECTORY [--threads N] [--fractions 6,8,10,12,14] [--widths 8,10,12] [--row-widths 4,5,6,7,8,10,12] [--second 14|none] [--sizes] [--cases case-00,...]"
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
