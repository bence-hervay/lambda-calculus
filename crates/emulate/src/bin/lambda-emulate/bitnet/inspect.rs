//! `bitnet inspect`: what a `BitNet`'s directory holds.

use crate::seconds::seconds;
use std::time::Instant;

use clap::Args;
use lambda_emulate::huggingface::bitnet::{self, BitNetMatrix, BitNetNorm, BitNetTensors};

use crate::failure::Failure;
use crate::files::read_file;
use crate::huggingface::{print_shape, print_tensors, read_checkpoint, read_checkpoint_bytes};

/// Inspect a `BitNetForCausalLM`'s directory: its configuration, its
/// tensors and its ternary weights
///
/// Prints the configuration, the table of the tensors, and for every
/// packed matrix its scale and how many of its weights are −1, 0 and +1;
/// every embedding row and gain is converted once to check that it is
/// finite. Nothing in the directory is executed.
#[derive(Args, Debug)]
#[command(after_help = "Needs: a BitNet's directory (docs/models.md).\n\
                        Example: lambda-emulate bitnet inspect models/bitnet-b1.58-2B-4T")]
pub struct Inspect {
    /// The model's directory
    directory: String,
}

impl Inspect {
    /// Prints what the directory holds.
    pub fn run(&self) -> Result<(), Failure> {
        let directory = self.directory.as_str();

        let config = bitnet::read_config(&read_file(directory, "config.json")?)
            .map_err(|error| error.to_string())?;
        print_shape(&config.shape, config.constants, config.beginning, &config.ends);
        let started = Instant::now();
        let bytes = read_checkpoint_bytes(directory)?;
        let (files, checkpoint) = read_checkpoint(&bytes)?;
        println!("read the checkpoint's files in {}", seconds(started.elapsed()));
        print_tensors(&files, &checkpoint);
        let started = Instant::now();
        let tensors =
            BitNetTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
        println!(
            "every tensor is a weight of the model and every weight a tensor of the checkpoint; \
         every packed byte holds four ternary weights and every scale is finite ({})",
            seconds(started.elapsed())
        );
        let started = Instant::now();
        println!(
            "{:>5}  {:<16}  {:>11}  {:>12}  {:>6}  {:>11}  {:>11}  {:>11}  {:>6}  {:>6}  {:>6}",
            "layer", "matrix", "size", "scale", "bits", "-1", "0", "+1", "-1 %", "0 %", "+1 %"
        );
        let mut totals = [0_u64; 3];
        for (layer, weights) in tensors.layers().iter().enumerate() {
            for kind in BitNetMatrix::ALL {
                let matrix = weights.matrix(kind);
                let counts = matrix.counts();
                let share = |count: u64| count as f64 * 100.0 / counts.total() as f64;
                println!(
                    "{layer:>5}  {kind:<16}  {:>11}  {:>12}  {:>6}  {:>11}  {:>11}  {:>11}  {:>6.2}  {:>6.2}  {:>6.2}",
                    format!("{}×{}", matrix.rows(), matrix.columns()),
                    matrix.scale().value(),
                    format!("{:04x}", matrix.scale().bits()),
                    counts.negative,
                    counts.zero,
                    counts.positive,
                    share(counts.negative),
                    share(counts.zero),
                    share(counts.positive)
                );
                totals[0] += counts.negative;
                totals[1] += counts.zero;
                totals[2] += counts.positive;
            }
        }
        let all: u64 = totals.iter().sum();
        println!(
            "ternary weights {all}: -1 {} ({:.2}%), 0 {} ({:.2}%), +1 {} ({:.2}%), counted in {}",
            totals[0],
            totals[0] as f64 * 100.0 / all as f64,
            totals[1],
            totals[1] as f64 * 100.0 / all as f64,
            totals[2],
            totals[2] as f64 * 100.0 / all as f64,
            seconds(started.elapsed())
        );
        let started = Instant::now();
        let embedding = tensors.embedding();
        let mut row = vec![0.0; embedding.columns()];
        for token in 0..embedding.rows() {
            embedding.read_row(token, &mut row).map_err(|error| error.to_string())?;
        }
        let mut gains = 1;
        for weights in tensors.layers() {
            for norm in BitNetNorm::ALL {
                let gain = weights.norm(norm);
                let mut values = vec![0.0; gain.columns()];
                gain.read_row(0, &mut values).map_err(|error| error.to_string())?;
                gains += 1;
            }
        }
        let mut values = vec![0.0; tensors.final_norm().columns()];
        tensors.final_norm().read_row(0, &mut values).map_err(|error| error.to_string())?;
        println!(
            "the embedding's {} rows and the {gains} gains are finite ({})",
            embedding.rows(),
            seconds(started.elapsed())
        );
        Ok(())
    }
}
