//! The run's term drawn at evenly spaced beta-steps of the run.

use std::time::Instant;

use lambda_diagram::{Dimensions, Height, Width};
use lambda_emulate::memory::Resident;
use lambda_emulate::run::journal::{HeldTable, Journal, Sources, Unpacker};
use lambda_emulate::run::timelapse::{TimelapseOptions, run_beta_steps, write_frames};
use lambda_library::Library;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_reduce::MachineOptions;
use lambda_term::NodeLimit;

use super::request::Staged;
use crate::failure::Failure;

/// Draws the timelapse of the run into `directory`, a PNG file a frame, and
/// states what each frame took.
pub fn draw_timelapse(
    request: &Staged,
    directory: &str,
    journal: &Journal,
    library: &Library,
    held: &HeldTable<'_>,
) -> Result<(), Failure> {
    let sources = Sources { journal, library, held };
    let total = run_beta_steps(journal);
    let (width, height) = request.timelapse_size;
    let options = TimelapseOptions {
        frames: request.timelapse_frames.max(2),
        frame: Dimensions::new(Width::new(width), Height::new(height)),
        limit: request.chain_limit.map_or(DEFAULT_NODE_LIMIT, NodeLimit::nodes),
    };
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let started = Instant::now();
    let path = std::path::Path::new(directory);
    let costs = write_frames(&mut unpacker, sources, options, path, |index, cost| {
        println!(
            "frame {index}: beta-step {} of {total}, its shared form built in {} nodes, the \
             store {} nodes, {:.2} s; {:.2} GB resident",
            cost.beta_steps,
            cost.nodes,
            cost.store_nodes,
            cost.time.as_secs_f64(),
            Resident::read().map_or(0.0, |memory| memory.now.gigabytes())
        );
    })
    .map_err(|error| error.to_string())?;
    println!(
        "The timelapse: {} frames of {width}x{height} in {directory}, in {:.1} s, the run's \
         term measured once and drawn once.",
        costs.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
