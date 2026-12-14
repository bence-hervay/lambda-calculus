use lambda_diagram::{Dimensions, Height, Width};
use lambda_library::StandardLibrary;
use lambda_term::NodeLimit;

use super::*;
use crate::run::journal::tests::{journal_of, rows_compared, weights};
use crate::run::journal::{EntryIndex, HeldTable, Sources, Unpacker};

fn options(frames: u64) -> TimelapseOptions {
    let frame = Dimensions::new(Width::new(64), Height::new(36));
    TimelapseOptions { frames, frame, limit: NodeLimit::UNLIMITED }
}

#[test]
fn frames_are_spaced_evenly_from_the_start_to_the_end_of_the_run() {
    assert_eq!(frame_steps(10, options(2)), [0, 10]);
    assert_eq!(frame_steps(10, options(3)), [0, 5, 10]);
    assert_eq!(frame_steps(7, options(4)), [0, 2, 4, 7]);
    assert_eq!(frame_steps(u64::MAX, options(2)), [0, u64::MAX]);
}

#[test]
#[should_panic(expected = "a first frame and a last")]
fn a_timelapse_of_one_frame_is_a_broken_contract() {
    let _ = frame_steps(10, options(1));
}

#[test]
fn a_timelapse_draws_every_frame_of_a_run_at_one_size_from_its_start_to_its_results() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let total: u64 = (0..journal.len())
        .filter_map(|index| journal.entry(EntryIndex::new(index)).cost_in_run)
        .map(|cost| cost.beta_steps)
        .sum();
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let mut drawn = Vec::new();
    let costs = timelapse(&mut unpacker, sources, total, options(4), |index, greymap, cost| {
        drawn.push((index, greymap.dimensions(), cost.beta_steps));
    })
    .expect("drawn");
    let frame = options(4).frame;
    let steps = frame_steps(total, options(4));
    let expected: Vec<_> = (0..4).map(|index| (index, frame, steps[index])).collect();
    assert_eq!(drawn, expected);
    assert_eq!(costs.len(), 4);
    // The run's term shrinks to the tuple of its results.
    assert!(costs[3].nodes < costs[0].nodes, "{costs:?}");
    // The store keeps what the frames share, not a copy of each.
    assert!(costs[3].store_nodes < 4 * costs[0].store_nodes, "{costs:?}");
}
