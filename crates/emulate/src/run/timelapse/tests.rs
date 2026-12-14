use lambda_diagram::{Dimensions, Height, Width};
use lambda_library::StandardLibrary;
use lambda_term::{Node, NodeLimit, TermId, TermSet, TermStore};

use super::*;
use crate::run::journal::tests::{journal_of, rows_compared, weights};
use crate::run::journal::{HeldTable, Sources, Unpacker};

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
    let total = run_beta_steps(&journal);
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

/// Every subterm of the frames is measured once in the whole timelapse:
/// a frame measures only what no frame before it had, and drawing
/// measures nothing again.
#[test]
fn a_timelapse_measures_each_subterm_of_its_frames_once() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let total = run_beta_steps(&journal);
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let costs = timelapse(&mut unpacker, sources, total, options(5), |_, _, _| {}).expect("drawn");
    // The frames again, each subterm counted with the first that has it.
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let mut store = TermStore::new();
    let mut seen = TermSet::new();
    let mut new = Vec::new();
    for beta_steps in frame_steps(total, options(5)) {
        let reached = unpacker.run_term_at(sources, beta_steps, &mut store, NodeLimit::UNLIMITED);
        new.push(count_new(&store, reached.expect("reached").term, &mut seen));
    }
    assert_eq!(costs.iter().map(|cost| cost.measured).collect::<Vec<_>>(), new);
}

/// The subterms of `term` not in `seen`, put there.
fn count_new(store: &TermStore, term: TermId, seen: &mut TermSet) -> u64 {
    let mut count = 0;
    let mut stack = vec![term];
    while let Some(term) = stack.pop() {
        if seen.insert(term) {
            count += 1;
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => stack.push(body),
                Node::App(function, argument) => stack.extend([function, argument]),
            }
        }
    }
    count
}

/// A directory of its own for `name`, under the system's temporary one.
fn scratch(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("lambda-timelapse-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}

#[test]
fn the_frames_of_a_timelapse_are_written_as_png_files_in_order() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let directory = scratch("written");
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let mut reported = Vec::new();
    let costs = write_frames(&mut unpacker, sources, options(3), &directory, |index, cost| {
        reported.push((index, cost));
    })
    .expect("written");
    assert_eq!(reported.iter().map(|&(index, _)| index).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(costs.last().map(|cost| cost.beta_steps), Some(run_beta_steps(&journal)));
    for index in 0..3 {
        let bytes = std::fs::read(directory.join(format!("frame-{index:06}.png"))).expect("there");
        assert_eq!(&bytes[1..4], b"PNG");
    }
    std::fs::remove_dir_all(&directory).expect("removed");
}

#[test]
fn a_timelapse_into_a_directory_that_cannot_be_made_says_which() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let file = scratch("file");
    std::fs::write(&file, b"not a directory").expect("written");
    let directory = file.join("frames");
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let failed = write_frames(&mut unpacker, sources, options(2), &directory, |_, _| {
        panic!("nothing is drawn")
    });
    let Err(TimelapseError::Directory { path, .. }) = failed else { panic!("{failed:?}") };
    assert_eq!(path, directory);
    std::fs::remove_file(&file).expect("removed");
}

#[test]
fn a_frame_whose_term_is_past_the_limit_on_nodes_is_an_error_before_any_is_drawn() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let journal = journal_of(&mut library, &weights, rows_compared, &[3]);
    let held = HeldTable::llama(&weights);
    let sources = Sources { journal: &journal, library: &library, held: &held };
    let small = TimelapseOptions { limit: NodeLimit::nodes(10), ..options(2) };
    let mut unpacker = Unpacker::new(lambda_reduce::MachineOptions::DEFAULT);
    let total = run_beta_steps(&journal);
    let failed = timelapse(&mut unpacker, sources, total, small, |_, _, _| panic!("none drawn"));
    assert!(matches!(failed, Err(TimelapseError::Unpack(_))), "{failed:?}");
}
