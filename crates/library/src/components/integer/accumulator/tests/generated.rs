//! The generated definitions: how many, how long their text, and how large each component.

use super::*;

#[test]
fn the_generated_text_is_as_large_as_it_was() {
    // What the generator writes, pinned: a change to it that makes the
    // text or its terms larger has to change these numbers too.
    let source = Accumulators::definitions();
    let file = source.file(Accumulators::FAMILY);
    let entries = file.entries().unwrap();
    let public = entries.iter().filter(|entry| !entry.is_internal()).count();
    assert_eq!((entries.len(), public), (DEFINITIONS, Accumulators::NAMES.len()));
    assert_eq!(source.text.len(), TEXT_BYTES);
    let StandardLibrary { library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let sizes: Vec<usize> = accumulator
        .listing()
        .iter()
        .map(|listed| TermSize::of(library.store(), listed.term).graph_nodes)
        .collect();
    assert_eq!(sizes, GRAPH_NODES);
}

/// How many definitions the generated text has, the internal ones included.
const DEFINITIONS: usize = 239;

/// How long the generated text is, in bytes.
const TEXT_BYTES: usize = 74_052;

/// The size on the graph of every component, in the order of the listing.
const GRAPH_NODES: [usize; 38] = [
    105, 13, 354, 354, 569, 10, 9, 608, 879, 3198, 3765, 2, 600, 628, 691, 813, 721, 122, 840, 153,
    483, 735, 383, 1103, 792, 1490, 2256, 708, 528, 1221, 541, 1234, 138, 825, 874, 865, 914, 43,
];
