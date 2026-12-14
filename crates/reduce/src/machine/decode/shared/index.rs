//! Where the analysis finds the element of a piece of the state.
//!
//! Thunks and shared closed subterms have numbers of their own, a thunk
//! its place on the heap and a shared closed subterm its place in the
//! program, so their elements are found by position in a table, without
//! hashing; they are most of the elements of a large state. Code and
//! abstractions are found by a hash of the code and its environment.
//!
//! A table by position is as long as the highest position met, four bytes
//! a place, and is kept from one decoding to the next. It is emptied
//! through the elements of the last decoding, so starting over costs what
//! that decoding met, never the length of the table.

use lambda_term::operations::ScratchMap;

use super::analysis::{ElementId, Key};
use super::memory::{map_bytes, vector_bytes};

/// The place of a piece that has no element.
const NO_ELEMENT: u32 = u32::MAX;

/// The element of every piece of the state the analysis has met.
#[derive(Default)]
pub(super) struct ElementIndex {
    main: Option<ElementId>,
    /// By the position of the cut.
    regions: Vec<Option<ElementId>>,
    /// By the position of the thunk on the heap.
    thunks: Vec<u32>,
    /// By the position of the shared closed subterm in the program.
    globals: Vec<u32>,
    /// Code and abstractions, each in its environment.
    pieces: ScratchMap<Key, ElementId>,
}

impl ElementIndex {
    /// The element of `key`, if it has one.
    pub(super) fn get(&self, key: Key) -> Option<ElementId> {
        match key {
            Key::Main => self.main,
            Key::Region(cut) => self.regions.get(cut.position()).copied().flatten(),
            Key::Thunk(thunk) => found(&self.thunks, thunk.position()),
            Key::Global(global) => found(&self.globals, global.position()),
            Key::Code(..) | Key::Closure(..) => self.pieces.get(&key).copied(),
        }
    }

    /// Gives `key`, which has none, the element `element`.
    pub(super) fn insert(&mut self, key: Key, element: ElementId) {
        match key {
            Key::Main => self.main = Some(element),
            Key::Region(cut) => {
                let position = cut.position();
                if self.regions.len() <= position {
                    self.regions.resize(position + 1, None);
                }
                self.regions[position] = Some(element);
            }
            Key::Thunk(thunk) => place(&mut self.thunks, thunk.position(), element),
            Key::Global(global) => place(&mut self.globals, global.position(), element),
            Key::Code(..) | Key::Closure(..) => {
                self.pieces.insert(key, element);
            }
        }
    }

    /// The bytes the index takes.
    pub(super) fn bytes(&self) -> usize {
        vector_bytes(&self.regions)
            + vector_bytes(&self.thunks)
            + vector_bytes(&self.globals)
            + map_bytes(&self.pieces)
    }

    /// Forgets the elements of `keys`, those of the last decoding, and
    /// keeps the memory.
    pub(super) fn start_over(&mut self, keys: impl Iterator<Item = Key>) {
        for key in keys {
            match key {
                Key::Thunk(thunk) => self.thunks[thunk.position()] = NO_ELEMENT,
                Key::Global(global) => self.globals[global.position()] = NO_ELEMENT,
                Key::Main | Key::Region(_) | Key::Code(..) | Key::Closure(..) => {}
            }
        }
        self.main = None;
        self.regions.clear();
        self.pieces.start_over();
    }
}

fn found(table: &[u32], position: usize) -> Option<ElementId> {
    let raw = *table.get(position)?;
    (raw != NO_ELEMENT).then(|| ElementId::from_position(raw as usize))
}

fn place(table: &mut Vec<u32>, position: usize, element: ElementId) {
    if table.len() <= position {
        table.resize((position + 1).max(2 * table.len()), NO_ELEMENT);
    }
    table[position] = u32::try_from(element.position()).expect("an element is a u32");
}
