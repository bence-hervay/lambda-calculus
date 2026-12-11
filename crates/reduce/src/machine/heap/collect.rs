//! Copying garbage collection.
//!
//! The collector copies everything reachable from the roots into fresh
//! arenas and drops the old ones. Its cost is proportional to what survives,
//! and survivors end up packed together. It follows Cheney's algorithm: the
//! new arenas double as the queue of objects whose references still point
//! into the old ones, so no recursion and no extra memory are needed.
//!
//! Indirections do not survive a collection: a handle to an indirection is
//! replaced by a handle to the thunk it leads to.
//!
//! The heap does not know what code is, only that thunks refer to it. While
//! copying, the collector reports every piece of code a surviving thunk
//! refers to, and whoever owns the code may answer by naming further roots.

use super::Heap;
use super::list::{Cell, Environment, ListId};
use super::thunk::{Thunk, ThunkId};
use crate::machine::code::CodeId;

/// A collection in progress. Hand it every root, then call
/// [`finish`](Self::finish); any handle not passed through here is invalid
/// afterwards.
pub(crate) struct Collection<'heap> {
    heap: &'heap mut Heap,
    thunks: Vec<Thunk>,
    cells: Vec<Cell>,
}

impl Heap {
    /// Starts a collection.
    pub(crate) fn collect(&mut self) -> Collection<'_> {
        Collection { heap: self, thunks: vec![Thunk::UNUSED], cells: vec![Cell::EMPTY_LIST] }
    }
}

impl Collection<'_> {
    /// Keeps a thunk alive and updates the handle to its new place.
    pub(crate) fn thunk(&mut self, thunk: &mut ThunkId) {
        *thunk = self.move_thunk(*thunk);
    }

    /// Keeps an environment alive and updates the handle to its new place.
    pub(crate) fn environment(&mut self, environment: &mut Environment) {
        *environment = Environment::from_list(self.move_list(environment.list()));
    }

    /// Copies everything reachable from the roots, replaces the heap's
    /// contents and returns the number of objects that survived.
    ///
    /// `on_code` is called for the code of every surviving thunk, possibly
    /// more than once per piece of code. It may add roots.
    pub(crate) fn finish(mut self, mut on_code: impl FnMut(CodeId, &mut Self)) -> usize {
        let mut scanned_thunks = 1;
        let mut scanned_cells = 1;
        while scanned_thunks < self.thunks.len() || scanned_cells < self.cells.len() {
            while scanned_thunks < self.thunks.len() {
                let thunk = self.thunks[scanned_thunks];
                let list = thunk.list().expect("indirections are never copied");
                let moved = self.move_list(list);
                self.thunks[scanned_thunks].set_list(moved);
                if let Some(code) = thunk.code() {
                    on_code(code, &mut self);
                }
                scanned_thunks += 1;
            }
            while scanned_cells < self.cells.len() {
                let Cell { thunk, next } = self.cells[scanned_cells];
                let thunk = ThunkId::from_raw(thunk).expect("a copied cell holds a thunk");
                let thunk = self.move_thunk(thunk).to_raw();
                let next = self.move_list(ListId::from_raw(next)).to_raw();
                self.cells[scanned_cells] = Cell { thunk, next };
                scanned_cells += 1;
            }
        }
        self.heap.thunks = self.thunks;
        self.heap.cells = self.cells;
        self.heap.objects()
    }

    fn move_thunk(&mut self, thunk: ThunkId) -> ThunkId {
        // Skip to the end of any chain of indirections.
        let mut end = thunk;
        while let Some(target) = self.heap.thunks[end.position()].indirection() {
            end = target;
        }
        let old = &mut self.heap.thunks[end.position()];
        let destination = match old.forwarded() {
            Some(destination) => destination,
            None => {
                let destination = ThunkId::new(self.thunks.len());
                self.thunks.push(*old);
                *old = Thunk::forward_to(destination);
                destination
            }
        };
        if end != thunk {
            self.heap.thunks[thunk.position()] = Thunk::forward_to(destination);
        }
        destination
    }

    fn move_list(&mut self, list: ListId) -> ListId {
        let old = &mut self.heap.cells[list.position()];
        if old.thunk == 0 {
            // Already moved; the empty list "moves" to itself.
            return ListId::from_raw(old.next);
        }
        let destination = ListId::new(self.cells.len());
        self.cells.push(*old);
        *old = Cell { thunk: 0, next: destination.to_raw() };
        destination
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, Level};

    use super::*;
    use crate::machine::code::CodeId;
    use crate::machine::heap::{Spine, ThunkState, Value};

    fn variable(heap: &mut Heap, level: u32) -> ThunkId {
        heap.allocate(ThunkState::Evaluated(Value::Neutral {
            level: Level::new(level),
            spine: Spine::EMPTY,
        }))
    }

    #[test]
    fn unreachable_objects_are_reclaimed_and_survivors_keep_their_contents() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 7);
        for level in 0..100 {
            let garbage = variable(&mut heap, level);
            heap.bind(Environment::EMPTY, garbage);
        }
        let mut environment = heap.bind(Environment::EMPTY, kept);
        assert_eq!(heap.objects(), 202);

        let mut collection = heap.collect();
        collection.environment(&mut environment);
        assert_eq!(collection.finish(|_, _| {}), 2);

        let moved = heap.lookup(environment, Index::ZERO);
        assert_eq!(
            heap.state(moved),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(7), spine: Spine::EMPTY })
        );
    }

    #[test]
    fn shared_objects_are_copied_once_and_stay_shared() {
        let mut heap = Heap::new();
        let shared = variable(&mut heap, 0);
        let base = heap.bind(Environment::EMPTY, shared);
        let mut left = heap.bind(base, shared);
        let mut right = heap.bind(base, shared);

        let mut collection = heap.collect();
        collection.environment(&mut left);
        collection.environment(&mut right);
        assert_eq!(collection.finish(|_, _| {}), 4, "one thunk and three cells");

        let through_left = heap.lookup(left, Index::new(1));
        let through_right = heap.lookup(right, Index::new(1));
        assert_eq!(through_left, through_right);
        assert_eq!(heap.lookup(left, Index::ZERO), through_left);
    }

    #[test]
    fn references_inside_thunks_are_followed() {
        let mut heap = Heap::new();
        let inner = variable(&mut heap, 3);
        let captured = heap.bind(Environment::EMPTY, inner);
        let mut closure = heap
            .allocate(ThunkState::Delayed { code: CodeId::from_raw(11), environment: captured });
        let spine = heap.push_argument(Spine::EMPTY, closure);
        let neutral = Value::Neutral { level: Level::new(1), spine };
        let mut neutral = heap.allocate(ThunkState::Evaluated(neutral));

        let mut collection = heap.collect();
        collection.thunk(&mut closure);
        collection.thunk(&mut neutral);
        let mut reported = Vec::new();
        let live = collection.finish(|code, _| reported.push(code));
        assert_eq!(live, 5, "three thunks and two cells");
        assert_eq!(reported, [CodeId::from_raw(11)], "only the delayed thunk refers to code");

        let ThunkState::Delayed { code, environment } = heap.state(closure) else {
            panic!("the thunk kept its state");
        };
        assert_eq!(code, CodeId::from_raw(11));
        let inner = heap.lookup(environment, Index::ZERO);
        assert!(matches!(
            heap.state(inner),
            ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(3)
        ));
        let ThunkState::Evaluated(Value::Neutral { spine, .. }) = heap.state(neutral) else {
            panic!("the neutral thunk kept its state");
        };
        assert_eq!(heap.last_argument(spine).map(|(thunk, _)| thunk), Some(closure));
    }

    #[test]
    fn indirections_are_replaced_by_their_targets() {
        let mut heap = Heap::new();
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(5), environment: Environment::EMPTY };
        let mut start = heap.allocate(delayed);
        let middle = heap.allocate(delayed);
        let mut end = variable(&mut heap, 9);
        heap.redirect(start, middle);
        heap.redirect(middle, end);
        let mut also_start = start;

        let mut collection = heap.collect();
        collection.thunk(&mut start);
        collection.thunk(&mut also_start);
        collection.thunk(&mut end);
        assert_eq!(collection.finish(|_, _| {}), 1, "only the target survives");
        assert_eq!(start, end);
        assert_eq!(also_start, end);
        assert_eq!(heap.resolve(start), start);
        assert!(matches!(
            heap.state(start),
            ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(9)
        ));
    }

    #[test]
    fn roots_named_while_scanning_are_kept_too() {
        let mut heap = Heap::new();
        let mut late = variable(&mut heap, 4);
        let mut early = heap.allocate(ThunkState::Delayed {
            code: CodeId::from_raw(1),
            environment: Environment::EMPTY,
        });
        let mut collection = heap.collect();
        collection.thunk(&mut early);
        let live = collection.finish(|_, collection| collection.thunk(&mut late));
        assert_eq!(live, 2);
        assert!(matches!(
            heap.state(late),
            ThunkState::Evaluated(Value::Neutral { level, .. }) if level == Level::new(4)
        ));
    }

    #[test]
    fn long_chains_do_not_exhaust_the_host_stack() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        let mut environment = Environment::EMPTY;
        for _ in 0..500_000 {
            environment = heap.bind(environment, thunk);
        }
        let mut collection = heap.collect();
        collection.environment(&mut environment);
        assert_eq!(collection.finish(|_, _| {}), 500_001);
        assert_eq!(
            heap.lookup(environment, Index::new(499_999)),
            heap.lookup(environment, Index::ZERO)
        );
    }

    #[test]
    fn collecting_with_no_roots_empties_the_heap() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        heap.bind(Environment::EMPTY, thunk);
        assert_eq!(heap.collect().finish(|_, _| {}), 0);
        assert_eq!(heap.objects(), 0);
    }
}
