//! Copying garbage collection.
//!
//! The collector copies everything reachable from the roots into a second
//! set of arenas, packed together. Its cost is proportional to what
//! survives. It follows Cheney's algorithm: the second arenas double as the
//! queue of objects whose references still point into the first ones, so no
//! recursion and no extra memory are needed.
//!
//! What becomes of the copies depends on how many there are. If at most
//! half of the heap survived, they are moved back to the start of the
//! arenas they came from. That is one sequential copy on top of the
//! scattered one that found them, and it buys that the machine goes on
//! allocating in the same memory: the second arenas need only be as large
//! as the survivors, and nothing new is asked of the allocator once the
//! first have reached their working size. If more survived, the two sets of
//! arenas change places instead. Moving that much back would cost more than
//! it saves, since the second set had to grow to nearly the size of the
//! first in any case.
//!
//! Indirections do not survive a collection: a handle to an indirection is
//! replaced by a handle to the thunk it leads to. A thunk's normal form, if
//! it has one, moves with it.
//!
//! The heap does not know what code is, only that thunks refer to it. While
//! copying, the collector reports every piece of code a surviving thunk
//! refers to, and whoever owns the code may answer by naming further roots.

use super::Heap;
use super::list::{Cell, Environment, ListId};
use super::thunk::{NormalForm, Thunk, ThunkId};
use crate::machine::code::CodeId;

/// A collection in progress. Hand it every root, then call
/// [`finish`](Self::finish); any handle not passed through here is invalid
/// afterwards.
pub(crate) struct Collection<'heap> {
    heap: &'heap mut Heap,
    thunks: Vec<Thunk>,
    cells: Vec<Cell>,
    /// Never longer than `thunks`: see [`Heap::normal_forms`].
    normal_forms: Vec<NormalForm>,
}

impl Heap {
    /// Starts a collection.
    pub(crate) fn collect(&mut self) -> Collection<'_> {
        let mut thunks = std::mem::take(&mut self.spare_thunks);
        let mut cells = std::mem::take(&mut self.spare_cells);
        let mut normal_forms = std::mem::take(&mut self.spare_normal_forms);
        thunks.clear();
        cells.clear();
        normal_forms.clear();
        thunks.push(Thunk::UNUSED);
        cells.push(Cell::EMPTY_LIST);
        // The cells left behind are not read as lists again: they are
        // overwritten by the survivors or put aside until the next
        // collection clears them.
        self.cells[0] = Cell::MOVED_EMPTY_LIST;
        Collection { heap: self, thunks, cells, normal_forms }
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
        // What is left in the heap's arenas is garbage and forwarding
        // markers. The survivors take its place, at the positions their
        // handles already name.
        let survivors = self.thunks.len() + self.cells.len();
        let before = self.heap.thunks.len() + self.heap.cells.len();
        if survivors <= before / Self::MOVED_BACK_UP_TO_ONE_IN {
            refill(&mut self.heap.thunks, &self.thunks);
            refill(&mut self.heap.cells, &self.cells);
            refill(&mut self.heap.normal_forms, &self.normal_forms);
            self.heap.spare_thunks = self.thunks;
            self.heap.spare_cells = self.cells;
            self.heap.spare_normal_forms = self.normal_forms;
        } else {
            self.heap.spare_thunks = std::mem::replace(&mut self.heap.thunks, self.thunks);
            self.heap.spare_cells = std::mem::replace(&mut self.heap.cells, self.cells);
            self.heap.spare_normal_forms =
                std::mem::replace(&mut self.heap.normal_forms, self.normal_forms);
        }
        self.heap.objects()
    }

    /// The survivors are moved back into the arenas they came from if they
    /// are at most this fraction of what the arenas held; otherwise the
    /// arenas they were copied into become the heap's.
    const MOVED_BACK_UP_TO_ONE_IN: usize = 2;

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
                let normal_form = self.heap.normal_forms.get(end.position()).copied();
                if let Some(normal_form) = normal_form.filter(|known| known.is_known()) {
                    // Thunks are copied to ever higher positions, so the
                    // new table is still shorter than this one's place.
                    self.normal_forms.resize(destination.position(), NormalForm::UNKNOWN);
                    self.normal_forms.push(normal_form);
                }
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

/// Replaces the contents of `arena` by `survivors`, in the memory `arena`
/// already has.
fn refill<T: Copy>(arena: &mut Vec<T>, survivors: &[T]) {
    arena.clear();
    arena.extend_from_slice(survivors);
}

#[cfg(test)]
mod tests {
    use lambda_term::{Depth, Index, Level, TermId};

    use super::*;
    use crate::machine::code::CodeId;
    use crate::machine::heap::{Binding, Spine, ThunkState, Value};

    fn variable(heap: &mut Heap, level: u32) -> ThunkId {
        heap.allocate(ThunkState::Evaluated(Value::Neutral {
            level: Level::new(level),
            spine: Spine::EMPTY,
        }))
    }

    /// The thunk a variable that the environment binds is bound to.
    #[track_caller]
    fn bound(heap: &Heap, environment: Environment, index: Index) -> ThunkId {
        match heap.lookup(environment, index) {
            Binding::Bound(thunk) => thunk,
            Binding::Outside(_) => panic!("the environment does not bind {index:?}"),
        }
    }

    #[test]
    fn the_empty_list_ends_every_walk_after_a_collection_as_before() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 7);
        let mut environment = heap.bind(Environment::EMPTY, kept);
        for round in 0..3 {
            let mut collection = heap.collect();
            collection.environment(&mut environment);
            collection.finish(|_, _| {});
            assert_eq!(heap.cells[0], Cell::EMPTY_LIST, "round {round}");
            assert_eq!(
                heap.lookup(environment, Index::new(1_000_000)),
                Binding::Outside(Index::new(999_999)),
                "round {round}"
            );
            assert_eq!(heap.lookup(Environment::EMPTY, Index::ZERO), Binding::Outside(Index::ZERO));
            // Enough garbage for the next round to take the other path:
            // survivors moved back, then arenas exchanged, then back again.
            if round == 1 {
                let garbage = variable(&mut heap, 1);
                for _ in 0..10 {
                    heap.bind(Environment::EMPTY, garbage);
                }
            }
        }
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

        let moved = bound(&heap, environment, Index::ZERO);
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

        let through_left = bound(&heap, left, Index::new(1));
        let through_right = bound(&heap, right, Index::new(1));
        assert_eq!(through_left, through_right);
        assert_eq!(bound(&heap, left, Index::ZERO), through_left);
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
        let inner = bound(&heap, environment, Index::ZERO);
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
    fn a_normal_form_moves_with_its_thunk_and_with_no_other() {
        let term = |raw: u32| TermId::from_raw(std::num::NonZeroU32::new(raw).unwrap());
        let mut heap = Heap::new();
        let mut thunks: Vec<ThunkId> = (0..8).map(|level| variable(&mut heap, level)).collect();
        // Every other thunk has been read back, each to its own term.
        for (position, &thunk) in
            thunks.iter().enumerate().filter(|(position, _)| position % 2 == 1)
        {
            let position = u32::try_from(position).unwrap();
            heap.record_normal_form(thunk, Depth::new(position), term(100 + position));
        }
        // An indirection hands on its target's normal form, not its own.
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(5), environment: Environment::EMPTY };
        let mut indirection = heap.allocate(delayed);
        heap.record_normal_form(indirection, Depth::new(9), term(999));
        heap.redirect(indirection, thunks[3]);

        // Keep the last five and drop the first three, so that every
        // survivor changes its position.
        let mut collection = heap.collect();
        for thunk in &mut thunks[3..] {
            collection.thunk(thunk);
        }
        collection.thunk(&mut indirection);
        assert_eq!(collection.finish(|_, _| {}), 5);

        for (position, &thunk) in thunks.iter().enumerate().skip(3) {
            let level = u32::try_from(position).unwrap();
            assert_eq!(
                heap.state(thunk),
                ThunkState::Evaluated(Value::Neutral {
                    level: Level::new(level),
                    spine: Spine::EMPTY
                })
            );
            let expected = (position % 2 == 1).then(|| (Depth::new(level), term(100 + level)));
            assert_eq!(heap.normal_form(thunk), expected, "thunk {position}");
        }
        assert_eq!(indirection, thunks[3]);
        assert!(heap.normal_forms.len() <= heap.thunks.len());

        // A second collection finds them in the table the first one wrote.
        let mut last = thunks[7];
        let mut collection = heap.collect();
        collection.thunk(&mut last);
        assert_eq!(collection.finish(|_, _| {}), 1);
        assert_eq!(heap.normal_form(last), Some((Depth::new(7), term(107))));
        let fresh = variable(&mut heap, 0);
        assert_eq!(heap.normal_form(fresh), None);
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
            bound(&heap, environment, Index::new(499_999)),
            bound(&heap, environment, Index::ZERO)
        );
    }

    #[test]
    fn the_heap_stays_in_the_memory_it_has() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 7);
        let mut environment = heap.bind(Environment::EMPTY, kept);
        let fill = |heap: &mut Heap| {
            for level in 0..1_000 {
                let garbage = variable(heap, level);
                heap.bind(Environment::EMPTY, garbage);
            }
        };
        let collect = |heap: &mut Heap, environment: &mut Environment| {
            let mut collection = heap.collect();
            collection.environment(environment);
            assert_eq!(collection.finish(|_, _| {}), 2);
        };
        // Where each arena is and how much it holds: all of it changes if
        // anything is allocated or given back.
        let memory = |heap: &Heap| {
            [
                (heap.thunks.as_ptr() as usize, heap.thunks.capacity()),
                (heap.cells.as_ptr() as usize, heap.cells.capacity()),
                (heap.spare_thunks.as_ptr() as usize, heap.spare_thunks.capacity()),
                (heap.spare_cells.as_ptr() as usize, heap.spare_cells.capacity()),
            ]
        };

        // The first round brings every arena to its working size.
        fill(&mut heap);
        collect(&mut heap, &mut environment);
        let settled = memory(&heap);
        let [thunks, cells, spare_thunks, spare_cells] = settled.map(|(_, capacity)| capacity);
        assert!(thunks > 1_000 && cells > 1_000, "room for a round of garbage: {settled:?}");
        // The arenas the survivors pass through are only as large as they.
        assert!(spare_thunks < 16 && spare_cells < 16, "room for two survivors: {settled:?}");

        // From then on nothing is allocated and nothing moves.
        for _ in 0..5 {
            fill(&mut heap);
            assert_eq!(memory(&heap), settled);
            collect(&mut heap, &mut environment);
            assert_eq!(memory(&heap), settled);
        }
        let moved = bound(&heap, environment, Index::ZERO);
        assert_eq!(
            heap.state(moved),
            ThunkState::Evaluated(Value::Neutral { level: Level::new(7), spine: Spine::EMPTY })
        );
    }

    #[test]
    fn survivors_that_are_most_of_the_heap_are_not_moved_back() {
        let mut heap = Heap::new();
        let mut environment = Environment::EMPTY;
        for level in 0..1_000 {
            let kept = variable(&mut heap, level);
            environment = heap.bind(environment, kept);
        }
        let before = (heap.thunks.as_ptr(), heap.cells.as_ptr());
        assert!(heap.spare_thunks.capacity() == 0 && heap.spare_cells.capacity() == 0);

        let mut collection = heap.collect();
        collection.environment(&mut environment);
        assert_eq!(collection.finish(|_, _| {}), 2_000);

        // The arenas the heap had are now the spare ones, as they were, and
        // the heap lives in those the survivors were copied into.
        assert_eq!((heap.spare_thunks.as_ptr(), heap.spare_cells.as_ptr()), before);
        assert_ne!((heap.thunks.as_ptr(), heap.cells.as_ptr()), before);
        for index in [0_u32, 1, 500, 999] {
            let moved = bound(&heap, environment, Index::new(index));
            let level = Level::new(999 - index);
            assert_eq!(
                heap.state(moved),
                ThunkState::Evaluated(Value::Neutral { level, spine: Spine::EMPTY })
            );
        }

        // Half of them at most are moved back: here, none of the garbage
        // and both of the two that are kept.
        let kept = bound(&heap, environment, Index::ZERO);
        let mut environment = heap.bind(Environment::EMPTY, kept);
        let home = (heap.thunks.as_ptr(), heap.cells.as_ptr());
        let mut collection = heap.collect();
        collection.environment(&mut environment);
        assert_eq!(collection.finish(|_, _| {}), 2);
        assert_eq!((heap.thunks.as_ptr(), heap.cells.as_ptr()), home);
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
