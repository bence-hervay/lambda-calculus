//! Copying garbage collection.
//!
//! The collector copies everything reachable from the roots into a second
//! set of arenas, packed together. Its cost is proportional to what
//! survives. It follows Cheney's algorithm: the second arena of thunks
//! doubles as the queue of thunks whose references still point into the
//! first one, so no recursion is needed. Cells are copied as the lists they
//! belong to are walked, as below, and the only memory needed beside the
//! arenas is one word for each cell copied.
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
//! Of an environment, only what the code running in it can look up
//! survives. A thunk or closure refers to the whole list of bindings that
//! was in scope where it was made, and would keep every one of them; the
//! collector instead asks which indices its code has free, copies the cells
//! up to the last of those, follows the bindings at those indices and no
//! others, and cuts the list after the last. A binding that is copied only
//! because the list passes through it is bound to [`ThunkId::HOLE`] in the
//! copy. A cell shared by several lists keeps what any of them needs, and
//! a spine needs every argument. Spines are made only from spines and
//! environments only from environments, so no spine ever passes through a
//! hole that an environment left.
//!
//! Each copied cell remembers what has been asked of the list from it on,
//! and a walk stops at the first cell that has been asked for as much
//! already. A walk that goes on past a cell has added to what that cell
//! remembers, which it can do only as often as there are indices to ask
//! for, so the collection stays linear in what survives.
//!
//! The heap does not know what code is, only that thunks refer to it. While
//! copying, the collector reports every piece of code a surviving thunk
//! refers to, and whoever owns the code may answer by naming further roots.

use super::Heap;
use super::list::{Cell, Environment, ListId};
use super::thunk::{NormalForm, Thunk, ThunkId, Traced};
use crate::machine::code::{CodeId, FreeVariables, Reach};

/// What a collection kept, and what it cost beyond copying it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Collected {
    /// The number of objects that survived.
    pub(crate) objects: usize,
    /// The number of times a walk along a list went on past a cell: at
    /// most one for each index that each surviving cell can be asked for.
    pub(crate) cells_walked: u64,
}

/// A collection in progress. Hand it every root, then call
/// [`finish`](Self::finish); any handle not passed through here is invalid
/// afterwards.
pub(crate) struct Collection<'heap> {
    heap: &'heap mut Heap,
    /// What every piece of code the thunks refer to can reach.
    reach: &'heap [Reach],
    thunks: Vec<Thunk>,
    cells: Vec<Cell>,
    /// For each copied cell, what has been asked of the list from it on, as
    /// the indices that code running in that list uses. Its binding has
    /// been traced if the first is asked for, and its link if any other is;
    /// a reference not traced still names an object of the old heap.
    demanded: Vec<FreeVariables>,
    /// The number of times a walk went on past a cell.
    cells_walked: u64,
    /// Never longer than `thunks`: see [`Heap::normal_forms`].
    normal_forms: Vec<NormalForm>,
    /// The copied thunks before this position refer only to copies.
    scanned_thunks: usize,
}

impl Heap {
    /// Starts a collection of a heap whose thunks run code that can reach
    /// what `reach` says.
    pub(crate) fn collect<'heap>(&'heap mut self, reach: &'heap [Reach]) -> Collection<'heap> {
        let mut thunks = std::mem::take(&mut self.spare_thunks);
        let mut cells = std::mem::take(&mut self.spare_cells);
        let mut normal_forms = std::mem::take(&mut self.spare_normal_forms);
        let mut demanded = std::mem::take(&mut self.spare_demands);
        thunks.clear();
        cells.clear();
        normal_forms.clear();
        demanded.clear();
        thunks.extend([Thunk::UNUSED, Thunk::HOLE]);
        cells.push(Cell::EMPTY_LIST);
        // Every walk stops at the empty list.
        demanded.push(FreeVariables::ALL);
        // The hole stays where it is.
        self.thunks[ThunkId::HOLE.position()] = Thunk::forward_to(ThunkId::HOLE);
        // The cells left behind are not read as lists again: they are
        // overwritten by the survivors or put aside until the next
        // collection clears them.
        self.cells[0] = Cell::MOVED_EMPTY_LIST;
        Collection {
            heap: self,
            reach,
            thunks,
            cells,
            demanded,
            cells_walked: 0,
            normal_forms,
            scanned_thunks: 2,
        }
    }
}

impl Collection<'_> {
    /// Keeps a thunk alive and updates the handle to its new place.
    pub(crate) fn thunk(&mut self, thunk: &mut ThunkId) {
        *thunk = self.move_thunk(*thunk);
    }

    /// Keeps the bindings of an environment that code with the given free
    /// variables can look up, and updates the handle to its new place.
    pub(crate) fn environment(&mut self, environment: &mut Environment, uses: FreeVariables) {
        *environment = Environment::from_list(self.demand(environment.list(), uses));
    }

    /// Copies everything reachable from the roots given so far.
    ///
    /// `on_code` is called for the code of every surviving thunk, possibly
    /// more than once per piece of code. It may add roots. More roots can
    /// be given afterwards, and traced by calling this again or
    /// [`finish`](Self::finish).
    pub(crate) fn trace(&mut self, mut on_code: impl FnMut(CodeId, &mut Self)) {
        // Cells are traced as the thunks that need them are, so only the
        // thunks are queued.
        while self.scanned_thunks < self.thunks.len() {
            let position = self.scanned_thunks;
            self.scanned_thunks += 1;
            match self.thunks[position].traced(self.reach) {
                Traced::Code { code, environment, uses } => {
                    let moved = self.demand(environment, uses);
                    self.thunks[position].set_list(moved);
                    on_code(code, self);
                }
                Traced::Spine(spine) => {
                    let moved = self.demand_all(spine);
                    self.thunks[position].set_list(moved);
                }
                Traced::Nothing => {}
            }
        }
    }

    /// Copies what `uses` needs of `list` and returns the copy of its first
    /// cell: the empty list if it needs nothing.
    #[inline(always)]
    fn demand(&mut self, list: ListId, mut uses: FreeVariables) -> ListId {
        if uses == FreeVariables::NONE {
            return ListId::EMPTY;
        }
        let first = self.move_list(list);
        let mut cell = first;
        let mut walked = 0;
        loop {
            let position = cell.position();
            let before = self.demanded[position];
            if uses.is_within(before) {
                break;
            }
            self.demanded[position] = before.union(uses);
            let Cell { thunk, next } = self.cells[position];
            if uses.includes_first() && !before.includes_first() {
                let thunk = ThunkId::from_raw(thunk).expect("a copied cell holds a thunk");
                self.cells[position].thunk = self.move_thunk(thunk).to_raw();
            }
            uses = uses.under_binder();
            if uses == FreeVariables::NONE {
                break;
            }
            walked += 1;
            cell = if before.under_binder() == FreeVariables::NONE {
                let next = self.move_list(ListId::from_raw(next));
                self.cells[position].next = next.to_raw();
                next
            } else {
                ListId::from_raw(next)
            };
        }
        self.cells_walked += walked;
        first
    }

    /// Where `thunk` has been copied to, if it has: after [`trace`](Self::trace),
    /// whether it survives.
    pub(crate) fn kept(&self, thunk: ThunkId) -> Option<ThunkId> {
        self.heap.thunks[self.end_of_chain(thunk).position()].forwarded()
    }

    /// Whether `thunk`, which has not been copied, carries a normal form.
    pub(crate) fn has_normal_form(&self, thunk: ThunkId) -> bool {
        debug_assert_eq!(self.kept(thunk), None, "the thunk has not been copied");
        self.heap.normal_form(self.end_of_chain(thunk)).is_some()
    }

    /// Copies all of `list`, as [`demand`](Self::demand) does when every
    /// binding is used, and returns the copy of its first cell.
    #[inline(always)]
    fn demand_all(&mut self, list: ListId) -> ListId {
        let first = self.move_list(list);
        let mut cell = first;
        let mut walked = 0;
        loop {
            let position = cell.position();
            let before = std::mem::replace(&mut self.demanded[position], FreeVariables::ALL);
            if before == FreeVariables::ALL {
                break;
            }
            let Cell { thunk, next } = self.cells[position];
            if !before.includes_first() {
                let thunk = ThunkId::from_raw(thunk).expect("a copied cell holds a thunk");
                self.cells[position].thunk = self.move_thunk(thunk).to_raw();
            }
            walked += 1;
            cell = if before.under_binder() == FreeVariables::NONE {
                let next = self.move_list(ListId::from_raw(next));
                self.cells[position].next = next.to_raw();
                next
            } else {
                ListId::from_raw(next)
            };
        }
        self.cells_walked += walked;
        first
    }

    /// The thunk at the end of the indirections from `thunk`.
    fn end_of_chain(&self, thunk: ThunkId) -> ThunkId {
        let mut end = thunk;
        while let Some(target) = self.heap.thunks[end.position()].indirection() {
            end = target;
        }
        end
    }

    /// Copies everything reachable from the roots, replaces the heap's
    /// contents and says what survived.
    ///
    /// `on_code` is called as by [`trace`](Self::trace).
    pub(crate) fn finish(mut self, on_code: impl FnMut(CodeId, &mut Self)) -> Collected {
        self.trace(on_code);
        // A reference that was never traced names nothing that survives: a
        // binding no code can look up, or the rest of a list that nothing
        // reads.
        for (cell, &demanded) in self.cells.iter_mut().zip(&self.demanded).skip(1) {
            if !demanded.includes_first() {
                cell.thunk = ThunkId::HOLE.to_raw();
            }
            if demanded.under_binder() == FreeVariables::NONE {
                cell.next = ListId::EMPTY.to_raw();
            }
        }
        self.heap.spare_demands = std::mem::take(&mut self.demanded);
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
        Collected { objects: self.heap.objects(), cells_walked: self.cells_walked }
    }

    /// The survivors are moved back into the arenas they came from if they
    /// are at most this fraction of what the arenas held; otherwise the
    /// arenas they were copied into become the heap's.
    const MOVED_BACK_UP_TO_ONE_IN: usize = 2;

    fn move_thunk(&mut self, thunk: ThunkId) -> ThunkId {
        let end = self.end_of_chain(thunk);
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

    #[inline]
    fn move_list(&mut self, list: ListId) -> ListId {
        let old = &mut self.heap.cells[list.position()];
        if old.thunk == 0 {
            // Already moved; the empty list "moves" to itself.
            return ListId::from_raw(old.next);
        }
        let destination = ListId::new(self.cells.len());
        self.cells.push(*old);
        self.demanded.push(FreeVariables::NONE);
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

    /// What the code of every thunk in these tests reaches: every binding,
    /// so that the collector keeps them all.
    const EVERYTHING: [Reach; 16] =
        [Reach { free_variables: FreeVariables::ALL, computation: false }; 16];

    /// What code with these free variables reaches.
    fn reach(free_variables: FreeVariables) -> Reach {
        Reach { free_variables, computation: false }
    }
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
            let mut collection = heap.collect(&EVERYTHING);
            collection.environment(&mut environment, FreeVariables::ALL);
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

    /// The free variables of code that uses exactly these indices.
    fn uses(indices: &[u32]) -> FreeVariables {
        indices.iter().fold(FreeVariables::NONE, |set, &index| {
            set.union(FreeVariables::variable(Index::new(index)))
        })
    }

    /// An environment that binds index `i` to a neutral value of level `i`,
    /// for `i` below `size`.
    fn levels(heap: &mut Heap, size: u32) -> Environment {
        (0..size).rev().fold(Environment::EMPTY, |environment, level| {
            let thunk = variable(heap, level);
            heap.bind(environment, thunk)
        })
    }

    /// The level of the neutral value the variable `index` is bound to, or
    /// `None` for a hole.
    #[track_caller]
    fn level_at(heap: &Heap, environment: Environment, index: u32) -> Option<u32> {
        let thunk = bound(heap, environment, Index::new(index));
        if thunk == ThunkId::HOLE {
            return None;
        }
        match heap.state(thunk) {
            ThunkState::Evaluated(Value::Neutral { level, .. }) => Some(level.get()),
            other => panic!("index {index} is bound to {other:?}"),
        }
    }

    #[test]
    fn only_the_bindings_the_code_uses_survive_and_the_list_ends_after_the_last() {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 4);
        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut environment, uses(&[0, 2]));
        assert_eq!(collection.finish(|_, _| {}).objects, 5, "two thunks and three cells");

        assert_eq!(level_at(&heap, environment, 0), Some(0));
        assert_eq!(level_at(&heap, environment, 1), None, "passed through, and a hole");
        assert_eq!(level_at(&heap, environment, 2), Some(2));
        // The list ends after the third cell now.
        assert_eq!(heap.lookup(environment, Index::new(3)), Binding::Outside(Index::ZERO));
    }

    #[test]
    fn a_cell_shared_by_two_lists_keeps_what_either_needs() {
        let mut heap = Heap::new();
        let base = levels(&mut heap, 2);
        let [left, right] = [10, 11].map(|level| variable(&mut heap, level));
        let mut left = heap.bind(base, left);
        let mut right = heap.bind(base, right);

        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut left, uses(&[2]));
        collection.environment(&mut right, uses(&[1]));
        assert_eq!(collection.finish(|_, _| {}).objects, 6, "two thunks and four cells");

        assert_eq!(level_at(&heap, left, 0), None);
        assert_eq!(level_at(&heap, right, 0), None);
        for environment in [left, right] {
            assert_eq!(level_at(&heap, environment, 1), Some(0));
            assert_eq!(level_at(&heap, environment, 2), Some(1));
        }
    }

    #[test]
    fn a_thunk_keeps_what_its_code_uses_and_a_closure_what_its_body_uses_outside_its_binder() {
        let mut table = EVERYTHING;
        table[11] = reach(uses(&[0, 2]));
        table[12] = reach(FreeVariables::NONE);
        // A thunk over three bindings, collected alone: the heap after, the
        // thunk, what survived and the environment it kept.
        let collected = |state: fn(Environment) -> ThunkState| {
            let mut heap = Heap::new();
            let environment = levels(&mut heap, 3);
            let mut thunk = heap.allocate(state(environment));
            let mut collection = heap.collect(&table);
            collection.thunk(&mut thunk);
            let live = collection.finish(|_, _| {}).objects;
            let kept = match heap.state(thunk) {
                ThunkState::Delayed { environment, .. }
                | ThunkState::Evaluated(Value::Closure { environment, .. }) => environment,
                ThunkState::Evaluated(Value::Neutral { .. }) => unreachable!(),
            };
            let levels: Vec<Option<u32>> = (0..)
                .map_while(|index| match heap.lookup(kept, Index::new(index)) {
                    Binding::Bound(_) => Some(level_at(&heap, kept, index)),
                    Binding::Outside(_) => None,
                })
                .collect();
            (live, kept, levels)
        };

        let (live, _, levels) = collected(|environment| ThunkState::Delayed {
            code: CodeId::from_raw(11),
            environment,
        });
        assert_eq!(live, 1 + 2 + 3);
        assert_eq!(levels, [Some(0), None, Some(2)]);

        // The body's index 2 is the closure's index 1.
        let (live, _, levels) = collected(|environment| {
            ThunkState::Evaluated(Value::Closure { body: CodeId::from_raw(11), environment })
        });
        assert_eq!(live, 1 + 1 + 2);
        assert_eq!(levels, [None, Some(1)]);

        // Closed code keeps no environment at all.
        let (live, kept, levels) = collected(|environment| ThunkState::Delayed {
            code: CodeId::from_raw(12),
            environment,
        });
        assert_eq!(live, 1);
        assert_eq!(kept, Environment::EMPTY);
        assert!(levels.is_empty());
    }

    #[test]
    fn a_use_past_sixty_two_keeps_everything_from_sixty_three_on() {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 70);
        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut environment, uses(&[5, 64]));
        assert_eq!(
            collection.finish(|_, _| {}).objects,
            70 + 1 + 7,
            "every cell, and thunks 5 and 63 on"
        );
        assert_eq!(level_at(&heap, environment, 5), Some(5));
        assert_eq!(level_at(&heap, environment, 62), None);
        assert!((63..70).all(|index| level_at(&heap, environment, index) == Some(index)));
    }

    #[test]
    fn a_cell_is_walked_past_at_most_once_for_each_index_it_can_be_asked_for() {
        // Thunk `i` runs code that uses index `i` of one shared list of
        // `size` cells. Walking from the head each time would pass
        // `size * size / 2` cells; remembering what each cell has been
        // asked for passes each at most 64 times.
        let size: u32 = 3_000;
        let mut heap = Heap::new();
        let environment = levels(&mut heap, size);
        let table: Vec<Reach> = (0..size).map(|index| reach(uses(&[index]))).collect();
        let mut thunks: Vec<ThunkId> = (0..size)
            .map(|code| {
                let code = CodeId::from_raw(code);
                heap.allocate(ThunkState::Delayed { code, environment })
            })
            .collect();
        let mut collection = heap.collect(&table);
        for thunk in &mut thunks {
            collection.thunk(thunk);
        }
        let collected = collection.finish(|_, _| {});
        let size = u64::from(size);
        assert_eq!(collected.objects as u64, 3 * size);
        assert!(collected.cells_walked <= 64 * size, "{collected:?}");
        // The first 63 thunks ask for something new of each cell they
        // pass; the others all ask for "63 and beyond", and only the first
        // of them walks on, past every cell to the end of the list.
        assert_eq!(collected.cells_walked, (0..63).sum::<u64>() + size);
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

        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut environment, FreeVariables::ALL);
        assert_eq!(collection.finish(|_, _| {}).objects, 2);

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

        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut left, FreeVariables::ALL);
        collection.environment(&mut right, FreeVariables::ALL);
        assert_eq!(collection.finish(|_, _| {}).objects, 4, "one thunk and three cells");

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

        let mut collection = heap.collect(&EVERYTHING);
        collection.thunk(&mut closure);
        collection.thunk(&mut neutral);
        let mut reported = Vec::new();
        let live = collection.finish(|code, _| reported.push(code)).objects;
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

        let mut collection = heap.collect(&EVERYTHING);
        collection.thunk(&mut start);
        collection.thunk(&mut also_start);
        collection.thunk(&mut end);
        assert_eq!(collection.finish(|_, _| {}).objects, 1, "only the target survives");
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
        let mut collection = heap.collect(&EVERYTHING);
        for thunk in &mut thunks[3..] {
            collection.thunk(thunk);
        }
        collection.thunk(&mut indirection);
        assert_eq!(collection.finish(|_, _| {}).objects, 5);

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
        let mut collection = heap.collect(&EVERYTHING);
        collection.thunk(&mut last);
        assert_eq!(collection.finish(|_, _| {}).objects, 1);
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
        let mut collection = heap.collect(&EVERYTHING);
        collection.thunk(&mut early);
        let live = collection.finish(|_, collection| collection.thunk(&mut late)).objects;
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
        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut environment, FreeVariables::ALL);
        assert_eq!(collection.finish(|_, _| {}).objects, 500_001);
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
            let mut collection = heap.collect(&EVERYTHING);
            collection.environment(environment, FreeVariables::ALL);
            assert_eq!(collection.finish(|_, _| {}).objects, 2);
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

        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut environment, FreeVariables::ALL);
        assert_eq!(collection.finish(|_, _| {}).objects, 2_000);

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
        let mut collection = heap.collect(&EVERYTHING);
        collection.environment(&mut environment, FreeVariables::ALL);
        assert_eq!(collection.finish(|_, _| {}).objects, 2);
        assert_eq!((heap.thunks.as_ptr(), heap.cells.as_ptr()), home);
    }

    #[test]
    fn collecting_with_no_roots_empties_the_heap() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        heap.bind(Environment::EMPTY, thunk);
        assert_eq!(heap.collect(&EVERYTHING).finish(|_, _| {}).objects, 0);
        assert_eq!(heap.objects(), 0);
    }
}
