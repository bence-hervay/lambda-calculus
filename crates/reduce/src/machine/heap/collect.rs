//! Copying garbage collection.
//!
//! The collector copies everything reachable from the roots into a second
//! set of arenas, packed together. Its cost is proportional to what
//! survives. It follows Cheney's algorithm: the second arena of thunks
//! doubles as the queue of thunks whose references still point into the
//! first one, so no recursion is needed. Cells are copied as the lists they
//! belong to are walked, as below, each beside one word that the walks
//! need, and are moved back to the arena they came from at the end.
//!
//! What becomes of the copied thunks depends on how many there are. If at
//! most half of the heap survived, they are moved back to the start of the
//! arena they came from. That is one sequential copy on top of the
//! scattered one that found them, and it buys that the machine goes on
//! allocating in the same memory: the second arena need only be as large
//! as the survivors, and nothing new is asked of the allocator once the
//! first has reached its working size. If more survived, the two arenas
//! change places instead. Moving that much back would cost more than it
//! saves, since the second arena had to grow to nearly the size of the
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
//! The heap does not know what code does, only that thunks refer to it and,
//! from a [`FreeVariableTable`], which bindings it can look up. While
//! copying, the collector reports every piece of code a surviving thunk
//! refers to, and whoever owns the code may answer by naming further roots.

use super::Heap;
use super::list::{Cell, Environment, ListId};
use super::thunk::{NormalForm, Thunk, ThunkId, Traced};
use crate::machine::code::{Code, CodeId, FreeVariableTable, FreeVariables};

/// What a collection kept, and what it cost beyond copying it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Collected {
    /// The number of objects that survived.
    pub(crate) objects: usize,
    /// The number of times a walk along a list went on past a cell: at
    /// most one for each index that each surviving cell can be asked for.
    pub(crate) cells_walked: u64,
}

/// A cell copied by a collection, and what has been asked of the list from
/// it on, as the indices that code running in that list uses. Its binding
/// has been traced if the first is asked for, and its link if any other is;
/// a reference not traced still names an object of the old heap. The two
/// are side by side because a walk reads them together.
#[derive(Clone, Copy, Debug)]
pub(super) struct CopiedCell {
    cell: Cell,
    demanded: FreeVariables,
}

impl CopiedCell {
    /// The cell as the heap keeps it once the collection is over: a
    /// reference that was never traced names nothing that survives, a
    /// binding no code can look up or the rest of a list that nothing
    /// reads.
    fn into_cell(self) -> Cell {
        let Self { cell, demanded } = self;
        Cell {
            thunk: if demanded.includes_first() { cell.thunk } else { ThunkId::HOLE.to_raw() },
            next: if demanded.under_binder() == FreeVariables::NONE {
                ListId::EMPTY.to_raw()
            } else {
                cell.next
            },
        }
    }
}

/// A collection in progress. Hand it every root, then call
/// [`finish`](Self::finish); any handle not passed through here is invalid
/// afterwards.
pub(crate) struct Collection<'heap> {
    heap: &'heap mut Heap,
    /// The program the thunks run, and the free variables of its code.
    code: &'heap Code,
    free_variables: &'heap mut FreeVariableTable,
    thunks: Vec<Thunk>,
    cells: Vec<CopiedCell>,
    /// The number of times a walk went on past a cell.
    cells_walked: u64,
    /// Never longer than `thunks`: see [`Heap::normal_forms`].
    normal_forms: Vec<NormalForm>,
    /// The copied thunks before this position refer only to copies.
    scanned_thunks: usize,
}

impl Heap {
    /// Starts a collection of a heap whose thunks run `code`, whose free
    /// variables `free_variables` gives. The table must have been
    /// [prepared](FreeVariableTable::prepare) for the code.
    pub(crate) fn collect<'heap>(
        &'heap mut self,
        code: &'heap Code,
        free_variables: &'heap mut FreeVariableTable,
    ) -> Collection<'heap> {
        let mut thunks = std::mem::take(&mut self.spare_thunks);
        let mut cells = std::mem::take(&mut self.spare_cells);
        let mut normal_forms = std::mem::take(&mut self.spare_normal_forms);
        thunks.clear();
        cells.clear();
        normal_forms.clear();
        thunks.extend([Thunk::UNUSED, Thunk::HOLE]);
        // Every walk stops at the empty list.
        cells.push(CopiedCell { cell: Cell::EMPTY_LIST, demanded: FreeVariables::ALL });
        // The hole stays where it is.
        self.thunks[ThunkId::HOLE.position()] = Thunk::forward_to(ThunkId::HOLE);
        // The cells left behind are not read as lists again: they are
        // overwritten by the survivors or put aside until the next
        // collection clears them.
        self.cells[0] = Cell::MOVED_EMPTY_LIST;
        Collection {
            heap: self,
            code,
            free_variables,
            thunks,
            cells,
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

    /// Keeps a thunk that is being evaluated, and updates the handle to its
    /// new place. Until its evaluation updates it, such a thunk stands for
    /// the work in progress, and the code and environment it was delayed
    /// with are the evaluation's: kept, they would keep everything they
    /// mention for as long as the evaluation runs, which for the program
    /// itself is the whole run. So the copy holds nothing.
    ///
    /// Nothing can need the thunk's value before the update: its evaluation
    /// cannot reach it, because what a thunk's code and environment reach
    /// was all made before the thunk, or by evaluations that start from
    /// there. Every thunk being evaluated must be passed here before
    /// anything is [traced](Self::trace).
    pub(crate) fn evaluating(&mut self, thunk: &mut ThunkId) {
        let copy = self.move_thunk(*thunk);
        debug_assert!(copy.position() >= self.scanned_thunks, "nothing has been traced yet");
        self.thunks[copy.position()] = Thunk::EVALUATING;
        *thunk = copy;
    }

    /// Keeps the bindings of an environment that `code` can look up, and
    /// updates the handle to its new place.
    pub(crate) fn environment(&mut self, environment: &mut Environment, code: CodeId) {
        let uses = self.free_variables.of(self.code, code);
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
            let (code, free_variables) = (self.code, &mut *self.free_variables);
            match self.thunks[position].traced(|traced| free_variables.of(code, traced)) {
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
            let copied = &mut self.cells[position];
            let before = copied.demanded;
            if uses.is_within(before) {
                break;
            }
            copied.demanded = before.union(uses);
            let Cell { thunk, next } = copied.cell;
            if uses.includes_first() && !before.includes_first() {
                let thunk = ThunkId::from_raw(thunk).expect("a copied cell holds a thunk");
                self.cells[position].cell.thunk = self.move_thunk(thunk).to_raw();
            }
            uses = uses.under_binder();
            if uses == FreeVariables::NONE {
                break;
            }
            walked += 1;
            cell = if before.under_binder() == FreeVariables::NONE {
                let next = self.move_list(ListId::from_raw(next));
                self.cells[position].cell.next = next.to_raw();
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

    /// Copies all of `spine`, as [`demand`](Self::demand) does when every
    /// binding is used, and returns the copy of its first cell.
    ///
    /// Only spines are copied whole and only here, and no environment
    /// shares a cell with a spine, so a copied cell of a spine has had all
    /// of the spine from it on copied already: the walk stops at the first.
    #[inline(always)]
    fn demand_all(&mut self, spine: ListId) -> ListId {
        let Some(first) = self.copy_whole(spine) else {
            return self.copied(spine);
        };
        let mut cell = first;
        let mut walked = 0;
        loop {
            walked += 1;
            let mut copy = self.cells[cell.position()].cell;
            let thunk = ThunkId::from_raw(copy.thunk).expect("a spine holds thunks");
            copy.thunk = self.move_thunk(thunk).to_raw();
            let next = ListId::from_raw(copy.next);
            let copied_next = self.copy_whole(next);
            copy.next = copied_next.unwrap_or_else(|| self.copied(next)).to_raw();
            self.cells[cell.position()].cell = copy;
            match copied_next {
                Some(next) => cell = next,
                None => break,
            }
        }
        self.cells_walked += walked;
        first
    }

    /// Copies the cell at the head of `list` as one all of whose list is
    /// needed, if it has not been copied yet, and returns where.
    #[inline(always)]
    fn copy_whole(&mut self, list: ListId) -> Option<ListId> {
        let old = &mut self.heap.cells[list.position()];
        if old.thunk == 0 {
            return None;
        }
        let destination = ListId::new(self.cells.len());
        self.cells.push(CopiedCell { cell: *old, demanded: FreeVariables::ALL });
        *old = Cell { thunk: 0, next: destination.to_raw() };
        Some(destination)
    }

    /// Where the head of `list`, which has been copied whole, was copied to.
    fn copied(&self, list: ListId) -> ListId {
        let copy = ListId::from_raw(self.heap.cells[list.position()].next);
        debug_assert_eq!(self.cells[copy.position()].demanded, FreeVariables::ALL, "a spine");
        copy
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
        // What is left in the heap's arenas is garbage and forwarding
        // markers. The survivors take its place, at the positions their
        // handles already name.
        self.heap.cells.clear();
        self.heap.cells.extend(self.cells.iter().map(|copied| copied.into_cell()));
        self.heap.spare_cells = self.cells;
        if self.thunks.len() <= self.heap.thunks.len() / Self::MOVED_BACK_UP_TO_ONE_IN {
            refill(&mut self.heap.thunks, &self.thunks);
            refill(&mut self.heap.normal_forms, &self.normal_forms);
            self.heap.spare_thunks = self.thunks;
            self.heap.spare_normal_forms = self.normal_forms;
        } else {
            self.heap.spare_thunks = std::mem::replace(&mut self.heap.thunks, self.thunks);
            self.heap.spare_normal_forms =
                std::mem::replace(&mut self.heap.normal_forms, self.normal_forms);
        }
        Collected { objects: self.heap.objects(), cells_walked: self.cells_walked }
    }

    /// The thunks that survive are moved back into the arena they came from
    /// if they are at most this fraction of what it held; otherwise the
    /// arena they were copied into becomes the heap's.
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
        self.cells.push(CopiedCell { cell: *old, demanded: FreeVariables::NONE });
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

    /// The code the thunks of a test run, as far as a collection sees it:
    /// the code at position `i` has the free variables at `i` of the table.
    struct Program {
        code: Code,
        free_variables: FreeVariableTable,
    }

    impl Program {
        fn new(free_variables: &[FreeVariables]) -> Self {
            Self {
                code: Code::default(),
                free_variables: FreeVariableTable::knowing(free_variables),
            }
        }

        /// Code at every position the tests use that can look up every
        /// binding, so that the collector keeps them all.
        fn everything() -> Self {
            Self::new(&[FreeVariables::ALL; 16])
        }

        fn collect<'heap>(&'heap mut self, heap: &'heap mut Heap) -> Collection<'heap> {
            heap.collect(&self.code, &mut self.free_variables)
        }
    }

    /// Code that can look up every binding, in [`Program::everything`].
    const EVERY_BINDING: CodeId = CodeId::from_raw(0);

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
            let mut program = Program::everything();
            let mut collection = program.collect(&mut heap);
            collection.environment(&mut environment, EVERY_BINDING);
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
        let mut program = Program::new(&[uses(&[0, 2])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, CodeId::from_raw(0));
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

        let mut program = Program::new(&[uses(&[2]), uses(&[1])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut left, CodeId::from_raw(0));
        collection.environment(&mut right, CodeId::from_raw(1));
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
        let mut table = [FreeVariables::ALL; 16];
        table[11] = uses(&[0, 2]);
        table[12] = FreeVariables::NONE;
        // A thunk over three bindings, collected alone: the heap after, the
        // thunk, what survived and the environment it kept.
        let collected = |state: fn(Environment) -> ThunkState| {
            let mut heap = Heap::new();
            let environment = levels(&mut heap, 3);
            let mut thunk = heap.allocate(state(environment));
            let mut program = Program::new(&table);
            let mut collection = program.collect(&mut heap);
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
    fn a_use_past_sixty_one_keeps_everything_from_sixty_two_on() {
        let mut heap = Heap::new();
        let mut environment = levels(&mut heap, 70);
        let mut program = Program::new(&[uses(&[5, 64])]);
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, CodeId::from_raw(0));
        assert_eq!(
            collection.finish(|_, _| {}).objects,
            70 + 1 + 8,
            "every cell, and thunks 5 and 62 on"
        );
        assert_eq!(level_at(&heap, environment, 5), Some(5));
        assert_eq!(level_at(&heap, environment, 61), None);
        assert!((62..70).all(|index| level_at(&heap, environment, index) == Some(index)));
    }

    #[test]
    fn a_cell_is_walked_past_at_most_once_for_each_index_it_can_be_asked_for() {
        // Thunk `i` runs code that uses index `i` of one shared list of
        // `size` cells. Walking from the head each time would pass
        // `size * size / 2` cells; remembering what each cell has been
        // asked for passes each at most 63 times.
        let size: u32 = 3_000;
        let mut heap = Heap::new();
        let environment = levels(&mut heap, size);
        let table: Vec<FreeVariables> = (0..size).map(|index| uses(&[index])).collect();
        let mut thunks: Vec<ThunkId> = (0..size)
            .map(|code| {
                let code = CodeId::from_raw(code);
                heap.allocate(ThunkState::Delayed { code, environment })
            })
            .collect();
        let mut program = Program::new(&table);
        let mut collection = program.collect(&mut heap);
        for thunk in &mut thunks {
            collection.thunk(thunk);
        }
        let collected = collection.finish(|_, _| {});
        let size = u64::from(size);
        assert_eq!(collected.objects as u64, 3 * size);
        assert!(collected.cells_walked <= 63 * size, "{collected:?}");
        // The first 62 thunks ask for something new of each cell they
        // pass; the others all ask for "62 and beyond", and only the first
        // of them walks on, past every cell to the end of the list.
        assert_eq!(collected.cells_walked, (0..62).sum::<u64>() + size);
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

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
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

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut left, EVERY_BINDING);
        collection.environment(&mut right, EVERY_BINDING);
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

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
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

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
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
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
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
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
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
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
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
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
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
            let mut program = Program::everything();
            let mut collection = program.collect(heap);
            collection.environment(environment, EVERY_BINDING);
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
    fn thunks_that_are_most_of_their_arena_are_not_moved_back_and_cells_always_are() {
        let mut heap = Heap::new();
        let mut environment = Environment::EMPTY;
        for level in 0..1_000 {
            let kept = variable(&mut heap, level);
            environment = heap.bind(environment, kept);
        }
        let before = (heap.thunks.as_ptr(), heap.cells.as_ptr());
        assert!(heap.spare_thunks.capacity() == 0 && heap.spare_cells.capacity() == 0);

        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 2_000);

        // The arena of thunks the heap had is now the spare one, as it was,
        // and the heap's thunks live in the one they were copied into. The
        // cells are back where they were.
        assert_eq!(heap.spare_thunks.as_ptr(), before.0);
        assert_ne!(heap.thunks.as_ptr(), before.0);
        assert_eq!(heap.cells.as_ptr(), before.1);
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
        let mut program = Program::everything();
        let mut collection = program.collect(&mut heap);
        collection.environment(&mut environment, EVERY_BINDING);
        assert_eq!(collection.finish(|_, _| {}).objects, 2);
        assert_eq!((heap.thunks.as_ptr(), heap.cells.as_ptr()), home);
    }

    #[test]
    fn collecting_with_no_roots_empties_the_heap() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        heap.bind(Environment::EMPTY, thunk);
        assert_eq!(Program::everything().collect(&mut heap).finish(|_, _| {}).objects, 0);
        assert_eq!(heap.objects(), 0);
    }
}
