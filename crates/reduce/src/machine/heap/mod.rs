//! The machine's memory: thunks, and the lists that link them.
//!
//! Both kinds of object have a fixed size and live in their own arena,
//! addressed by 32-bit handles. Nothing here is aware of what the machine is
//! doing; the heap only allocates, reads, writes and collects.
//!
//! The normal forms of thunks that have been read back are kept beside
//! them, in a table by the thunk's position that takes memory a chunk of
//! positions at a time, only where a thunk has one. Read-back at the end of
//! a long run records the normal forms of a few thunks far into the heap,
//! and an arena as long as the last of them would have been cleared, and
//! its pages taken from the system, for the sake of a handful of entries.
//!
//! The objects that survived the last collection are old, and those made
//! since young; see [`CollectionPolicy`](crate::machine::CollectionPolicy).
//! Cells never change once made, so an old cell refers only to old objects,
//! and so does an old thunk until it is written: every write to an old
//! thunk is remembered, and a collection of the young objects starts from
//! those thunks beside the machine's roots.
//!
//! What lost: the cells of spines in an arena of their own, which a
//! collection could copy without the word of demand an environment's cell
//! needs and without writing them back. It saved read-back 1.3% of its
//! instructions and 8.5% of its cache misses, but the number of objects
//! that the machine checks at every beta-step then sums three lengths, and
//! every other workload paid about 1.3% more instructions for it.

mod collect;
mod jumps;
mod list;
mod thunk;

use lambda_term::{Depth, Index, TermId};

use super::chunked::ChunkedTable;
use super::code::CodeId;

pub(crate) use self::collect::Collection;
use self::collect::CopiedCell;
use self::jumps::{FAR, Jumps};
use self::list::{Cell, ListId};
pub(crate) use self::list::{Environment, Spine};
use self::thunk::{Contents, NormalForm, Thunk, Walked};
pub(crate) use self::thunk::{TAG_BITS, ThunkId, ThunkState, Value};

/// The heap of a machine.
pub(crate) struct Heap {
    thunks: Vec<Thunk>,
    cells: Vec<Cell>,
    /// The normal form of the thunk at the same position in `thunks`, for
    /// the thunks that have one, and [`NormalForm::UNKNOWN`] for the others.
    /// Nothing is allocated for it until the first thunk has been read back.
    normal_forms: ChunkedTable<NormalForm>,
    /// The arenas a collection copies the survivors into, kept from one
    /// collection to the next. While no more than half of the heap
    /// survives, the survivors are moved back afterwards and these stay as
    /// small as the most that ever survived: the machine goes on allocating
    /// in the memory it was already using, and once it has reached its
    /// working size it stops asking the allocator for any. Cells are always
    /// moved back, since a copied cell carries more than a cell.
    spare_thunks: Vec<Thunk>,
    spare_cells: Vec<CopiedCell>,
    /// The table a collection writes the normal forms of the survivors
    /// into, empty but for the chunks it keeps for use again.
    spare_normal_forms: ChunkedTable<NormalForm>,
    /// The thunks before this position are old: they survived the last
    /// collection that was told to [`promote`](Self::promote) them. The two
    /// that every heap has are always old.
    old_thunks: usize,
    /// The cells before this position are old.
    old_cells: usize,
    /// The old thunks written since the last collection, some more than
    /// once: the only old objects that can refer to young ones.
    remembered: Vec<ThunkId>,
    /// Jumps down the lists that lookups have reached far into.
    jumps: Jumps,
}

/// What an environment says about a variable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Binding {
    /// The variable is bound to this thunk.
    Bound(ThunkId),
    /// The environment binds fewer variables than the index reaches past.
    /// The variable is bound outside all of them, where it has this index.
    Outside(Index),
}

/// The size of a heap at some moment, to return to later.
#[derive(Clone, Copy)]
pub(crate) struct HeapMark {
    thunks: usize,
    cells: usize,
}

impl Heap {
    pub(crate) fn new() -> Self {
        // What `clear` leaves.
        Self {
            thunks: vec![Thunk::UNUSED, Thunk::HOLE],
            cells: vec![Cell::EMPTY_LIST],
            normal_forms: ChunkedTable::new(NormalForm::UNKNOWN),
            spare_thunks: Vec::new(),
            spare_cells: Vec::new(),
            spare_normal_forms: ChunkedTable::new(NormalForm::UNKNOWN),
            old_thunks: Self::FIXED_THUNKS,
            old_cells: Self::FIXED_CELLS,
            remembered: Vec::new(),
            jumps: Jumps::new(),
        }
    }

    /// The thunks every heap has, at the start of its arena: one that no
    /// handle names, and the hole.
    const FIXED_THUNKS: usize = 2;
    /// The cells every heap has: the empty list.
    const FIXED_CELLS: usize = 1;

    /// Empties the heap for a new run and keeps its memory, the arenas a
    /// collection copies into included, so that the run allocates where the
    /// last one did.
    pub(crate) fn clear(&mut self) {
        self.thunks.clear();
        self.thunks.extend([Thunk::UNUSED, Thunk::HOLE]);
        self.cells.clear();
        self.cells.push(Cell::EMPTY_LIST);
        self.normal_forms.clear();
        self.jumps.clear();
        self.forget_generations();
    }

    /// Makes every object young but the fixed ones.
    fn forget_generations(&mut self) {
        self.old_thunks = Self::FIXED_THUNKS;
        self.old_cells = Self::FIXED_CELLS;
        self.remembered.clear();
    }

    /// Makes every object old: the next collection of the young objects
    /// leaves them where they are. Called after a collection, when every
    /// object has survived it.
    pub(crate) fn promote(&mut self) {
        self.old_thunks = self.thunks.len();
        self.old_cells = self.cells.len();
        debug_assert!(self.remembered.is_empty(), "a collection forgets what it remembered");
    }

    /// Notes that `thunk` has been written, which may make an old thunk
    /// refer to young objects.
    #[inline(always)]
    fn written(&mut self, thunk: ThunkId) {
        if thunk.position() < self.old_thunks {
            self.remembered.push(thunk);
        }
    }

    /// Where the arenas are and how much each can hold. The arena a
    /// collection copies thunks into may become the heap's, so those two
    /// are given in order of address.
    #[cfg(test)]
    pub(crate) fn arenas(&self) -> [(usize, usize); 4] {
        use crate::machine::arena;
        let (first, second) = (arena(&self.thunks), arena(&self.spare_thunks));
        [first.min(second), first.max(second), arena(&self.cells), arena(&self.spare_cells)]
    }

    /// The number of objects allocated and not yet reclaimed: all but the
    /// two thunks and the cell that every heap has.
    pub(crate) fn objects(&self) -> usize {
        self.thunks.len() + self.cells.len() - 3
    }

    /// Creates a thunk in the given state.
    pub(crate) fn allocate(&mut self, state: ThunkState) -> ThunkId {
        let thunk = ThunkId::new(self.thunks.len());
        self.thunks.push(Thunk::new(state));
        thunk
    }

    /// Follows indirections from `thunk` to the thunk that actually holds
    /// the computation or its value. Every other operation on a thunk expects
    /// a resolved handle.
    #[inline]
    pub(crate) fn resolve(&mut self, thunk: ThunkId) -> ThunkId {
        match self.thunks[thunk.position()].indirection() {
            None => thunk,
            Some(target) => self.resolve_chain(thunk, target),
        }
    }

    /// The slow path of [`resolve`](Self::resolve): walks to the end of the
    /// chain and points its start straight at the end, so that the walk is
    /// not repeated.
    #[cold]
    fn resolve_chain(&mut self, start: ThunkId, first: ThunkId) -> ThunkId {
        let mut target = first;
        while let Some(next) = self.thunks[target.position()].indirection() {
            target = next;
        }
        if target != first {
            self.thunks[start.position()].redirect(target);
            self.written(start);
        }
        target
    }

    /// Makes `thunk` an indirection to `target`: from now on it has whatever
    /// value `target` has. Both handles must be resolved.
    pub(crate) fn redirect(&mut self, thunk: ThunkId, target: ThunkId) {
        debug_assert_ne!(thunk, target, "a thunk cannot defer to itself");
        self.thunks[thunk.position()].redirect(target);
        self.written(thunk);
    }

    /// [`resolve`](Self::resolve) and [`state`](Self::state) together:
    /// the thunk at the end of the indirections from `thunk`, and its state.
    /// When there are none, which is almost always, the thunk is read once.
    #[inline]
    pub(crate) fn resolve_state(&mut self, thunk: ThunkId) -> (ThunkId, ThunkState) {
        match self.thunks[thunk.position()].contents() {
            Contents::State(state) => (thunk, state),
            Contents::Indirection(target) => {
                let resolved = self.resolve_chain(thunk, target);
                (resolved, self.state(resolved))
            }
        }
    }

    /// The state of a resolved thunk.
    #[inline]
    pub(crate) fn state(&self, thunk: ThunkId) -> ThunkState {
        self.thunks[thunk.position()].state()
    }

    /// Records the value a delayed thunk evaluated to.
    pub(crate) fn update(&mut self, thunk: ThunkId, value: Value) {
        self.thunks[thunk.position()].set_state(ThunkState::Evaluated(value));
        self.written(thunk);
    }

    /// Makes `thunk` a delayed computation again: of `code` in
    /// `environment`, which stands for what it was being evaluated to.
    pub(crate) fn suspend(&mut self, thunk: ThunkId, code: CodeId, environment: Environment) {
        self.thunks[thunk.position()].set_state(ThunkState::Delayed { code, environment });
        self.written(thunk);
    }

    /// The full normal form of a resolved thunk and the depth it was read
    /// back at, if that has happened.
    pub(crate) fn normal_form(&self, thunk: ThunkId) -> Option<(Depth, TermId)> {
        self.normal_forms.get(thunk.position()).get()
    }

    /// The thunks that have a normal form, each with the depth it was read
    /// back at and the normal form.
    pub(crate) fn normal_forms(&self) -> impl Iterator<Item = (ThunkId, Depth, TermId)> + '_ {
        (1..self.thunks.len()).filter_map(|position| {
            let thunk = ThunkId::new(position);
            self.normal_form(thunk).map(|(depth, term)| (thunk, depth, term))
        })
    }

    /// Caches the full normal form of a resolved thunk.
    pub(crate) fn record_normal_form(&mut self, thunk: ThunkId, depth: Depth, term: TermId) {
        self.normal_forms.set(thunk.position(), NormalForm::new(depth, term));
    }

    /// The environment that binds one more variable, innermost, to `thunk`.
    pub(crate) fn bind(&mut self, environment: Environment, thunk: ThunkId) -> Environment {
        Environment::from_list(self.prepend(environment.list(), thunk))
    }

    /// What the variable with the given index is bound to.
    ///
    /// The cost is the number of bindings passed on the way, and never more
    /// than the environment has: an index that reaches past all of them is
    /// answered at the end of the list, however far past it reaches.
    pub(crate) fn lookup(&self, environment: Environment, index: Index) -> Binding {
        let mut cell = self.cells[environment.list().position()];
        for passed in 0..index.get() {
            // Only the empty list links to a position outside the heap.
            let Some(&next) = self.cells.get(cell.next as usize) else {
                return Binding::Outside(Index::new(index.get() - passed));
            };
            cell = next;
        }
        match ThunkId::from_raw(cell.thunk) {
            Some(thunk) => Binding::Bound(thunk),
            None => Binding::Outside(Index::ZERO),
        }
    }

    /// What the variable with the given index is bound to, as
    /// [`lookup`](Self::lookup) says, in a number of steps logarithmic in
    /// the index once it is [`FAR`]: the first such lookup into a list
    /// fills the jumps of its cells, once each.
    #[inline]
    pub(crate) fn find(&mut self, environment: Environment, index: Index) -> Binding {
        if index.get() < FAR {
            self.lookup(environment, index)
        } else {
            self.find_far(environment, index).0
        }
    }

    /// [`find`](Self::find) by the jumps, whatever the index, and the
    /// number of links it followed.
    #[inline(never)]
    fn find_far(&mut self, environment: Environment, index: Index) -> (Binding, u32) {
        let found = self.jumps.find(&self.cells, environment.list(), index);
        let binding = if found.beyond > 0 {
            Binding::Outside(Index::new(found.beyond))
        } else {
            match ThunkId::from_raw(self.cells[found.position].thunk) {
                Some(thunk) => Binding::Bound(thunk),
                None => Binding::Outside(Index::ZERO),
            }
        };
        (binding, found.links)
    }

    /// The spine with one more argument at the end.
    pub(crate) fn push_argument(&mut self, spine: Spine, thunk: ThunkId) -> Spine {
        Spine::from_list(self.prepend(spine.list(), thunk))
    }

    /// The last argument of a spine and the spine before it, or `None` if
    /// there are no arguments.
    pub(crate) fn last_argument(&self, spine: Spine) -> Option<(ThunkId, Spine)> {
        let cell = self.cells[spine.list().position()];
        let thunk = ThunkId::from_raw(cell.thunk)?;
        Some((thunk, Spine::from_list(ListId::from_raw(cell.next))))
    }

    /// Remembers the current size of the heap.
    pub(crate) fn mark(&self) -> HeapMark {
        HeapMark { thunks: self.thunks.len(), cells: self.cells.len() }
    }

    /// Whether `thunk` was allocated after `mark` was taken.
    pub(crate) fn allocated_since(&self, mark: HeapMark, thunk: ThunkId) -> bool {
        thunk.position() >= mark.thunks
    }

    /// Discards everything allocated since `mark`. The caller guarantees that
    /// nothing older refers to it.
    pub(crate) fn release(&mut self, mark: HeapMark) {
        debug_assert!(
            mark.thunks >= self.old_thunks && mark.cells >= self.old_cells,
            "no collection since the mark"
        );
        self.thunks.truncate(mark.thunks);
        self.cells.truncate(mark.cells);
        // A later thunk at the same position must not inherit a normal form,
        // nor a later cell a jump.
        self.normal_forms.truncate(mark.thunks);
        self.jumps.truncate(mark.cells);
    }

    /// The number of thunk positions, the two that every heap has
    /// included: a bound on every thunk's position.
    pub(crate) fn thunk_positions(&self) -> usize {
        self.thunks.len()
    }

    /// Walks from `thunk` one step: calls `visit` with every thunk it
    /// refers to, through its environment, its spine or as an indirection,
    /// and returns its code, if it has some. A list cell is passed once in
    /// a walk: `cells_seen` marks the cells passed, and a list is followed
    /// only up to the first cell passed before, whose tail has been
    /// visited already.
    pub(crate) fn walk(
        &self,
        thunk: ThunkId,
        cells_seen: &mut Vec<bool>,
        mut visit: impl FnMut(ThunkId),
    ) -> Option<CodeId> {
        if cells_seen.len() < self.cells.len() {
            cells_seen.resize(self.cells.len(), false);
        }
        let (code, list) = match self.thunks[thunk.position()].walked() {
            Walked::Code { code, list } => (Some(code), list),
            Walked::List(list) => (None, list),
            Walked::Thunk(target) => {
                visit(target);
                return None;
            }
            Walked::Nothing => return None,
        };
        let mut position = list.position();
        loop {
            let cell = self.cells[position];
            let Some(bound) = ThunkId::from_raw(cell.thunk) else { break };
            if std::mem::replace(&mut cells_seen[position], true) {
                break;
            }
            visit(bound);
            position = cell.next as usize;
        }
        code
    }

    /// Renumbers the code of every thunk and the normal forms beside them,
    /// for a program and a store that have been compacted: every thunk
    /// must refer to code that `code` renumbers.
    pub(crate) fn renumber(
        &mut self,
        mut code: impl FnMut(CodeId) -> CodeId,
        mut term: impl FnMut(TermId) -> TermId,
    ) {
        for thunk in &mut self.thunks {
            thunk.renumber_code(&mut code);
        }
        for position in 1..self.thunks.len() {
            if let Some((depth, normal_form)) = self.normal_forms.get(position).get() {
                self.normal_forms.set(position, NormalForm::new(depth, term(normal_form)));
            }
        }
    }

    fn prepend(&mut self, list: ListId, thunk: ThunkId) -> ListId {
        let extended = ListId::new(self.cells.len());
        self.cells.push(Cell { thunk: thunk.to_raw(), next: list.to_raw() });
        extended
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::Level;

    use super::*;
    use crate::machine::code::CodeId;

    fn variable(heap: &mut Heap, level: u32) -> ThunkId {
        heap.allocate(ThunkState::Evaluated(Value::Neutral {
            level: Level::new(level),
            spine: Spine::EMPTY,
        }))
    }

    #[test]
    fn environments_are_indexed_from_the_innermost_binding() {
        let mut heap = Heap::new();
        let outer = variable(&mut heap, 0);
        let middle = variable(&mut heap, 1);
        let inner = variable(&mut heap, 2);
        let mut environment = Environment::EMPTY;
        for thunk in [outer, middle, inner] {
            environment = heap.bind(environment, thunk);
        }
        assert_eq!(heap.lookup(environment, Index::new(0)), Binding::Bound(inner));
        assert_eq!(heap.lookup(environment, Index::new(1)), Binding::Bound(middle));
        assert_eq!(heap.lookup(environment, Index::new(2)), Binding::Bound(outer));
    }

    #[test]
    fn a_variable_past_the_environment_is_bound_outside_it() {
        let mut heap = Heap::new();
        let inner = variable(&mut heap, 1);
        let outer = variable(&mut heap, 0);
        let environment = heap.bind(Environment::EMPTY, outer);
        let environment = heap.bind(environment, inner);
        assert_eq!(heap.lookup(environment, Index::new(1)), Binding::Bound(outer));
        // The first variable the environment does not bind is the innermost
        // of those outside it, and so on outwards.
        assert_eq!(heap.lookup(environment, Index::new(2)), Binding::Outside(Index::ZERO));
        assert_eq!(heap.lookup(environment, Index::new(3)), Binding::Outside(Index::new(1)));
        assert_eq!(heap.lookup(environment, Index::new(9)), Binding::Outside(Index::new(7)));
        assert_eq!(
            heap.lookup(environment, Index::MAX),
            Binding::Outside(Index::new(Index::MAX.get() - 2)),
            "found at the end of two bindings, not after two billion steps"
        );
        // The empty environment binds nothing: every index is its own.
        for index in [Index::ZERO, Index::new(1), Index::new(5), Index::MAX] {
            assert_eq!(heap.lookup(Environment::EMPTY, index), Binding::Outside(index));
        }
    }

    /// Checks that every index up to `reach`, and a few far past it, is
    /// found by the jumps where walking the list finds it.
    #[track_caller]
    fn finds_agree(heap: &mut Heap, environment: Environment, reach: u32) {
        let far = [reach + 1, reach + 2, 2 * reach + 5, Index::MAX.get()];
        for index in (0..=reach).chain(far).map(Index::new) {
            let walked = heap.lookup(environment, index);
            assert_eq!(heap.find(environment, index), walked, "index {index:?}");
            assert_eq!(heap.find_far(environment, index).0, walked, "index {index:?} by jumps");
        }
    }

    #[test]
    fn a_far_variable_is_found_where_walking_the_list_finds_it() {
        let mut heap = Heap::new();
        let mut environment = Environment::EMPTY;
        let mut branches = Vec::new();
        for level in 0..600 {
            let thunk = variable(&mut heap, level);
            environment = heap.bind(environment, thunk);
            // Lists that share this one's cells below their own.
            if level % 97 == 0 {
                let other = variable(&mut heap, 1000 + level);
                branches.push((heap.bind(environment, other), level + 2));
            }
        }
        branches.push((environment, 600));
        branches.push((Environment::EMPTY, 0));
        // Found in an order that fills some lists from the middle.
        for &(branch, length) in branches.iter().rev().chain(&branches) {
            finds_agree(&mut heap, branch, length);
        }
    }

    #[test]
    fn a_released_cell_leaves_no_jump_to_the_cell_made_in_its_place() {
        let mut heap = Heap::new();
        let base = (0..100).fold(Environment::EMPTY, |environment, level| {
            let thunk = variable(&mut heap, level);
            heap.bind(environment, thunk)
        });
        let mark = heap.mark();
        let long = (0..300).fold(base, |environment, level| {
            let thunk = variable(&mut heap, 100 + level);
            heap.bind(environment, thunk)
        });
        finds_agree(&mut heap, long, 400);
        heap.release(mark);
        // The same positions again, in lists of other lengths.
        let short = (0..40).fold(Environment::EMPTY, |environment, level| {
            let thunk = variable(&mut heap, 500 + level);
            heap.bind(environment, thunk)
        });
        let other = (0..260).fold(short, |environment, level| {
            let thunk = variable(&mut heap, 600 + level);
            heap.bind(environment, thunk)
        });
        finds_agree(&mut heap, other, 300);
        finds_agree(&mut heap, base, 100);
    }

    #[test]
    fn a_far_variable_is_found_in_logarithmically_many_links() {
        let mut heap = Heap::new();
        let size: u32 = 1 << 20;
        let environment = (0..size).fold(Environment::EMPTY, |environment, level| {
            let thunk = variable(&mut heap, level);
            heap.bind(environment, thunk)
        });
        let mut most = 0;
        for index in (0..size).step_by(997).chain([size - 1, size, size + 1]) {
            let (binding, links) = heap.find_far(environment, Index::new(index));
            assert_eq!(binding, heap.lookup(environment, Index::new(index)));
            most = most.max(links);
        }
        // Walked, the deepest takes a million links.
        assert!(most <= 3 * 20, "{most} links");
    }

    #[test]
    fn spines_hand_back_their_arguments_last_first() {
        let mut heap = Heap::new();
        let first = variable(&mut heap, 0);
        let second = variable(&mut heap, 1);
        let spine = heap.push_argument(Spine::EMPTY, first);
        let spine = heap.push_argument(spine, second);
        let (last, before) = heap.last_argument(spine).unwrap();
        assert_eq!(last, second);
        let (last, before) = heap.last_argument(before).unwrap();
        assert_eq!(last, first);
        assert_eq!(heap.last_argument(before), None);
    }

    #[test]
    fn thunks_are_updated_in_place() {
        let mut heap = Heap::new();
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(7), environment: Environment::EMPTY };
        let thunk = heap.allocate(delayed);
        assert_eq!(heap.state(thunk), delayed);
        let value = Value::Closure { body: CodeId::from_raw(8), environment: Environment::EMPTY };
        heap.update(thunk, value);
        assert_eq!(heap.state(thunk), ThunkState::Evaluated(value));
    }

    #[test]
    fn indirections_resolve_to_the_end_of_the_chain_and_are_shortened() {
        let mut heap = Heap::new();
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(1), environment: Environment::EMPTY };
        let first = heap.allocate(delayed);
        let second = heap.allocate(delayed);
        let third = heap.allocate(delayed);
        assert_eq!(heap.resolve(first), first);

        heap.redirect(first, second);
        heap.redirect(second, third);
        assert_eq!(heap.resolve(first), third);
        assert_eq!(heap.resolve(second), third);
        assert_eq!(heap.thunks[first.position()].indirection(), Some(third), "path is compressed");

        let value = Value::Closure { body: CodeId::from_raw(2), environment: Environment::EMPTY };
        heap.update(third, value);
        let resolved = heap.resolve(first);
        assert_eq!(heap.state(resolved), ThunkState::Evaluated(value));
    }

    #[test]
    fn resolving_with_the_state_agrees_with_resolving_and_then_reading_it() {
        let mut heap = Heap::new();
        let delayed =
            ThunkState::Delayed { code: CodeId::from_raw(1), environment: Environment::EMPTY };
        let value = Value::Closure { body: CodeId::from_raw(2), environment: Environment::EMPTY };
        let neutral = Value::Neutral { level: Level::new(0), spine: Spine::EMPTY };
        let alone = heap.allocate(delayed);
        let closure = heap.allocate(ThunkState::Evaluated(value));
        let variable = heap.allocate(ThunkState::Evaluated(neutral));
        let first = heap.allocate(delayed);
        let second = heap.allocate(delayed);
        heap.redirect(first, second);
        heap.redirect(second, closure);

        for thunk in [alone, closure, variable, second, first] {
            let mut separately = Heap { thunks: heap.thunks.clone(), ..Heap::new() };
            let resolved = separately.resolve(thunk);
            let expected = (resolved, separately.state(resolved));
            assert_eq!(heap.resolve_state(thunk), expected, "thunk {}", thunk.position());
        }
        assert_eq!(heap.resolve_state(first), (closure, ThunkState::Evaluated(value)));
        assert_eq!(
            heap.thunks[first.position()].indirection(),
            Some(closure),
            "path is compressed"
        );
    }

    #[test]
    fn a_normal_form_belongs_to_the_thunk_it_was_recorded_for() {
        let term = |raw: u32| TermId::from_raw(std::num::NonZeroU32::new(raw).unwrap());
        let mut heap = Heap::new();
        let thunks: Vec<ThunkId> = (0..6).map(|level| variable(&mut heap, level)).collect();
        assert!(thunks.iter().all(|&thunk| heap.normal_form(thunk).is_none()));

        heap.record_normal_form(thunks[3], Depth::new(2), term(40));
        heap.record_normal_form(thunks[1], Depth::ZERO, term(41));
        assert_eq!(heap.normal_form(thunks[3]), Some((Depth::new(2), term(40))));
        assert_eq!(heap.normal_form(thunks[1]), Some((Depth::ZERO, term(41))));
        for other in [0, 2, 4, 5] {
            assert_eq!(heap.normal_form(thunks[other]), None, "thunk {other}");
        }

        // A new value for the thunk leaves its normal form alone; a second
        // reading replaces it.
        let value = Value::Closure { body: CodeId::from_raw(8), environment: Environment::EMPTY };
        heap.update(thunks[3], value);
        assert_eq!(heap.normal_form(thunks[3]), Some((Depth::new(2), term(40))));
        heap.record_normal_form(thunks[3], Depth::new(5), term(42));
        assert_eq!(heap.normal_form(thunks[3]), Some((Depth::new(5), term(42))));
    }

    #[test]
    fn a_normal_form_far_into_the_heap_takes_one_chunk_of_the_table() {
        let term = TermId::from_raw(std::num::NonZeroU32::new(9).unwrap());
        let mut heap = Heap::new();
        let chunk = ChunkedTable::<NormalForm>::CHUNK;
        let count = 50 * chunk;
        let thunks: Vec<ThunkId> = (0..count).map(|_| variable(&mut heap, 0)).collect();
        let (last, before) = (thunks[count - 1], thunks[count - 2]);
        heap.record_normal_form(last, Depth::new(3), term);
        heap.record_normal_form(before, Depth::new(3), term);
        assert_eq!(heap.normal_forms.chunks_in_use(), 1);
        assert_eq!(heap.normal_form(last), Some((Depth::new(3), term)));
        assert!(thunks[..count - 2].iter().all(|&thunk| heap.normal_form(thunk).is_none()));
    }

    #[test]
    fn a_thunk_allocated_after_a_release_has_no_normal_form() {
        let term = TermId::from_raw(std::num::NonZeroU32::new(9).unwrap());
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 0);
        heap.record_normal_form(kept, Depth::new(1), term);
        let mark = heap.mark();
        let temporary = variable(&mut heap, 1);
        heap.record_normal_form(temporary, Depth::new(1), term);
        heap.release(mark);

        let reused = variable(&mut heap, 2);
        assert_eq!(reused, temporary, "the position is used again");
        assert_eq!(heap.normal_form(reused), None);
        assert_eq!(heap.normal_form(kept), Some((Depth::new(1), term)));
    }

    #[test]
    fn releasing_a_mark_discards_later_allocations() {
        let mut heap = Heap::new();
        let kept = variable(&mut heap, 0);
        let environment = heap.bind(Environment::EMPTY, kept);
        let mark = heap.mark();
        assert_eq!(heap.objects(), 2);
        let temporary = variable(&mut heap, 1);
        heap.bind(environment, temporary);
        assert_eq!(heap.objects(), 4);
        heap.release(mark);
        assert_eq!(heap.objects(), 2);
        assert_eq!(heap.lookup(environment, Index::ZERO), Binding::Bound(kept));
    }
}
