//! The machine's memory: thunks, and the lists that link them.
//!
//! Both kinds of object have a fixed size and live in their own arena,
//! addressed by 32-bit handles. Nothing here is aware of what the machine is
//! doing; the heap only allocates, reads, writes and collects.
//!
//! The normal forms of thunks that have been read back are kept in a third
//! arena, beside the thunks they belong to, which is only as long as the
//! last thunk that has one.

mod collect;
mod list;
mod thunk;

use lambda_term::{Depth, Index, TermId};

pub(crate) use self::collect::Collection;
use self::list::{Cell, ListId};
pub(crate) use self::list::{Environment, Spine};
use self::thunk::{NormalForm, Thunk};
pub(crate) use self::thunk::{TAG_BITS, ThunkId, ThunkState, Value};

/// The heap of a machine.
pub(crate) struct Heap {
    thunks: Vec<Thunk>,
    cells: Vec<Cell>,
    /// The normal form of the thunk at the same position in `thunks`, for
    /// the thunks that have one. Shorter than `thunks` as a rule, and empty
    /// until the first thunk has been read back: a thunk past the end has
    /// no normal form yet.
    normal_forms: Vec<NormalForm>,
    /// The arenas a collection copies the survivors into, kept from one
    /// collection to the next. While no more than half of the heap
    /// survives, the survivors are moved back afterwards and these stay as
    /// small as the most that ever survived: the machine goes on allocating
    /// in the memory it was already using, and once it has reached its
    /// working size it stops asking the allocator for any.
    spare_thunks: Vec<Thunk>,
    spare_cells: Vec<Cell>,
    spare_normal_forms: Vec<NormalForm>,
}

/// The size of a heap at some moment, to return to later.
#[derive(Clone, Copy)]
pub(crate) struct HeapMark {
    thunks: usize,
    cells: usize,
}

impl Heap {
    pub(crate) fn new() -> Self {
        Self {
            thunks: vec![Thunk::UNUSED],
            cells: vec![Cell::EMPTY_LIST],
            normal_forms: Vec::new(),
            spare_thunks: Vec::new(),
            spare_cells: Vec::new(),
            spare_normal_forms: Vec::new(),
        }
    }

    /// The number of objects allocated and not yet reclaimed.
    pub(crate) fn objects(&self) -> usize {
        self.thunks.len() + self.cells.len() - 2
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
    fn resolve_chain(&mut self, start: ThunkId, mut target: ThunkId) -> ThunkId {
        while let Some(next) = self.thunks[target.position()].indirection() {
            target = next;
        }
        self.thunks[start.position()].redirect(target);
        target
    }

    /// Makes `thunk` an indirection to `target`: from now on it has whatever
    /// value `target` has. Both handles must be resolved.
    pub(crate) fn redirect(&mut self, thunk: ThunkId, target: ThunkId) {
        debug_assert_ne!(thunk, target, "a thunk cannot defer to itself");
        self.thunks[thunk.position()].redirect(target);
    }

    /// The state of a resolved thunk.
    #[inline]
    pub(crate) fn state(&self, thunk: ThunkId) -> ThunkState {
        self.thunks[thunk.position()].state()
    }

    /// Records the value a delayed thunk evaluated to.
    pub(crate) fn update(&mut self, thunk: ThunkId, value: Value) {
        self.thunks[thunk.position()].set_state(ThunkState::Evaluated(value));
    }

    /// The full normal form of a resolved thunk and the depth it was read
    /// back at, if that has happened.
    pub(crate) fn normal_form(&self, thunk: ThunkId) -> Option<(Depth, TermId)> {
        self.normal_forms.get(thunk.position()).copied().and_then(NormalForm::get)
    }

    /// Caches the full normal form of a resolved thunk.
    pub(crate) fn record_normal_form(&mut self, thunk: ThunkId, depth: Depth, term: TermId) {
        let position = thunk.position();
        if self.normal_forms.len() <= position {
            self.normal_forms.resize(position + 1, NormalForm::UNKNOWN);
        }
        self.normal_forms[position] = NormalForm::new(depth, term);
    }

    /// The environment that binds one more variable, innermost, to `thunk`.
    pub(crate) fn bind(&mut self, environment: Environment, thunk: ThunkId) -> Environment {
        Environment::from_list(self.prepend(environment.list(), thunk))
    }

    /// What the variable with the given index is bound to.
    ///
    /// # Panics
    ///
    /// Panics if the environment binds too few variables, which compiled code
    /// never causes.
    pub(crate) fn lookup(&self, environment: Environment, index: Index) -> ThunkId {
        let mut cell = self.cells[environment.list().position()];
        for _ in 0..index.get() {
            cell = self.cells[cell.next as usize];
        }
        ThunkId::from_raw(cell.thunk).expect("every variable in compiled code is bound")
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

    /// Discards everything allocated since `mark`. The caller guarantees that
    /// nothing older refers to it.
    pub(crate) fn release(&mut self, mark: HeapMark) {
        self.thunks.truncate(mark.thunks);
        self.cells.truncate(mark.cells);
        // A later thunk at the same position must not inherit a normal form.
        self.normal_forms.truncate(mark.thunks);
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
        assert_eq!(heap.lookup(environment, Index::new(0)), inner);
        assert_eq!(heap.lookup(environment, Index::new(1)), middle);
        assert_eq!(heap.lookup(environment, Index::new(2)), outer);
    }

    #[test]
    #[should_panic(expected = "every variable in compiled code is bound")]
    fn looking_past_the_environment_is_a_bug() {
        let mut heap = Heap::new();
        let thunk = variable(&mut heap, 0);
        let environment = heap.bind(Environment::EMPTY, thunk);
        heap.lookup(environment, Index::new(1));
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
        // The table ends at the last thunk that has a normal form.
        assert_eq!(heap.normal_forms.len(), thunks[3].position() + 1);

        // A new value for the thunk leaves its normal form alone; a second
        // reading replaces it.
        let value = Value::Closure { body: CodeId::from_raw(8), environment: Environment::EMPTY };
        heap.update(thunks[3], value);
        assert_eq!(heap.normal_form(thunks[3]), Some((Depth::new(2), term(40))));
        heap.record_normal_form(thunks[3], Depth::new(5), term(42));
        assert_eq!(heap.normal_form(thunks[3]), Some((Depth::new(5), term(42))));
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
        assert_eq!(heap.lookup(environment, Index::ZERO), kept);
    }
}
