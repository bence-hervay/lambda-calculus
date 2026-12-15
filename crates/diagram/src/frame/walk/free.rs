//! The free occurrences of a term, by de Bruijn index.
//!
//! The stem of a free occurrence runs up out of the term to a binder that
//! only the place of the term decides, so a term whose picture is not
//! drawn pixel by pixel still has to say how many stems leave it for each
//! binder above it: so many for index 0, so many for index 1, and so on.
//!
//! A list is a map of entries and a shift: the entries are kept by
//! their index as it was when they were written, and the index of an
//! entry in the list is that number less the shift. An abstraction binds
//! index 0 and lowers the rest by one, which is the map of its body with
//! the shift one more: the entry of index 0 is written below the shift
//! then, and no longer in the list. So a chain of abstractions shares the
//! one map at its bottom, and an application whose part has no free
//! variable shares the map of the other part.
//!
//! An application both of whose parts have free variables puts the
//! entries of the shorter list into the map of the longer, which it takes
//! over when no other term still needs it and copies otherwise. An entry
//! is put into a map at least twice as large as the one it was in, so a
//! term whose lists go through no copy writes each entry a number of
//! times that grows only with the logarithm of the term: the body of a
//! long chain of bindings, whose list holds every binding that the
//! definitions below refer to, takes the few entries of each definition
//! rather than being written again for every binding.
//!
//! # Kept only while needed
//!
//! A list is as long as the binders above the term that it refers to, and
//! in a term with many bindings, as a machine's shared form has, the lists
//! of most subterms are long: kept for every subterm, they would take the
//! square of the bindings. So none is kept for long. [`FreeLists::bound`]
//! works them out in one pass bottom-up to find how many occurrences each
//! abstraction binds, which is all the summaries keep of them, and drops
//! each list once every term above it has its own. The walk asks
//! [`FreeLists::list`] for the lists of the few subterms it draws whole,
//! which are narrower than an output pixel and so have short lists, and
//! keeps those for one frame.

use std::collections::BTreeMap;
use std::rc::Rc;

use lambda_term::{Index, Node, TermId, TermStore, TermTable};

/// One entry of a list: an index as it was written, and how many
/// occurrences it stands for, modulo 2⁶⁴.
type Entry = (u32, u64);

/// The entries of lists, by index as written.
type Entries = BTreeMap<u32, u64>;

/// The free occurrences of one term: a map of entries, which other lists
/// may share, and a shift.
#[derive(Clone, Debug, Default)]
pub(super) struct FreeList {
    /// The entries, or `None` for a closed term. Those written below the
    /// shift are of binders the term lies inside, and not in the list.
    entries: Option<Rc<Entries>>,
    /// How much lower every index is than as it was written.
    shift: u32,
}

impl PartialEq for FreeList {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for FreeList {}

impl FreeList {
    /// The list of a closed term.
    pub(super) const EMPTY: Self = Self { entries: None, shift: 0 };

    /// The entries of the list, as they were written.
    fn live(&self) -> impl Iterator<Item = (u32, u64)> + '_ {
        self.entries.iter().flat_map(|entries| entries.range(self.shift..)).map(|(&k, &c)| (k, c))
    }

    /// The entries the list holds in memory: those in it, and those of
    /// binders it lies inside that its map still holds.
    pub(super) fn len(&self) -> usize {
        self.entries.as_ref().map_or(0, |entries| entries.len())
    }

    /// Whether the term has no free variable.
    pub(super) fn is_empty(&self) -> bool {
        self.live().next().is_none()
    }

    /// The list of a variable of `index`: one occurrence of it.
    fn variable(index: Index) -> Self {
        Self { entries: Some(Rc::new(Entries::from([(index.get(), 1)]))), shift: 0 }
    }

    /// The list of an abstraction over a body whose list this is, and the
    /// number of occurrences the abstraction binds, modulo 2⁶⁴.
    fn abstraction(self) -> (Self, u64) {
        let Self { entries, shift } = self;
        let bound = entries.as_ref().and_then(|entries| entries.get(&shift)).copied();
        let lowered = Self { entries, shift: shift + 1 };
        let lowered = if lowered.is_empty() { Self::EMPTY } else { lowered };
        (lowered, bound.unwrap_or(0))
    }

    /// The list of an application of a function whose list is `function`
    /// to an argument whose list is `argument`, and the number of entries
    /// written: those of the shorter list, put into the map of the longer,
    /// and those of the longer if it has to be copied first, being shared.
    fn application(function: Self, argument: Self) -> (Self, u64) {
        if argument.is_empty() {
            return (function, 0);
        }
        if function.is_empty() {
            return (argument, 0);
        }
        let (mut longer, shorter) = if function.len() >= argument.len() {
            (function, argument)
        } else {
            (argument, function)
        };
        let mut written = 0;
        let shift = longer.shift;
        let entries = longer.entries.as_mut().expect("a list with entries has a map");
        if Rc::get_mut(entries).is_none() {
            // Shared: copied, without the entries of binders it lies in.
            let copy: Entries = entries.range(shift..).map(|(&k, &c)| (k, c)).collect();
            written += copy.len() as u64;
            *entries = Rc::new(copy);
        }
        let map = Rc::get_mut(entries).expect("not shared, or just copied");
        for (index, count) in shorter.live() {
            let count_here = map.entry(index - shorter.shift + shift).or_insert(0);
            *count_here = count_here.wrapping_add(count);
            written += 1;
        }
        (longer, written)
    }

    /// The entries of the list: every index with a free occurrence, in
    /// increasing order, and its number of occurrences modulo 2⁶⁴.
    pub(super) fn iter(&self) -> impl Iterator<Item = (Index, u64)> + '_ {
        let shift = self.shift;
        self.live().map(move |(index, count)| (Index::new(index - shift), count))
    }
}

/// Works out the free lists of terms when they are needed, and keeps
/// those the walk asks for during one frame.
#[derive(Clone, Debug, Default)]
pub(super) struct FreeLists {
    /// The lists of the pass under way.
    pass: TermTable<FreeList>,
    /// The lists kept for the frame.
    kept: TermTable<FreeList>,
    /// How many terms of the pass above each term still need its list.
    waiting: TermTable<u32>,
    /// The terms met by the visit under way.
    seen: TermTable<()>,
    /// The terms of a visit, in the order their lists are worked out.
    order: Vec<TermId>,
    /// The terms still to be visited.
    stack: Vec<(TermId, bool)>,
    /// The entries held by the lists of the pass.
    held: u64,
    /// The entries held by the lists kept for the frame.
    held_for_frame: u64,
    /// The most entries held at once.
    peak: u64,
    /// The entries written, over every list ever worked out.
    written: u64,
}

impl FreeLists {
    /// Nothing worked out yet.
    pub(super) const fn new() -> Self {
        Self {
            pass: TermTable::new(),
            kept: TermTable::new(),
            waiting: TermTable::new(),
            seen: TermTable::new(),
            order: Vec::new(),
            stack: Vec::new(),
            held: 0,
            held_for_frame: 0,
            peak: 0,
            written: 0,
        }
    }

    /// The entries written, over every list worked out so far.
    #[cfg(test)]
    pub(super) const fn written(&self) -> u64 {
        self.written
    }

    /// The most entries held at once, by the lists of a pass still needed
    /// and those kept for a frame.
    pub(super) const fn peak(&self) -> u64 {
        self.peak
    }

    /// The entries the lists kept for the frame hold.
    #[cfg(test)]
    pub(super) const fn held_for_frame(&self) -> u64 {
        self.held_for_frame
    }

    /// The bytes the lists held and the scratch space take.
    pub(super) fn bytes(&self) -> usize {
        let held = usize::try_from(self.held + self.held_for_frame).unwrap_or(usize::MAX);
        let tables = (self.pass.len() + self.kept.len()) * size_of::<FreeList>()
            + self.waiting.len() * size_of::<u32>()
            + (self.pass.index_cells()
                + self.kept.index_cells()
                + self.waiting.index_cells()
                + self.seen.index_cells())
                * 4;
        held.saturating_mul(size_of::<Entry>())
            + tables
            + self.order.capacity() * size_of::<TermId>()
            + self.stack.capacity() * size_of::<(TermId, bool)>()
    }

    /// Forgets the lists kept for the frame and keeps the memory.
    pub(super) fn clear(&mut self) {
        self.kept.clear();
        self.held_for_frame = 0;
    }

    /// Calls `bound` with every abstraction of the terms below `root` that
    /// `needs` holds for and the number of occurrences it binds, once
    /// each, parts first, and with the abstractions among their parts with
    /// free variables. A closed term `needs` does not hold for is not
    /// visited. No list is kept: each is dropped once every term above it
    /// in the pass has its own, so the lists held at once are those of the
    /// terms whose parents are still to come.
    pub(super) fn bound(
        &mut self,
        store: &TermStore,
        root: TermId,
        needs: impl Fn(TermId) -> bool,
        bound: impl FnMut(TermId, u64),
    ) {
        if !needs(root) {
            return;
        }
        let visits = |term: TermId| needs(term) || store.free_depth(term).get() > 0;
        let kept = std::mem::take(&mut self.kept);
        self.pass(store, root, &visits, &kept, bound);
        self.kept = kept;
    }

    /// The list of `term`, which is kept for the frame. The lists of its
    /// parts are worked out as [`bound`](Self::bound) works them out,
    /// those kept for the frame being taken as they are, and are not kept:
    /// the walk asks for the lists of subterms it draws whole, which are
    /// short, and those of their parts can be as long, and as many, as
    /// the binders inside them.
    pub(super) fn list(&mut self, store: &TermStore, term: TermId) -> &FreeList {
        self.kept.attach(store);
        if !self.kept.contains(term) {
            let kept = std::mem::take(&mut self.kept);
            let unknown = |term: TermId| store.free_depth(term).get() > 0 && !kept.contains(term);
            let list = self.pass(store, term, &unknown, &kept, |_, _| {});
            self.kept = kept;
            self.held_for_frame += list.len() as u64;
            self.peak = self.peak.max(self.held + self.held_for_frame);
            self.kept.insert(term, list);
        }
        self.kept.get(term).expect("worked out above")
    }

    /// Works out the lists of the terms below `root` that `visits` holds
    /// for, parts first, taking those of other terms from `kept` or as
    /// closed; calls `bound` for every abstraction among them; drops each
    /// list once every term above it in the pass has its own, and returns
    /// that of `root`.
    fn pass(
        &mut self,
        store: &TermStore,
        root: TermId,
        visits: &impl Fn(TermId) -> bool,
        kept: &TermTable<FreeList>,
        mut bound: impl FnMut(TermId, u64),
    ) -> FreeList {
        self.pass.attach(store);
        self.pass.clear();
        self.held = 0;
        self.waiting.attach(store);
        self.waiting.clear();
        let Self { seen, stack, order, waiting, .. } = self;
        visit(store, root, visits, (seen, stack, order), Some(waiting));
        let order = std::mem::take(&mut self.order);
        for &term in &order {
            let (list, bound_here) = match store.node(term) {
                Node::Var(index) => (FreeList::variable(index), None),
                Node::Abs(body) => {
                    let (list, bound) = self.part_list(body, visits, kept).abstraction();
                    (list, Some(bound))
                }
                Node::App(function, argument) => {
                    let function = self.part_list(function, visits, kept);
                    let argument = self.part_list(argument, visits, kept);
                    let (list, written) = FreeList::application(function, argument);
                    self.written += written;
                    (list, None)
                }
            };
            if let Some(count) = bound_here {
                bound(term, count);
            }
            self.held += list.len() as u64;
            self.peak = self.peak.max(self.held + self.held_for_frame);
            self.pass.insert(term, list);
        }
        self.order = order;
        self.order.clear();
        // Nothing waits for the root.
        let list = self.pass.insert(root, FreeList::EMPTY).unwrap_or(FreeList::EMPTY);
        self.pass.clear();
        self.held = 0;
        list
    }

    /// The list of `part`, for a term of the pass above it: taken from the
    /// lists of the pass if no other term above it still needs it, and
    /// shared with them otherwise; from those kept for the frame if the
    /// pass does not visit it, or closed if it is in neither.
    fn part_list(
        &mut self,
        part: TermId,
        visits: &impl Fn(TermId) -> bool,
        kept: &TermTable<FreeList>,
    ) -> FreeList {
        if !visits(part) {
            return kept.get(part).cloned().unwrap_or(FreeList::EMPTY);
        }
        let waiting = self.waiting.get(part).copied().unwrap_or(1) - 1;
        self.waiting.insert(part, waiting);
        if waiting > 0 {
            return self.pass.get(part).cloned().unwrap_or(FreeList::EMPTY);
        }
        let list = self.pass.insert(part, FreeList::EMPTY).unwrap_or(FreeList::EMPTY);
        self.held -= list.len() as u64;
        list
    }
}

/// Puts the terms below `root` that `visits` holds for in `order`, parts
/// first, each once, and counts in `waiting`, if given, how many of them
/// lie directly above each, a part used twice counted twice.
fn visit(
    store: &TermStore,
    root: TermId,
    visits: &impl Fn(TermId) -> bool,
    (seen, stack, order): (&mut TermTable<()>, &mut Vec<(TermId, bool)>, &mut Vec<TermId>),
    mut waiting: Option<&mut TermTable<u32>>,
) {
    if !visits(root) {
        return;
    }
    seen.attach(store);
    seen.clear();
    stack.clear();
    stack.push((root, false));
    while let Some((term, expanded)) = stack.pop() {
        if expanded {
            order.push(term);
            continue;
        }
        // A term is expanded once, when it is first taken from the stack:
        // its parts then come out before it does, and in a graph without
        // cycles a part met again has come out already.
        if seen.insert(term, ()).is_some() {
            continue;
        }
        stack.push((term, true));
        // The function comes out first and the argument just before the
        // application: in a chain of bindings `(λ. body) definition` the
        // list of a definition is then held only while its binding is
        // worked out, not while the whole body is.
        let (function, argument) = halves(store, term);
        for part in [argument, function].into_iter().flatten() {
            if !visits(part) {
                continue;
            }
            if let Some(waiting) = waiting.as_deref_mut() {
                let count = waiting.get(part).copied().unwrap_or(0) + 1;
                waiting.insert(part, count);
            }
            if !seen.contains(part) {
                stack.push((part, false));
            }
        }
    }
}

/// The body of an abstraction, or the function and the argument of an
/// application.
fn halves(store: &TermStore, term: TermId) -> (Option<TermId>, Option<TermId>) {
    match store.node(term) {
        Node::Var(_) => (None, None),
        Node::Abs(body) => (Some(body), None),
        Node::App(function, argument) => (Some(function), Some(argument)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(list: &FreeList) -> Vec<(u32, u64)> {
        list.iter().map(|(index, count)| (index.get(), count)).collect()
    }

    fn variable(index: u32) -> FreeList {
        FreeList::variable(Index::new(index))
    }

    #[test]
    fn an_abstraction_binds_index_zero_and_lowers_the_rest_without_writing() {
        let (both, _) = FreeList::application(variable(0), variable(2));
        assert_eq!(entries(&both), [(0, 1), (2, 1)]);
        let (inner, bound) = both.clone().abstraction();
        assert_eq!((entries(&inner), bound), (vec![(1, 1)], 1));
        assert!(Rc::ptr_eq(inner.entries.as_ref().unwrap(), both.entries.as_ref().unwrap()));
        let (outer, bound) = inner.abstraction();
        assert_eq!((entries(&outer), bound), (vec![(0, 1)], 0));
        let (closed, bound) = outer.abstraction();
        assert_eq!((entries(&closed), bound), (vec![], 1));
        assert!(closed.is_empty());
        assert_eq!(closed.len(), 0, "a closed term's list holds nothing");
    }

    #[test]
    fn an_application_adds_the_counts_of_equal_indices_and_shares_a_closed_part() {
        let (left, _) = FreeList::application(variable(1), variable(3));
        let (right, _) = FreeList::application(variable(3), variable(1));
        let (both, written) = FreeList::application(left, right);
        assert_eq!(entries(&both), [(1, 2), (3, 2)]);
        assert_eq!((both.len(), written), (2, 2));
        assert_eq!(FreeList::application(both.clone(), FreeList::EMPTY), (both.clone(), 0));
        assert_eq!(FreeList::application(FreeList::EMPTY, both.clone()), (both, 0));
    }

    #[test]
    fn the_shorter_list_goes_into_the_map_of_the_longer_which_is_copied_only_if_shared() {
        let mut long = variable(0);
        for index in 1..8 {
            let written;
            (long, written) = FreeList::application(long, variable(index));
            assert_eq!(written, 1, "the variable's entry, put into the list so far");
        }
        let (copied, written) = FreeList::application(variable(5), long.clone());
        assert_eq!(written, 8 + 1, "the longer list copied, being shared, and one entry put in");
        let (taken, written) = FreeList::application(variable(5), long);
        assert_eq!(written, 1, "the longer list taken over");
        assert_eq!(copied, taken);
        let expected: Vec<(u32, u64)> =
            (0..8).map(|index| (index, if index == 5 { 2 } else { 1 })).collect();
        assert_eq!(entries(&taken), expected);
    }

    #[test]
    fn lists_with_different_shifts_merge_by_their_indices() {
        let (body, _) = FreeList::application(variable(0), variable(4));
        // λ. 0 4 has index 3 free, with a shift of one.
        let (lowered, _) = body.abstraction();
        let (merged, _) = FreeList::application(lowered.clone(), variable(2));
        assert_eq!(entries(&merged), [(2, 1), (3, 1)]);
        let (merged, _) = FreeList::application(variable(3), lowered.clone());
        assert_eq!(entries(&merged), [(3, 2)]);
        // Into a longer list of no shift.
        let (two, _) = FreeList::application(variable(1), variable(5));
        let (three, _) = FreeList::application(two, variable(6));
        let (merged, written) = FreeList::application(lowered, three);
        assert_eq!(entries(&merged), [(1, 1), (3, 1), (5, 1), (6, 1)]);
        assert_eq!(written, 1, "only the entry in the list, not that of the binder above");
    }

    /// `(λ. (λ. … (λ. b) Dₙ …) D₂) D₁`, each `Dᵢ` the variables of every
    /// binding above it applied to one another, the way a machine's shared
    /// form chains its bindings: the lists of the chain are as long as the
    /// bindings above, the square of them in all.
    fn chain(store: &mut TermStore, bindings: u32) -> TermId {
        let mut term = store.var(Index::new(0));
        for level in (0..bindings).rev() {
            let mut definition = store.var(Index::new(level.saturating_sub(1)));
            for index in (0..level.saturating_sub(1)).rev() {
                let next = store.var(Index::new(index));
                definition = store.app(definition, next);
            }
            let binding = store.abs(term);
            term = store.app(binding, definition);
        }
        term
    }

    #[test]
    fn the_lists_of_a_chain_of_bindings_are_held_one_at_a_time() {
        for bindings in [100_u32, 200, 400] {
            let mut store = TermStore::new();
            let term = chain(&mut store, bindings);
            let mut lists = FreeLists::new();
            let mut binds = 0;
            lists.bound(&store, term, |_| true, |_, count| binds += count);
            // Every binding is used by every definition below it, and the
            // innermost variable by nothing but its own binder.
            let uses = u64::from(bindings) * u64::from(bindings - 1) / 2;
            assert!(binds >= uses, "{binds} < {uses}");
            // The entries written grow with the square, as the occurrences
            // do, and those held at once with the bindings alone.
            assert!(lists.written() >= uses / 2, "{}", lists.written());
            assert!(lists.peak() <= 4 * u64::from(bindings), "{bindings}: {}", lists.peak());
            assert_eq!(lists.held + lists.held_for_frame(), 0, "nothing is kept after a pass");
        }
    }

    /// `(λ. (λ. … (λ. 0) Dₙ …) D₂) D₁`, each `Dᵢ` a use of the binding
    /// just above it and one of a binding halfway up: the bindings that
    /// the definitions below a binding use above it are half those above
    /// it.
    fn sparse_chain(store: &mut TermStore, bindings: u32) -> TermId {
        let mut term = store.var(Index::new(0));
        for level in (0..bindings).rev() {
            let definition = if level == 0 {
                let zero = store.var(Index::new(0));
                store.abs(zero)
            } else {
                let (above, halfway) = (Index::new(0), Index::new(level - 1 - (level - 1) / 2));
                let (above, halfway) = (store.var(above), store.var(halfway));
                store.app(above, halfway)
            };
            let binding = store.abs(term);
            term = store.app(binding, definition);
        }
        term
    }

    #[test]
    fn a_chain_of_bindings_writes_the_entries_of_its_definitions_not_those_of_its_body() {
        for bindings in [1_000_u32, 4_000, 16_000] {
            let mut store = TermStore::new();
            let term = sparse_chain(&mut store, bindings);
            let mut lists = FreeLists::new();
            let mut binds = 0;
            lists.bound(&store, term, |_| true, |_, count| binds += count);
            // Two uses a definition but the first, and one in the body:
            // the first definition, `λ. 0`, is the innermost binding too,
            // and a distinct abstraction is counted once.
            assert_eq!(binds, 2 * u64::from(bindings) - 1);
            // The body of the chain below a binding uses half the bindings
            // above it: written again for every binding, that would be a
            // sixteenth of the square of the bindings.
            assert!(lists.written() <= 4 * u64::from(bindings), "{}", lists.written());
            assert!(lists.peak() <= 2 * u64::from(bindings) + 8, "{}", lists.peak());
        }
    }

    /// A frame holds the lists of the subterms it draws whole, each for
    /// the stems it draws from them, so what it holds is in proportion to
    /// its own steps; what the measure holds, to the bindings.
    #[test]
    fn a_frame_of_a_chain_of_bindings_holds_lists_in_proportion_to_the_bindings_and_its_steps() {
        use crate::testing::dimensions;
        use crate::{Framing, Height, Layouter, PictureFormat, Rendering, Style};
        for bindings in [100_u32, 200, 400] {
            let mut store = TermStore::new();
            let term = chain(&mut store, bindings);
            for frame in [dimensions(64, 36), dimensions(1920, 1080)] {
                let framing = Framing::bands(frame, None, Height::new(1));
                let rendering = Rendering::of(PictureFormat::Pgm).with_framing(framing).unwrap();
                let mut layouter = Layouter::new(Style::Standard);
                layouter.picture(&store, term, rendering).unwrap();
                let held = layouter.frame_memory().free_entries;
                let steps = layouter.metrics().frame_steps;
                let bound = 4 * u64::from(bindings) + 2 * steps;
                assert!(held <= bound, "{bindings} in {frame}: {held} > {bound}");
            }
        }
    }

    #[test]
    fn a_list_asked_for_is_worked_out_with_its_parts_and_kept_for_the_frame() {
        let mut store = TermStore::new();
        let one = store.var(Index::new(1));
        let zero = store.var(Index::new(0));
        let application = store.app(one, zero);
        let abstraction = store.abs(application);
        let mut lists = FreeLists::new();
        assert_eq!(entries(lists.list(&store, abstraction)), [(0, 1)]);
        assert_eq!(entries(lists.list(&store, application)), [(0, 1), (1, 1)]);
        let written = lists.written();
        lists.list(&store, abstraction);
        lists.list(&store, application);
        assert_eq!(lists.written(), written, "both kept for the frame");
        let closed = store.abs(zero);
        assert!(lists.list(&store, closed).is_empty());
        assert!(lists.held_for_frame() > 0);
        lists.clear();
        assert_eq!(lists.held_for_frame(), 0);
    }
}
