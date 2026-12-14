//! Which bindings of its environment a piece of code uses.

use lambda_term::Index;

use super::{Code, CodeId, Head, HeadKind, Instruction};
use crate::machine::chunked::ChunkedTable;

/// The de Bruijn indices below 62 free in a piece of code, one bit each,
/// and whether any index from 62 on is free too. Which of those are, a
/// [`FreeVariableTable`] says as [`FarVariables`]: together the two are
/// exact at every depth.
///
/// The collector keeps of an environment only the bindings that the code
/// running in it can look up. Most code looks up only bindings near it,
/// and its set stays one word. A copied cell remembers in this form what
/// has been asked of the list from it on, the far bit saying only that the
/// list was gone into past the cell for far indices, so that its link
/// stays.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FreeVariables(u64);

impl FreeVariables {
    /// The number of indices that each have a bit of their own.
    pub(crate) const EXACT: u32 = 62;

    /// The bits of the indices below [`EXACT`](Self::EXACT).
    const NEAR: u64 = (1 << Self::EXACT) - 1;

    /// The bit that says some index from [`EXACT`](Self::EXACT) on is free.
    const FAR: u64 = 1 << Self::EXACT;

    /// No free variables: closed code.
    pub(crate) const NONE: Self = Self(0);

    /// Index zero alone: the first binding of a list.
    pub(crate) const FIRST: Self = Self(1);

    /// What a cell that the collector went past for far indices
    /// remembers: that some index from [`EXACT`](Self::EXACT) on was asked
    /// for.
    pub(crate) const PASSED: Self = Self(Self::FAR);

    /// Every index, as a spine needs: all its arguments are used.
    pub(crate) const ALL: Self = Self(Self::NEAR | Self::FAR);

    /// The variable with this index, if it is below
    /// [`EXACT`](Self::EXACT); for another, only that there is one.
    pub(crate) const fn variable(index: Index) -> Self {
        let index = index.get();
        Self(if index < Self::EXACT { 1 << index } else { Self::FAR })
    }

    /// The variables free in either.
    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every index below [`EXACT`](Self::EXACT) free here is free
    /// in `other` too, and if one from there on is, `other` has one too.
    pub(crate) const fn is_within(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Whether index zero is free: in an environment, the first binding.
    pub(crate) const fn includes_first(self) -> bool {
        self.0 & 1 == 1
    }

    /// Whether some index from [`EXACT`](Self::EXACT) on is free.
    pub(crate) const fn has_far(self) -> bool {
        self.0 & Self::FAR != 0
    }

    /// The free variables of an abstraction whose body has these: the
    /// body's index zero is its own binder, and the others are one less
    /// outside it. Read from a list instead, it is what is used of the
    /// list's rest. The far bit stays: an index 62 of the body is 61
    /// outside it, which the [`FarVariables`] bring in.
    #[must_use]
    pub(crate) const fn under_binder(self) -> Self {
        Self((self.0 & Self::NEAR) >> 1 | self.0 & Self::FAR)
    }

    /// These with the index `index`, below [`EXACT`](Self::EXACT), too.
    const fn with(self, index: u32) -> Self {
        Self(self.0 | 1 << index)
    }

    /// These, with the far bit set if `far`, and cleared otherwise.
    const fn far(self, far: bool) -> Self {
        Self(self.0 & Self::NEAR | if far { Self::FAR } else { 0 })
    }

    /// The entry a [`FreeVariableTable`] holds for these: never zero, since
    /// the top bit, which no set has, is set.
    const fn as_entry(self) -> u64 {
        self.0 | 1 << 63
    }

    /// The free variables a [`FreeVariableTable`] entry holds, unless it
    /// holds nothing yet.
    const fn from_entry(entry: u64) -> Option<Self> {
        if entry == 0 { None } else { Some(Self(entry & !(1 << 63))) }
    }
}

/// The indices from `first` to `last`, both included, all from
/// [`FreeVariables::EXACT`] on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Run {
    first: u32,
    last: u32,
}

/// The indices from [`FreeVariables::EXACT`] on free in a piece of code,
/// as the runs of a [`FreeVariableTable`] from `start` up to `end`, each
/// index taken `lowered` less: as many binders out from the code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FarVariables {
    start: u32,
    end: u32,
    lowered: u32,
}

impl FarVariables {
    /// None.
    pub(crate) const NONE: Self = Self { start: 0, end: 0, lowered: 0 };
}

/// What a piece of code uses of the list it runs in: the indices below
/// [`FreeVariables::EXACT`] and, if the far bit says there are any, those
/// from there on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Uses {
    pub(crate) near: FreeVariables,
    pub(crate) far: FarVariables,
}

impl Uses {
    /// What code with these free variables uses outside one binder, as a
    /// closure's body does of the closure's list.
    #[must_use]
    pub(crate) const fn under_binder(self) -> Self {
        let far = if self.near.has_far() {
            FarVariables { lowered: self.far.lowered + 1, ..self.far }
        } else {
            self.far
        };
        Self { near: self.near.under_binder(), far }
    }
}

/// The indices from [`FreeVariables::EXACT`] on that code uses of a list,
/// still to be reached, in order: from `next` on in the run at `run`, each
/// taken `lowered` less.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FarIndices {
    run: u32,
    end: u32,
    next: u32,
    lowered: u32,
}

/// A piece of an instruction whose free variables are part of its own.
#[derive(Clone, Copy)]
enum Part {
    /// A variable.
    Variable(Index),
    /// Code in the same scope.
    Code(CodeId),
    /// The body of an abstraction: code one binder in.
    Body(CodeId),
}

/// The free variables of the instructions of one program, each found the
/// first time a collection asks for it.
///
/// A collection asks only about the code of what survives it, and most
/// runs never collect. So the table is not filled as the program is
/// compiled, which would cost every run a pass and a word for every
/// instruction, but where a collection needs it, and only that part of it
/// is allocated: a large program of which little code is still running
/// costs little.
///
/// The indices from [`FreeVariables::EXACT`] on are kept as runs of
/// consecutive indices, which code deep inside a chain of bindings mostly
/// has; an instruction whose runs are those of one of its parts shares
/// them.
///
/// The table is about one program, and a machine that is loaded with
/// another [forgets](Self::forget) it.
pub(crate) struct FreeVariableTable {
    /// For each instruction, its free variables as an
    /// [entry](FreeVariables::as_entry), or zero if they are not known yet.
    /// Memory is taken only for the chunks of instructions that have been
    /// found.
    entries: ChunkedTable<u64>,
    /// For each instruction with free variables from
    /// [`FreeVariables::EXACT`] on, where its runs are: the start in the
    /// upper half and the end in the lower. Zero for the others.
    far: ChunkedTable<u64>,
    /// The runs of every instruction that has any, each instruction's in
    /// order and apart.
    runs: Vec<Run>,
    /// The instructions whose free variables are being found, the last
    /// first.
    pending: Vec<CodeId>,
    /// The runs of the instruction being found, put together.
    scratch: Vec<Run>,
}

impl Default for FreeVariableTable {
    fn default() -> Self {
        Self {
            entries: ChunkedTable::new(0),
            far: ChunkedTable::new(0),
            runs: Vec::new(),
            pending: Vec::new(),
            scratch: Vec::new(),
        }
    }
}

impl FreeVariableTable {
    /// Forgets all it has found, to be about a new program. The memory is
    /// kept for it.
    pub(crate) fn forget(&mut self) {
        self.entries.clear();
        self.far.clear();
        self.runs.clear();
        self.pending.clear();
    }

    /// A table that knows already that the code at every position has the
    /// indices of these ranges free, for tests of what uses the table.
    #[cfg(test)]
    pub(crate) fn knowing(free_variables: &[Vec<std::ops::RangeInclusive<u32>>]) -> Self {
        let mut table = Self::default();
        for (position, ranges) in free_variables.iter().enumerate() {
            table.scratch.clear();
            let mut near = FreeVariables::NONE;
            for range in ranges {
                let (first, last) = (*range.start(), *range.end());
                for index in first..=last.min(FreeVariables::EXACT - 1) {
                    near = near.with(index);
                }
                if last >= FreeVariables::EXACT {
                    let first = first.max(FreeVariables::EXACT);
                    table.scratch.push(Run { first, last });
                }
            }
            table.store(CodeId::new(position), near, None);
        }
        table
    }

    /// The free variables of `at`, an instruction of `code`, the program the
    /// table is about.
    #[inline(always)]
    pub(crate) fn of(&mut self, code: &Code, at: CodeId) -> FreeVariables {
        match FreeVariables::from_entry(self.entry(at)) {
            Some(free) => free,
            None => self.find(code, at),
        }
    }

    /// What `at`, an instruction of `code`, uses of the list it runs in.
    #[inline(always)]
    pub(crate) fn uses(&mut self, code: &Code, at: CodeId) -> Uses {
        let near = self.of(code, at);
        let far = if near.has_far() { self.far_of(at) } else { FarVariables::NONE };
        Uses { near, far }
    }

    /// The far variables of `at`, which has some and has been found.
    fn far_of(&self, at: CodeId) -> FarVariables {
        let packed = self.far.get(at.position());
        debug_assert_ne!(packed, 0, "the far variables are found with the others");
        let (start, end) = ((packed >> 32) as u32, packed as u32);
        FarVariables { start, end, lowered: 0 }
    }

    /// What `uses` asks of a list: the indices below
    /// [`FreeVariables::EXACT`], those that the far variables have come to
    /// by being lowered among them, and the far indices left.
    pub(crate) fn split(&self, uses: Uses) -> (FreeVariables, FarIndices) {
        let FarVariables { start, end, lowered } = uses.far;
        let next = if start < end { self.runs[start as usize].first } else { 0 };
        let mut far = FarIndices { run: start, end, next, lowered };
        let mut near = uses.near.far(false);
        while far.run < far.end && far.next - far.lowered < FreeVariables::EXACT {
            let index = self.next_far(&mut far).expect("there is one");
            near = near.with(index);
        }
        (near, far)
    }

    /// The next of the far indices, the least first.
    pub(crate) fn next_far(&self, far: &mut FarIndices) -> Option<u32> {
        if far.run == far.end {
            return None;
        }
        let index = far.next - far.lowered;
        if far.next < self.runs[far.run as usize].last {
            far.next += 1;
        } else {
            far.run += 1;
            if far.run < far.end {
                far.next = self.runs[far.run as usize].first;
            }
        }
        Some(index)
    }

    /// The free variables of `at`, if they have been found.
    fn known(&self, at: CodeId) -> Option<FreeVariables> {
        FreeVariables::from_entry(self.entry(at))
    }

    /// The entry for `at`: zero if its free variables have not been found.
    #[inline(always)]
    fn entry(&self, at: CodeId) -> u64 {
        self.entries.get(at.position())
    }

    /// Records that `at` has `near` free and, from
    /// [`FreeVariables::EXACT`] on, the runs in `scratch`, sorted: those at
    /// `shared` if they are the same.
    fn store(&mut self, at: CodeId, near: FreeVariables, shared: Option<(u32, u32)>) {
        self.scratch.sort_unstable_by_key(|run| run.first);
        let mut kept = 0;
        for index in 0..self.scratch.len() {
            let run = self.scratch[index];
            if kept > 0 && run.first <= self.scratch[kept - 1].last.saturating_add(1) {
                let last = &mut self.scratch[kept - 1].last;
                *last = (*last).max(run.last);
            } else {
                self.scratch[kept] = run;
                kept += 1;
            }
        }
        self.scratch.truncate(kept);
        let near = near.far(kept > 0);
        self.entries.set(at.position(), near.as_entry());
        if kept == 0 {
            return;
        }
        let (start, end) = match shared {
            Some((start, end)) if self.runs[start as usize..end as usize] == self.scratch[..] => {
                (start, end)
            }
            _ => {
                let start = u32::try_from(self.runs.len()).expect("runs fit the table");
                self.runs.extend_from_slice(&self.scratch);
                (start, u32::try_from(self.runs.len()).expect("runs fit the table"))
            }
        };
        self.far.set(at.position(), u64::from(start) << 32 | u64::from(end));
    }

    /// Finds the free variables of `at` and of every instruction it refers
    /// to whose free variables are not known yet. Instructions refer only
    /// to instructions emitted before them, so this ends. Each is found
    /// once and looked at twice at most, so over all the collections of a
    /// run the table costs at most a few steps for each instruction of the
    /// program, and for each run of far indices, and only for those that
    /// code which survived can reach.
    #[cold]
    #[inline(never)]
    fn find(&mut self, code: &Code, at: CodeId) -> FreeVariables {
        self.pending.push(at);
        while let Some(&next) = self.pending.last() {
            if self.known(next).is_some() {
                self.pending.pop();
                continue;
            }
            let instruction = code.instruction(next);
            let waiting = self.pending.len();
            for operand in operands(instruction).into_iter().flatten() {
                if self.known(operand).is_none() {
                    self.pending.push(operand);
                }
            }
            if self.pending.len() == waiting {
                self.found(next, instruction);
                self.pending.pop();
            }
        }
        self.known(at).expect("just found")
    }

    /// Records the free variables of `at`, `instruction`, from those of
    /// its parts, which are known.
    fn found(&mut self, at: CodeId, instruction: Instruction) {
        self.scratch.clear();
        let mut near = FreeVariables::NONE;
        // The runs of a part taken as they are, which the instruction may
        // share.
        let mut shared = None;
        for part in parts(instruction).into_iter().flatten() {
            let (code, lowered) = match part {
                Part::Variable(index) => {
                    near = near.union(FreeVariables::variable(index));
                    if index.get() >= FreeVariables::EXACT {
                        self.scratch.push(Run { first: index.get(), last: index.get() });
                    }
                    continue;
                }
                Part::Code(code) => (code, false),
                Part::Body(code) => (code, true),
            };
            let free = self.known(code).expect("the operands are found first");
            if !free.has_far() {
                near = near.union(if lowered { free.under_binder() } else { free });
                continue;
            }
            let FarVariables { start, end, .. } = self.far_of(code);
            let runs = &self.runs[start as usize..end as usize];
            if lowered {
                near = near.union(free.under_binder());
                for &Run { first, last } in runs {
                    if first == FreeVariables::EXACT {
                        near = near.with(FreeVariables::EXACT - 1);
                    }
                    if last > FreeVariables::EXACT {
                        let last = if last == u32::MAX { last } else { last - 1 };
                        self.scratch
                            .push(Run { first: (first - 1).max(FreeVariables::EXACT), last });
                    }
                }
            } else {
                near = near.union(free);
                shared = Some((start, end));
                self.scratch.extend_from_slice(runs);
            }
        }
        self.store(at, near, shared);
    }
}

/// The parts of an instruction whose free variables are part of its own:
/// not closed abstractions or globals, which have none.
fn parts(instruction: Instruction) -> [Option<Part>; 2] {
    let head = |head: Head| match head.kind() {
        HeadKind::Code(function) => Part::Code(function),
        HeadKind::Variable(index) => Part::Variable(index),
    };
    match instruction {
        Instruction::Variable(index) => [Some(Part::Variable(index)), None],
        Instruction::Global(_) | Instruction::ClosedAbstraction { .. } => [None, None],
        Instruction::Abstraction { body } => [Some(Part::Body(body)), None],
        Instruction::Apply { function, argument } => {
            [Some(head(function)), Some(Part::Code(argument))]
        }
        Instruction::ApplyVariable { function, argument } => {
            [Some(head(function)), Some(Part::Variable(argument))]
        }
        Instruction::ApplyGlobal { function, .. } => [Some(head(function)), None],
        Instruction::ApplyAbstraction { function, body } => {
            [Some(head(function)), Some(Part::Body(body))]
        }
    }
}

/// The code an instruction refers to whose free variables are part of its
/// own.
fn operands(instruction: Instruction) -> [Option<CodeId>; 2] {
    parts(instruction).map(|part| match part? {
        Part::Code(code) | Part::Body(code) => Some(code),
        Part::Variable(_) => None,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use lambda_term::{TermStore, TermTree};

    use super::*;
    use crate::machine::code::compile;

    fn set(indices: &[u32]) -> FreeVariables {
        indices.iter().fold(FreeVariables::NONE, |set, &index| {
            set.union(FreeVariables::variable(Index::new(index)))
        })
    }

    /// Whether the variable `index`, below 62, is free, read through the
    /// binders one at a time as the collector reads a list.
    fn contains(set: FreeVariables, index: u32) -> bool {
        (0..index).fold(set, |set, _| set.under_binder()).includes_first()
    }

    impl FreeVariableTable {
        /// Every index free in `at`, an instruction of `code`.
        fn indices(&mut self, code: &Code, at: CodeId) -> BTreeSet<u32> {
            let Uses { near, far } = self.uses(code, at);
            let mut indices: BTreeSet<u32> =
                (0..FreeVariables::EXACT).filter(|&index| contains(near, index)).collect();
            for run in &self.runs[far.start as usize..far.end as usize] {
                indices.extend(run.first..=run.last);
            }
            indices
        }

        /// Every index that a collection asks for of a list, for `uses`.
        fn asked(&self, uses: Uses) -> BTreeSet<u32> {
            let (near, mut far) = self.split(uses);
            let mut asked: BTreeSet<u32> =
                (0..FreeVariables::EXACT).filter(|&index| contains(near, index)).collect();
            while let Some(index) = self.next_far(&mut far) {
                asked.insert(index);
            }
            asked
        }
    }

    #[test]
    fn a_set_holds_exactly_the_indices_below_sixty_two() {
        let free = set(&[0, 2, 61]);
        let used: Vec<u32> = (0..70).filter(|&index| contains(free, index)).collect();
        assert_eq!(used, [0, 2, 61]);
        assert!(!FreeVariables::NONE.includes_first());
        assert!(set(&[0, 2]).is_within(free) && !free.is_within(set(&[0, 2])));
        assert!(FreeVariables::NONE.is_within(FreeVariables::NONE));
        assert!(free.is_within(FreeVariables::ALL));
    }

    #[test]
    fn the_word_says_only_that_some_index_from_sixty_two_on_is_free() {
        let far = set(&[1, 500]);
        assert!(far.has_far() && !set(&[1, 61]).has_far());
        assert!(contains(far, 1));
        assert!((2..200).all(|index| !contains(far, index)));
        assert_eq!(set(&[62]), set(&[700]));
    }

    #[test]
    fn going_out_of_a_binder_drops_index_zero_and_lowers_the_others() {
        assert_eq!(set(&[0, 1, 5]).under_binder(), set(&[0, 4]));
        assert_eq!(set(&[0]).under_binder(), FreeVariables::NONE);
        // Index 62 of the body is 61 outside it, which the far variables
        // say; the word keeps only that there are far ones.
        assert_eq!(set(&[0, 62]).under_binder(), set(&[62]));
        let all = FreeVariables::ALL.under_binder();
        assert!(all.has_far() && (0..61).all(|index| contains(all, index)));
        assert!(!contains(all, 61));
    }

    /// The free variables of a tree by the textbook definition.
    fn free_in(tree: &TermTree) -> BTreeSet<u32> {
        match tree {
            TermTree::Var(index) => BTreeSet::from([index.get()]),
            TermTree::Abs(body) => {
                free_in(body).into_iter().filter_map(|index| index.checked_sub(1)).collect()
            }
            TermTree::App(function, argument) => {
                free_in(function).union(&free_in(argument)).copied().collect()
            }
        }
    }

    /// `body` under `binders` abstractions.
    fn under(binders: usize, body: TermTree) -> TermTree {
        (0..binders).fold(body, |body, _| TermTree::abs(body))
    }

    /// Terms with free variables, closed parts that become globals,
    /// variables applied to variables and to abstractions, and indices
    /// past the exact ones: alone and in runs, crossing index 62 as they
    /// go out of binders, shared, and free in the whole term.
    fn examples() -> Vec<TermTree> {
        use TermTree as T;
        let open = T::abs(T::app(
            T::app(T::abs(T::app(T::app(T::var(1), T::var(0)), T::var(3))), T::var(2)),
            T::app(T::var(4), T::abs(T::app(T::var(0), T::var(1)))),
        ));
        let closed_inside = T::app(
            T::app(T::var(0), T::abs(T::abs(T::app(T::var(1), T::var(0))))),
            T::app(T::abs(T::var(0)), T::abs(T::var(0))),
        );
        let deep = under(70, T::app(T::app(T::var(65), T::var(3)), T::var(70)));
        // A spine of every index from 0 to 199, under 150 binders.
        let spine =
            under(150, (1..200).fold(T::var(0), |spine, index| T::app(spine, T::var(index))));
        // Far indices in a function and in an abstraction applied to it,
        // the same subterm at two depths, and gaps between the runs.
        let shared = T::app(T::var(64), T::abs(T::app(T::var(63), T::var(90))));
        let mixed = under(
            40,
            T::app(
                T::app(T::abs(T::app(shared.clone(), T::var(62))), shared.clone()),
                under(3, T::app(T::app(T::var(66), T::var(140)), T::abs(shared))),
            ),
        );
        vec![open, closed_inside, deep, spine, mixed]
    }

    #[test]
    fn the_table_finds_for_every_instruction_what_its_source_has_free() {
        for tree in examples() {
            for share in [false, true] {
                let mut store = TermStore::new();
                let term = store.insert_tree(&tree);
                let (code, _) = compile(&store, term, share, CodeId::LIMIT).unwrap();
                let expected: Vec<BTreeSet<u32>> = (0..code.len())
                    .map(|position| {
                        free_in(&store.extract_tree(code.source(CodeId::new(position))))
                    })
                    .collect();
                // Asked from the last instruction down, most are found on the
                // way to others; asked from the first up, each is found alone.
                let mut downwards = FreeVariableTable::default();
                let mut upwards = FreeVariableTable::default();
                for (position, free) in expected.iter().enumerate().rev() {
                    let at = CodeId::new(position);
                    assert_eq!(&downwards.indices(&code, at), free, "{tree:?} at {position}");
                }
                for (position, free) in expected.iter().enumerate() {
                    let at = CodeId::new(position);
                    assert_eq!(&upwards.indices(&code, at), free, "{tree:?} at {position}");
                }
            }
        }
    }

    #[test]
    fn a_collection_asks_of_a_list_for_exactly_the_indices_the_code_has_free() {
        for tree in examples() {
            let mut store = TermStore::new();
            let term = store.insert_tree(&tree);
            let (code, _) = compile(&store, term, true, CodeId::LIMIT).unwrap();
            let mut table = FreeVariableTable::default();
            for position in 0..code.len() {
                let at = CodeId::new(position);
                let free = table.indices(&code, at);
                let uses = table.uses(&code, at);
                assert_eq!(table.asked(uses), free, "{tree:?} at {position}");
                // Outside one binder, as a closure's list is asked.
                let outside: BTreeSet<u32> =
                    free.iter().filter_map(|index| index.checked_sub(1)).collect();
                assert_eq!(table.asked(uses.under_binder()), outside, "at {position}");
            }
        }
    }

    #[test]
    fn a_spine_of_consecutive_far_indices_keeps_a_run_an_instruction() {
        // `λ…λ. 0 1 2 … 999` under a thousand binders: every partial
        // application has the indices from 62 to its last as one run.
        let spine = (1..1_000)
            .fold(TermTree::var(0), |spine, index| TermTree::app(spine, TermTree::var(index)));
        let mut store = TermStore::new();
        let term = store.insert_tree(&under(1_000, spine));
        let (code, _) = compile(&store, term, false, CodeId::LIMIT).unwrap();
        let mut table = FreeVariableTable::default();
        for position in 0..code.len() {
            table.of(&code, CodeId::new(position));
        }
        assert!(table.runs.len() <= code.len(), "{} runs for {}", table.runs.len(), code.len());
        // The abstractions down from the spine share nothing with it, but
        // each has one run, until the indices have all come below 62.
        assert!(table.runs.len() >= 1_000 - 62, "{} runs", table.runs.len());
    }

    #[test]
    fn an_instruction_whose_far_indices_are_those_of_a_part_shares_its_runs() {
        use TermTree as T;
        // `x₁₀₀ (λ. 0) 1`, under a hundred binders: the application of the
        // far variable to a closed abstraction has the variable's run, and
        // the application of that to index 1 has it too.
        let body = T::app(T::app(T::var(100), T::abs(T::var(0))), T::var(1));
        let mut store = TermStore::new();
        let term = store.insert_tree(&under(1, body));
        let (code, entry) = compile(&store, term, false, CodeId::LIMIT).unwrap();
        let mut table = FreeVariableTable::default();
        let (Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body }) =
            code.instruction(entry)
        else {
            panic!("compiled to {:?}", code.instruction(entry));
        };
        assert_eq!(table.indices(&code, body), BTreeSet::from([1, 100]));
        assert_eq!(table.runs.len(), 1, "{:?}", table.runs);
        assert_eq!(table.indices(&code, entry), BTreeSet::from([0, 99]));
        assert_eq!(table.runs.len(), 2, "{:?}", table.runs);
    }

    #[test]
    fn asking_about_one_instruction_finds_only_what_it_refers_to() {
        use TermTree as T;
        // `(λ. 0 1) (2 3)`: asking about the argument finds it and its two
        // variables, and leaves the function alone.
        let tree = T::app(T::abs(T::app(T::var(0), T::var(1))), T::app(T::var(2), T::var(3)));
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let (code, entry) = compile(&store, term, false, CodeId::LIMIT).unwrap();
        let Instruction::Apply { argument, .. } = code.instruction(entry) else {
            panic!("compiled to {:?}", code.instruction(entry));
        };
        let mut table = FreeVariableTable::default();
        let found = |table: &FreeVariableTable| {
            (0..code.len()).filter(|&position| table.known(CodeId::new(position)).is_some()).count()
        };
        assert_eq!(found(&table), 0);
        assert_eq!(table.of(&code, argument), set(&[2, 3]));
        let found = found(&table);
        assert!(found <= 3, "{found} of {} instructions", code.len());
    }

    #[test]
    fn a_program_millions_of_instructions_deep_is_found_without_host_recursion() {
        // The numeral for a million: `λf x. f (f (… x))`.
        let mut store = TermStore::new();
        let (function, value) = (store.var(Index::new(1)), store.var(Index::new(0)));
        let body = (0..1_000_000).fold(value, |inner, _| store.app(function, inner));
        let numeral = store.abs_many(2, body);
        let (code, entry) = compile(&store, numeral, false, CodeId::LIMIT).unwrap();
        let mut table = FreeVariableTable::default();
        let allocated = |table: &FreeVariableTable| table.entries.chunks_in_use();
        assert_eq!(allocated(&table), 0);
        // The first instruction refers to none, and only its chunk is made.
        table.of(&code, CodeId::new(0));
        assert_eq!(allocated(&table), 1);
        // The numeral is closed, which needs no look inside it.
        assert_eq!(table.of(&code, entry), FreeVariables::NONE);
        let (Instruction::ClosedAbstraction { body } | Instruction::Abstraction { body }) =
            code.instruction(entry)
        else {
            panic!("compiled to {:?}", code.instruction(entry));
        };
        // Inside `λf`, the body `λx. …` has `f` free, which takes all of it.
        assert_eq!(table.of(&code, body), set(&[0]));
        assert!(allocated(&table) > 200, "{} chunks", allocated(&table));
        assert_eq!(allocated(&table) * ChunkedTable::<u64>::CHUNK, table.entries.span());
    }

    #[test]
    fn a_table_that_forgot_its_program_finds_the_next_one_afresh() {
        use TermTree as T;
        // `λ. λ. 0` and `λ. λ. 1` compile to as many instructions, and the
        // inner abstraction, the second of them, has nothing free in the
        // first program and the outer variable in the second.
        let mut store = TermStore::new();
        let first = store.insert_tree(&T::abs(T::abs(T::var(0))));
        let second = store.insert_tree(&T::abs(T::abs(T::var(1))));
        let (first, _) = compile(&store, first, false, CodeId::LIMIT).unwrap();
        let (second, _) = compile(&store, second, false, CodeId::LIMIT).unwrap();
        assert_eq!(first.len(), second.len());
        let inner = CodeId::new(1);
        let mut table = FreeVariableTable::default();
        assert_eq!(table.of(&first, inner), FreeVariables::NONE);
        table.forget();
        assert_eq!(table.of(&second, inner), set(&[0]));
    }
}
