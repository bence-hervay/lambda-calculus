//! Which bindings of its environment a piece of code uses.

use lambda_term::Index;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{Code, CodeId, Head, HeadKind, Instruction};
use crate::machine::chunked::ChunkedTable;

/// The de Bruijn indices below 62 free in a piece of code, one bit each,
/// and whether any index from 62 on is free too: code that is *far*.
///
/// The collector keeps of an environment only the bindings that the code
/// running in it can look up. Most code looks up only bindings near it,
/// and for it the word is exact. Of far code the word says only that it is
/// far, and the [`FreeVariableTable`] finds every index it has free, near
/// and far, when a collection asks. A copied cell remembers in this form
/// what has been asked of the list from it on, the far bit saying only
/// that the list was gone into past the cell for far indices, so that its
/// link stays.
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
    /// outside it, which only the [`FreeVariableTable`] finds.
    #[must_use]
    pub(crate) const fn under_binder(self) -> Self {
        Self((self.0 & Self::NEAR) >> 1 | self.0 & Self::FAR)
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

/// The indices from `first` to `last`, both included.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Run {
    pub(crate) first: u32,
    pub(crate) last: u32,
}

impl Run {
    /// The index `index` alone.
    const fn single(index: u32) -> Self {
        Self { first: index, last: index }
    }

    /// These indices seen from `binders` binders further out: less
    /// `binders`, without those that this takes below zero.
    fn lowered(self, binders: u32) -> Option<Self> {
        (self.last >= binders)
            .then(|| Self { first: self.first.saturating_sub(binders), last: self.last - binders })
    }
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
/// Of far code the table keeps the indices from 62 on as a few runs of
/// consecutive ones, and its word is exact below. Where they would take
/// more than [`RUNS_AT_MOST`] runs, as they do below a long chain of
/// bindings of which only some are used, keeping them would cost memory
/// with the square of the chain. Of such code the table keeps only the
/// greatest index, and finds the others when a collection asks, by going
/// into the code as far as the parts whose runs it keeps; it keeps what
/// it found for the collections after, up to a few runs for each
/// instruction of the program, and forgets them all when they would hold
/// more. So the table takes memory in proportion to the program, however
/// deep its bindings are.
///
/// The table is about one program, and a machine that is loaded with
/// another [forgets](Self::forget) it.
pub(crate) struct FreeVariableTable {
    /// For each instruction, its free variables as an
    /// [entry](FreeVariables::as_entry), or zero if they are not known yet.
    /// Memory is taken only for the chunks of instructions that have been
    /// found.
    entries: ChunkedTable<u64>,
    /// For each far instruction, the greatest index it has free.
    greatest: ChunkedTable<u32>,
    /// For each far instruction, where its runs from 62 on are in `runs`,
    /// as the start shifted up by 32 and the end, or [`GONE_INTO`] if the
    /// table keeps none.
    far: ChunkedTable<u64>,
    /// The runs of the far instructions, each instruction's in order and
    /// apart, shared by instructions that have the same.
    runs: Vec<Run>,
    /// The instructions whose free variables are being found, the last
    /// first.
    pending: Vec<CodeId>,
    /// The instructions still to be gone into while runs are found, each
    /// with how many binders in it lies.
    inside: Vec<(CodeId, u32)>,
    /// The instructions gone into, with how many binders in.
    visited: FxHashSet<(CodeId, u32)>,
    /// The runs found by going into code, by the code and the binders
    /// outside it they are taken past: where in `kept` they are.
    sets: FxHashMap<(CodeId, u32), (usize, usize)>,
    /// The runs of the sets found, each set in order and apart.
    kept: Vec<Run>,
    /// The runs of the last answer to [`far_runs`](Self::far_runs), and the
    /// runs of an instruction being found.
    answer: Vec<Run>,
    /// How many instructions have been gone into to find runs, for a test
    /// of what that costs.
    gone_into: usize,
    /// The free variables of the code at some positions, as given to a
    /// test, which has no code to find them in.
    #[cfg(test)]
    given: FxHashMap<CodeId, Vec<Run>>,
}

/// The most runs from 62 on that the table keeps of an instruction.
pub(crate) const RUNS_AT_MOST: usize = 8;

/// In place of the runs of an instruction, that the table keeps none.
const GONE_INTO: u64 = u64::MAX;

impl Default for FreeVariableTable {
    fn default() -> Self {
        Self {
            entries: ChunkedTable::new(0),
            greatest: ChunkedTable::new(0),
            far: ChunkedTable::new(0),
            runs: Vec::new(),
            pending: Vec::new(),
            inside: Vec::new(),
            visited: FxHashSet::default(),
            sets: FxHashMap::default(),
            kept: Vec::new(),
            answer: Vec::new(),
            gone_into: 0,
            #[cfg(test)]
            given: FxHashMap::default(),
        }
    }
}

impl FreeVariableTable {
    /// Forgets all it has found, to be about a new program. The memory is
    /// kept for it.
    pub(crate) fn forget(&mut self) {
        self.entries.clear();
        self.greatest.clear();
        self.far.clear();
        self.runs.clear();
        self.pending.clear();
        self.sets.clear();
        self.kept.clear();
    }

    /// A table that knows already that the code at every position has the
    /// indices of these ranges free, for tests of what uses the table.
    #[cfg(test)]
    pub(crate) fn knowing(free_variables: &[Vec<std::ops::RangeInclusive<u32>>]) -> Self {
        let mut table = Self::default();
        for (position, ranges) in free_variables.iter().enumerate() {
            let at = CodeId::new(position);
            let mut runs: Vec<Run> = ranges
                .iter()
                .filter(|range| !range.is_empty())
                .map(|range| Run { first: *range.start(), last: *range.end() })
                .collect();
            coalesce(&mut runs, 0);
            let far = runs.last().filter(|run| run.last >= FreeVariables::EXACT).copied();
            let near = runs.iter().fold(FreeVariables::NONE, |near, &run| near.union(bits(run)));
            table.entries.set(at.position(), near.far(far.is_some()).as_entry());
            if let Some(last) = far {
                table.greatest.set(at.position(), last.last);
                table.far.set(at.position(), GONE_INTO);
                table.given.insert(at, runs);
            }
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

    /// How many indices of far sets the table keeps at most for a program
    /// of `instructions`, beyond one set however large.
    fn kept_at_most(instructions: usize) -> usize {
        RUNS_AT_MOST * instructions + (1 << 16)
    }

    /// Every index free in `at`, an instruction of `code` that is far, less
    /// `binders`, leaving out those that this takes below zero, as runs in
    /// order and apart: how many, each read with
    /// [`answer`](Self::answer) until the next call.
    pub(crate) fn far_runs(&mut self, code: &Code, at: CodeId, binders: u32) -> usize {
        #[cfg(test)]
        if let Some(given) = self.given.get(&at) {
            self.answer.clear();
            self.answer.extend(given.iter().filter_map(|run| run.lowered(binders)));
            return self.answer.len();
        }
        let free = self.of(code, at);
        debug_assert!(free.has_far(), "asked of far code");
        self.answer.clear();
        let far = self.far.get(at.position());
        if far == GONE_INTO {
            let (start, end) = self.gone_into_runs(code, at, binders);
            self.answer.extend_from_slice(&self.kept[start..end]);
        } else {
            self.answer.extend(near_runs(free));
            let (start, end) = range(far);
            self.answer.extend(self.runs[start..end].iter());
            for run in &mut self.answer {
                *run = run.lowered(binders).unwrap_or(Run { first: 1, last: 0 });
            }
            self.answer.retain(|run| run.first <= run.last);
            coalesce(&mut self.answer, 0);
        }
        self.answer.len()
    }

    /// The bytes the table holds, for a test of how they grow.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        let chunk = ChunkedTable::<u64>::CHUNK;
        let tables = self.entries.chunks_in_use() * chunk * size_of::<u64>()
            + self.greatest.chunks_in_use() * chunk * size_of::<u32>()
            + self.far.chunks_in_use() * chunk * size_of::<u64>();
        let runs = (self.runs.capacity() + self.kept.capacity() + self.answer.capacity())
            * size_of::<Run>();
        let scratch = self.sets.capacity() * size_of::<((CodeId, u32), (usize, usize))>()
            + (self.visited.capacity() + self.inside.capacity()) * size_of::<(CodeId, u32)>()
            + self.pending.capacity() * size_of::<CodeId>();
        tables + runs + scratch
    }

    /// How many instructions have been gone into to find runs, for a test
    /// of what that costs.
    #[cfg(test)]
    pub(crate) fn gone_into(&self) -> usize {
        self.gone_into
    }

    /// The run at `position` of the last answer of
    /// [`far_runs`](Self::far_runs).
    pub(crate) fn answer(&self, position: usize) -> Run {
        self.answer[position]
    }

    /// The runs of `at`, code whose runs the table does not keep, less
    /// `binders`: where in `kept` they are, found the first time.
    fn gone_into_runs(&mut self, code: &Code, at: CodeId, binders: u32) -> (usize, usize) {
        if let Some(&found) = self.sets.get(&(at, binders)) {
            return found;
        }
        let mut kept = std::mem::take(&mut self.kept);
        let mut start = kept.len();
        self.inside.push((at, binders));
        self.go_into(code, &mut kept);
        coalesce(&mut kept, start);
        if start > 0 && kept.len() > Self::kept_at_most(code.len()) {
            kept.drain(..start);
            start = 0;
            self.sets.clear();
        }
        self.kept = kept;
        let found = (start, self.kept.len());
        self.sets.insert((at, binders), found);
        found
    }

    /// Appends to `runs` the indices free in the code queued in `inside`,
    /// going into the code inside it whose runs the table does not keep,
    /// each instruction once at each depth.
    fn go_into(&mut self, code: &Code, runs: &mut Vec<Run>) {
        self.visited.clear();
        while let Some((instruction, depth)) = self.inside.pop() {
            if self.visited.insert((instruction, depth)) {
                self.gone_into += 1;
                self.runs_of_parts(code.instruction(instruction), depth, runs);
            }
        }
    }

    /// Appends to `runs` the indices free in the parts of `instruction`,
    /// `depth` binders in, less the depth, and queues the parts whose runs
    /// the table does not keep to be gone into.
    fn runs_of_parts(&mut self, instruction: Instruction, depth: u32, runs: &mut Vec<Run>) {
        for part in parts(instruction).into_iter().flatten() {
            let (code, depth) = match part {
                Part::Variable(index) => {
                    runs.extend(Run::single(index.get()).lowered(depth));
                    continue;
                }
                Part::Code(code) => (code, depth),
                Part::Body(code) => (code, depth + 1),
            };
            let free = self.known(code).expect("the parts are found first");
            let far = if free.has_far() { self.far.get(code.position()) } else { 0 };
            if far == GONE_INTO {
                self.inside.push((code, depth));
                continue;
            }
            runs.extend(near_runs(free).filter_map(|run| run.lowered(depth)));
            let (start, end) = range(far);
            runs.extend(self.runs[start..end].iter().filter_map(|run| run.lowered(depth)));
        }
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

    /// Finds the free variables of `at` and of every instruction it refers
    /// to whose free variables are not known yet. Instructions refer only
    /// to instructions emitted before them, so this ends. Each is found
    /// once and looked at twice at most, so over all the collections of a
    /// run the table costs at most a few steps for each instruction of the
    /// program, and only for those that code which survived can reach.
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
                self.found(code, next, instruction);
                self.pending.pop();
            }
        }
        self.known(at).expect("just found")
    }

    /// Records the free variables of `at`, `instruction`, from those of
    /// its parts, which are known.
    fn found(&mut self, code: &Code, at: CodeId, instruction: Instruction) {
        let mut near = FreeVariables::NONE;
        let mut greatest = None;
        let mut gone_into = false;
        let mut shared = None;
        self.answer.clear();
        for part in parts(instruction).into_iter().flatten() {
            let (part, lowered) = match part {
                Part::Variable(index) => {
                    near = near.union(FreeVariables::variable(index).far(false));
                    if index.get() >= FreeVariables::EXACT {
                        self.answer.push(Run::single(index.get()));
                        greatest = greatest.max(Some(index.get()));
                    }
                    continue;
                }
                Part::Code(part) => (part, 0),
                Part::Body(part) => (part, 1),
            };
            let free = self.known(part).expect("the operands are found first");
            if !free.has_far() {
                near = near.union(if lowered == 1 { free.under_binder() } else { free });
                continue;
            }
            let part_greatest = self.greatest.get(part.position()) - lowered;
            if part_greatest >= FreeVariables::EXACT {
                greatest = greatest.max(Some(part_greatest));
            }
            let far = self.far.get(part.position());
            if far == GONE_INTO {
                gone_into = true;
                continue;
            }
            let lowered_free = if lowered == 1 { free.under_binder() } else { free };
            near = near.union(lowered_free.far(false));
            let (start, end) = range(far);
            if lowered == 0 {
                shared = Some(far);
            }
            for run in &self.runs[start..end] {
                let run = run.lowered(lowered).expect("a far run lies past index 61");
                near = near.union(bits(run));
                if run.last >= FreeVariables::EXACT {
                    let first = run.first.max(FreeVariables::EXACT);
                    self.answer.push(Run { first, last: run.last });
                }
            }
        }
        let Some(greatest) = greatest else {
            // Nothing from 62 on is free, though a part far by itself may
            // have brought indices below: those of a part whose runs the
            // table keeps are in `near` already, the others are found by
            // going into it.
            if gone_into {
                let mut runs = std::mem::take(&mut self.answer);
                runs.clear();
                self.runs_of_parts(instruction, 0, &mut runs);
                self.go_into(code, &mut runs);
                near = runs.iter().fold(near, |near, &run| near.union(bits(run)));
                self.answer = runs;
            }
            self.entries.set(at.position(), near.as_entry());
            return;
        };
        self.greatest.set(at.position(), greatest);
        coalesce(&mut self.answer, 0);
        let far = if gone_into || self.answer.len() > RUNS_AT_MOST {
            GONE_INTO
        } else {
            match shared {
                Some(far) if self.runs[range(far).0..range(far).1] == self.answer[..] => far,
                _ => {
                    let start = self.runs.len();
                    self.runs.extend_from_slice(&self.answer);
                    (to_u64(start) << 32) | to_u64(self.runs.len())
                }
            }
        };
        self.far.set(at.position(), far);
        self.entries.set(at.position(), near.far(true).as_entry());
    }
}

/// Where in the table's runs those of an instruction are, from its entry in
/// `far`.
fn range(far: u64) -> (usize, usize) {
    ((far >> 32) as usize, (far & u64::from(u32::MAX)) as usize)
}

/// A position in the table's runs, as it is kept.
fn to_u64(position: usize) -> u64 {
    let position = u32::try_from(position).expect("runs past 2^32");
    u64::from(position)
}

/// The indices of `run` below 62, one bit each.
fn bits(run: Run) -> FreeVariables {
    if run.first >= FreeVariables::EXACT {
        return FreeVariables::NONE;
    }
    let last = run.last.min(FreeVariables::EXACT - 1);
    FreeVariables(((1 << (last + 1)) - 1) & !((1 << run.first) - 1))
}

/// The indices below 62 in `free`, as runs.
fn near_runs(free: FreeVariables) -> impl Iterator<Item = Run> {
    let mut near = free.0 & FreeVariables::NEAR;
    std::iter::from_fn(move || {
        if near == 0 {
            return None;
        }
        let first = near.trailing_zeros();
        let last = first + (near >> first).trailing_ones() - 1;
        near &= !(((1u64 << (last + 1)) - 1) & !((1u64 << first) - 1));
        Some(Run { first, last })
    })
}

/// Sorts the runs of `runs` from `start` on and joins those that overlap or
/// touch, so that they are in order and apart.
fn coalesce(runs: &mut Vec<Run>, start: usize) {
    runs[start..].sort_unstable_by_key(|run| run.first);
    let mut kept = start;
    for position in start..runs.len() {
        let run = runs[position];
        if kept > start && run.first <= runs[kept - 1].last.saturating_add(1) {
            runs[kept - 1].last = runs[kept - 1].last.max(run.last);
        } else {
            runs[kept] = run;
            kept += 1;
        }
    }
    runs.truncate(kept);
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
        /// Every index free in `at`, an instruction of `code`, less
        /// `binders`.
        fn free(&mut self, code: &Code, at: CodeId, binders: u32) -> BTreeSet<u32> {
            let near = self.of(code, at);
            if near.has_far() {
                let count = self.far_runs(code, at, binders);
                let runs: Vec<Run> = (0..count).map(|position| self.answer(position)).collect();
                for pair in runs.windows(2) {
                    assert!(pair[0].last + 1 < pair[1].first, "{runs:?} in order and apart");
                }
                runs.iter().flat_map(|run| run.first..=run.last).collect()
            } else {
                let near = (0..binders).fold(near, |near, _| near.under_binder());
                (0..FreeVariables::EXACT).filter(|&index| contains(near, index)).collect()
            }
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
                    assert_eq!(&downwards.free(&code, at, 0), free, "{tree:?} at {position}");
                }
                for (position, free) in expected.iter().enumerate() {
                    let at = CodeId::new(position);
                    assert_eq!(&upwards.free(&code, at, 0), free, "{tree:?} at {position}");
                    // Outside one binder, as a closure's list is asked.
                    let outside: BTreeSet<u32> =
                        free.iter().filter_map(|index| index.checked_sub(1)).collect();
                    assert_eq!(upwards.free(&code, at, 1), outside, "{tree:?} at {position}");
                }
            }
        }
    }

    #[test]
    fn a_long_chain_of_bindings_costs_the_table_a_few_words_an_instruction() {
        // `λ…λ. 0 10 20 … 99990` under a hundred thousand binders: every
        // partial application and every abstraction above it is far, and
        // the sets of their far indices, kept apart as runs, would hold a
        // quarter of a billion.
        let size: u32 = 100_000;
        let mut store = TermStore::new();
        let head = store.var(Index::ZERO);
        let spine = (10..size).step_by(10).fold(head, |spine, index| {
            let argument = store.var(Index::new(index));
            store.app(spine, argument)
        });
        let term = store.abs_many(size, spine);
        let (code, entry) = compile(&store, term, false, CodeId::LIMIT).unwrap();
        let mut table = FreeVariableTable::default();
        for position in 0..code.len() {
            table.of(&code, CodeId::new(position));
        }
        let bytes = table.bytes();
        assert!(bytes <= 32 * code.len(), "{bytes} bytes for {} instructions", code.len());
        // Fifty thousand binders in, fifty thousand above the spine, the
        // indices free are the tenths of the bindings outside.
        let body = (0..50_000).fold(entry, |at, _| match code.instruction(at) {
            Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => body,
            other => panic!("compiled to {other:?}"),
        });
        let free = table.free(&code, body, 0);
        let expected: BTreeSet<u32> = (0..5_000).map(|tenth| 10 * tenth).collect();
        assert_eq!(free, expected);
    }

    #[test]
    fn a_far_index_under_a_deep_chain_of_binders_is_found_without_going_into_the_chain() {
        // `λ…λ. (λx. x) v` with `v` the outermost binder: every
        // abstraction has one far index, kept as a run, so the indices of
        // each are read without going into the code below it.
        let size: u32 = 100_000;
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        let outermost = store.var(Index::new(size - 1));
        let redex = store.app(identity, outermost);
        let term = store.abs_many(size, redex);
        let (code, entry) = compile(&store, term, false, CodeId::LIMIT).unwrap();
        let mut table = FreeVariableTable::default();
        let mut at = entry;
        for depth in 0..size {
            if depth >= 2 {
                assert_eq!(table.free(&code, at, 0), BTreeSet::from([depth - 1]), "{depth}");
            }
            at = match code.instruction(at) {
                Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => body,
                other => panic!("compiled to {other:?}"),
            };
        }
        assert_eq!(table.gone_into(), 0);
        assert!(table.bytes() <= 48 * code.len(), "{} bytes", table.bytes());
    }

    #[test]
    fn code_with_more_runs_than_are_kept_is_gone_into_as_far_as_the_runs_kept() {
        // `λ…λ. 0 170 172 … 190` under two hundred binders, asked a hundred
        // in: the spine has more runs than are kept from its tenth
        // argument on, and the binders above it are gone into, down to the
        // last part of the spine that keeps its runs.
        let mut store = TermStore::new();
        let head = store.var(Index::ZERO);
        let indices: Vec<u32> = (170..=190).step_by(2).collect();
        let spine = indices.iter().fold(head, |spine, &index| {
            let argument = store.var(Index::new(index));
            store.app(spine, argument)
        });
        let term = store.abs_many(200, spine);
        let (code, entry) = compile(&store, term, false, CodeId::LIMIT).unwrap();
        let mut table = FreeVariableTable::default();
        let expected: BTreeSet<u32> = indices.iter().map(|index| index - 100).collect();
        let hundred_in = (0..100).fold(entry, |at, _| match code.instruction(at) {
            Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => body,
            other => panic!("compiled to {other:?}"),
        });
        assert!(indices.len() > RUNS_AT_MOST);
        assert_eq!(table.free(&code, hundred_in, 0), expected);
        let first = table.gone_into();
        assert!(first >= 100, "{first}: the binders are gone into");
        assert!(first <= 100 + indices.len(), "{first} instructions gone into");
        // A second collection finds the set kept.
        assert_eq!(table.free(&code, hundred_in, 0), expected);
        assert_eq!(table.gone_into(), first);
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
