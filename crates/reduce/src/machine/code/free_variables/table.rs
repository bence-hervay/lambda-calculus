//! The table that finds which bindings each instruction of a program
//! uses, near and far, as a collection asks.

use lambda_term::Index;
use rustc_hash::{FxHashMap, FxHashSet};

use super::super::{Code, CodeId, Head, HeadKind, Instruction};
use super::{FreeVariables, Run};
use crate::machine::chunked::ChunkedTable;

#[cfg(test)]
mod tests;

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
