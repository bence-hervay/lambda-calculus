//! The shared computations that code can start, found once for each
//! instruction instead of by following the code at every collection.
//!
//! A collection keeps a shared computation while code that can still run
//! mentions it, and finds those by following the code of what survives,
//! through the constants it mentions and their code in turn. The code never
//! changes, so neither does what following it finds: the shared
//! computations that it mentions, directly or through constants, up to the
//! first shared computation on each way, whose own code the collection
//! follows only if it has not run. That is the code's [`Reach`], found the
//! first time a collection asks and kept for every collection after.
//! Code with the same reach has the same [`Reach`], so a collection that
//! meets a reach again does nothing: the rows of a matrix that all call the
//! same arithmetic cost one look each, and the matrix one look in all.

use rustc_hash::FxHashMap;

use super::{Code, CodeId, GlobalId, GlobalKind, Head, HeadKind, Instruction};
use crate::machine::chunked::ChunkedTable;

/// The most shared computations a [`Reach`] holds. Code that can start more
/// has the reach [`TOO_MANY`](Reach::TOO_MANY), and is followed instruction
/// by instruction as far as that is so.
pub(crate) const MOST: usize = 64;

/// A set of shared computations: those some code can start. Equal sets are
/// the same `Reach`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Reach(u32);

impl Reach {
    /// The reach of code that has not been asked about yet.
    const UNKNOWN: Self = Self(0);

    /// The reach of code that can start no shared computation.
    pub(crate) const NOTHING: Self = Self(1);

    /// The reach of code that can start more than [`MOST`] shared
    /// computations.
    pub(crate) const TOO_MANY: Self = Self(2);

    /// The number of the first set that is kept in the table.
    const FIRST_SET: u32 = 3;

    /// A number for the reach, below the [count](ReachTable::count) of the
    /// table it came from, to keep something by reach in a vector.
    pub(crate) const fn position(self) -> usize {
        self.0 as usize
    }
}

/// The reach of every instruction of one program that a collection has
/// asked about, and of every instruction those can run.
///
/// The table is about one program, and a machine that is loaded with
/// another [forgets](Self::forget) it.
pub(crate) struct ReachTable {
    /// For each instruction, its reach, or [`Reach::UNKNOWN`].
    of: ChunkedTable<Reach>,
    /// The shared computations of every set, one set after another, each
    /// in order of their numbers.
    members: Vec<GlobalId>,
    /// Where in `members` each set starts and ends, from
    /// [`Reach::FIRST_SET`] on.
    sets: Vec<(u32, u32)>,
    /// Each set by its members.
    interned: FxHashMap<Box<[GlobalId]>, Reach>,
    /// The union of two sets, the smaller number first.
    unions: FxHashMap<(Reach, Reach), Reach>,
    /// The instructions whose reach is being found, the last first.
    pending: Vec<CodeId>,
    /// Where a union is put together.
    union: Vec<GlobalId>,
    /// How many instructions have had their reach found.
    #[cfg(test)]
    found: u64,
}

impl Default for ReachTable {
    fn default() -> Self {
        Self {
            of: ChunkedTable::new(Reach::UNKNOWN),
            members: Vec::new(),
            sets: Vec::new(),
            interned: FxHashMap::default(),
            unions: FxHashMap::default(),
            pending: Vec::new(),
            union: Vec::new(),
            #[cfg(test)]
            found: 0,
        }
    }
}

impl ReachTable {
    /// Forgets all it has found, to be about a new program. The memory is
    /// kept for it.
    pub(crate) fn forget(&mut self) {
        self.of.clear();
        self.members.clear();
        self.sets.clear();
        self.interned.clear();
        self.unions.clear();
        self.pending.clear();
    }

    /// One more than the number of the last reach there is: what a vector
    /// by [position](Reach::position) needs to hold every reach.
    pub(crate) fn count(&self) -> usize {
        Reach::FIRST_SET as usize + self.sets.len()
    }

    /// The shared computations of `reach`, in order of their numbers.
    /// [`TOO_MANY`](Reach::TOO_MANY) has none: they are not kept.
    pub(crate) fn members(&self, reach: Reach) -> &[GlobalId] {
        match reach.0.checked_sub(Reach::FIRST_SET) {
            Some(set) => {
                let (start, end) = self.sets[set as usize];
                &self.members[start as usize..end as usize]
            }
            None => &[],
        }
    }

    /// The reach of `at`, an instruction of `code`, the program the table
    /// is about, if it has been found.
    #[inline(always)]
    pub(crate) fn known(&self, at: CodeId) -> Option<Reach> {
        let reach = self.of.get(at.position());
        (reach != Reach::UNKNOWN).then_some(reach)
    }

    /// The reach of `at`, an instruction of `code`.
    #[inline]
    pub(crate) fn of(&mut self, code: &Code, at: CodeId) -> Reach {
        match self.known(at) {
            Some(reach) => reach,
            None => self.find(code, at),
        }
    }

    /// How many instructions have had their reach found.
    #[cfg(test)]
    pub(crate) fn found(&self) -> u64 {
        self.found
    }

    /// Finds the reach of `at` and of every instruction it leads to whose
    /// reach is not known yet. Instructions lead only to instructions
    /// emitted before them, so this ends; each is found once, so over all
    /// the collections of a run this costs a few steps for each instruction
    /// that code which survived can run.
    #[cold]
    #[inline(never)]
    fn find(&mut self, code: &Code, at: CodeId) -> Reach {
        self.pending.push(at);
        while let Some(&next) = self.pending.last() {
            if self.known(next).is_some() {
                self.pending.pop();
                continue;
            }
            let leads = leads_to(code, code.instruction(next));
            let waiting = self.pending.len();
            for lead in leads.code.into_iter().flatten() {
                if self.known(lead).is_none() {
                    self.pending.push(lead);
                }
            }
            if self.pending.len() == waiting {
                let mut reach = match leads.computation {
                    Some(global) => self.single(global),
                    None => Reach::NOTHING,
                };
                for lead in leads.code.into_iter().flatten() {
                    let lead =
                        self.known(lead).expect("what an instruction leads to is found first");
                    reach = self.union(reach, lead);
                }
                self.of.set(next.position(), reach);
                #[cfg(test)]
                {
                    self.found += 1;
                }
                self.pending.pop();
            }
        }
        self.known(at).expect("just found")
    }

    /// The set of `global` alone.
    fn single(&mut self, global: GlobalId) -> Reach {
        self.union.clear();
        self.union.push(global);
        self.intern()
    }

    /// The union of two sets.
    fn union(&mut self, first: Reach, second: Reach) -> Reach {
        if first == second || second == Reach::NOTHING || first == Reach::TOO_MANY {
            return first;
        }
        if first == Reach::NOTHING || second == Reach::TOO_MANY {
            return second;
        }
        let key = if first.0 < second.0 { (first, second) } else { (second, first) };
        if let Some(&union) = self.unions.get(&key) {
            return union;
        }
        let mut union = std::mem::take(&mut self.union);
        union.clear();
        let (mut left, mut right) = (self.members(first).iter(), self.members(second).iter());
        let (mut next_left, mut next_right) = (left.next(), right.next());
        while union.len() <= MOST {
            let next = match (next_left, next_right) {
                (Some(&one), Some(&other)) if one.position() < other.position() => {
                    next_left = left.next();
                    one
                }
                (Some(&one), Some(&other)) if other.position() < one.position() => {
                    next_right = right.next();
                    other
                }
                (Some(&one), Some(_)) => {
                    (next_left, next_right) = (left.next(), right.next());
                    one
                }
                (Some(&one), None) => {
                    next_left = left.next();
                    one
                }
                (None, Some(&other)) => {
                    next_right = right.next();
                    other
                }
                (None, None) => break,
            };
            union.push(next);
        }
        self.union = union;
        let union = self.intern();
        self.unions.insert(key, union);
        union
    }

    /// The reach of the set being put together in `self.union`.
    fn intern(&mut self) -> Reach {
        if self.union.len() > MOST {
            return Reach::TOO_MANY;
        }
        if let Some(&reach) = self.interned.get(self.union.as_slice()) {
            return reach;
        }
        let number = u32::try_from(self.count()).expect("fewer sets than instructions");
        let start = u32::try_from(self.members.len()).expect("fewer members than 2^32");
        self.members.extend_from_slice(&self.union);
        let end = u32::try_from(self.members.len()).expect("fewer members than 2^32");
        self.sets.push((start, end));
        let reach = Reach(number);
        self.interned.insert(self.union.as_slice().into(), reach);
        reach
    }
}

/// What running an instruction can lead to, as far as its reach goes: code
/// it runs or can run, whose reach is part of its own, and a shared
/// computation it mentions.
struct Leads {
    code: [Option<CodeId>; 3],
    computation: Option<GlobalId>,
}

/// What `instruction` leads to: the code it can run that can reach a shared
/// computation, and the constants it mentions, whose code it can run once
/// it has passed them on, and a shared computation it mentions.
fn leads_to(code: &Code, instruction: Instruction) -> Leads {
    let reaching = |at: CodeId| code.reaches_computation(at).then_some(at);
    let head = |head: Head| match head.kind() {
        HeadKind::Code(function) => reaching(function),
        HeadKind::Variable(_) => None,
    };
    let mut leads = Leads { code: [None; 3], computation: None };
    let mention = |global: GlobalId, leads: &mut Leads| match code.global_kind(global) {
        GlobalKind::PlainConstant => {}
        GlobalKind::ConstantReachingComputation => leads.code[2] = Some(code.global_body(global)),
        GlobalKind::SharedComputation => leads.computation = Some(global),
    };
    match instruction {
        Instruction::Variable(_) => {}
        Instruction::Global(global) => mention(global, &mut leads),
        Instruction::Abstraction { body } | Instruction::ClosedAbstraction { body } => {
            leads.code[0] = reaching(body);
        }
        Instruction::Apply { function, argument } => {
            leads.code = [head(function), reaching(argument), None];
        }
        Instruction::ApplyVariable { function, .. } => leads.code[0] = head(function),
        Instruction::ApplyGlobal { function, argument } => {
            leads.code[0] = head(function);
            mention(argument, &mut leads);
        }
        Instruction::ApplyAbstraction { function, body } => {
            leads.code = [head(function), reaching(body), None];
        }
    }
    leads
}
