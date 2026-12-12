//! Which bindings of its environment a piece of code uses.

use lambda_term::Index;

use super::{Code, CodeId, Head, HeadKind, Instruction};
use crate::machine::chunked::ChunkedTable;

/// The de Bruijn indices free in a piece of code, as far as the collector
/// needs to know them: exactly for the indices below 62, and as one for all
/// the others, which are taken to be used if any of them is.
///
/// The collector keeps of an environment only the bindings that the code
/// running in it can look up, and cuts the list after the last of them.
/// Indices from 62 on are so rare that keeping everything from there on is
/// no loss, and a set of free variables stays one word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FreeVariables(u64);

impl FreeVariables {
    /// The number of indices that each have a bit of their own.
    const EXACT: u32 = 62;

    /// The two top bits, which stand together for every index from
    /// [`EXACT`](Self::EXACT) on: both are set or neither is.
    const FAR: u64 = 0b11 << Self::EXACT;

    /// No free variables: closed code.
    pub(crate) const NONE: Self = Self(0);

    /// Every index, as a spine needs: all its arguments are used.
    pub(crate) const ALL: Self = Self(u64::MAX);

    /// The variable with this index.
    pub(crate) fn variable(index: Index) -> Self {
        let index = index.get();
        Self(if index < Self::EXACT { 1 << index } else { Self::FAR })
    }

    /// The variables free in either.
    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every variable free here is free in `other` too.
    pub(crate) const fn is_within(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Whether index zero is free: in an environment, the first binding.
    pub(crate) const fn includes_first(self) -> bool {
        self.0 & 1 == 1
    }

    /// The free variables of an abstraction whose body has these: the
    /// body's index zero is its own binder, and the others are one less
    /// outside it. Read from a list instead, it is what is used of the
    /// list's rest. The bits that stand for all the indices from 62 on
    /// stand for 61 as well afterwards, since one of them may be 62.
    #[must_use]
    pub(crate) const fn under_binder(self) -> Self {
        // An arithmetic shift copies the top bit down, so the two top bits
        // stay equal.
        Self(((self.0 as i64) >> 1) as u64)
    }

    /// The free variables of `instruction`, from those of the code it
    /// refers to.
    fn of_instruction(instruction: Instruction, of: impl Fn(CodeId) -> Self) -> Self {
        let of_head = |head: Head| match head.kind() {
            HeadKind::Code(function) => of(function),
            HeadKind::Variable(index) => Self::variable(index),
        };
        match instruction {
            Instruction::Variable(index) => Self::variable(index),
            Instruction::Global(_) | Instruction::ClosedAbstraction { .. } => Self::NONE,
            Instruction::Abstraction { body } => of(body).under_binder(),
            Instruction::Apply { function, argument } => of_head(function).union(of(argument)),
            Instruction::ApplyVariable { function, argument } => {
                of_head(function).union(Self::variable(argument))
            }
            Instruction::ApplyGlobal { function, .. } => of_head(function),
            Instruction::ApplyAbstraction { function, body } => {
                of_head(function).union(of(body).under_binder())
            }
        }
    }

    /// The entry a [`FreeVariableTable`] holds for these: never zero, since
    /// the top bit is never set alone.
    const fn as_entry(self) -> u64 {
        self.0 ^ 1 << 63
    }

    /// The free variables a [`FreeVariableTable`] entry holds, unless it
    /// holds nothing yet.
    const fn from_entry(entry: u64) -> Option<Self> {
        if entry == 0 { None } else { Some(Self(entry ^ 1 << 63)) }
    }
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
/// The table is about one program, and a machine that is loaded with
/// another [forgets](Self::forget) it.
pub(crate) struct FreeVariableTable {
    /// For each instruction, its free variables as an
    /// [entry](FreeVariables::as_entry), or zero if they are not known yet.
    /// Memory is taken only for the chunks of instructions that have been
    /// found.
    entries: ChunkedTable<u64>,
    /// The instructions whose free variables are being found, the last
    /// first.
    pending: Vec<CodeId>,
}

impl Default for FreeVariableTable {
    fn default() -> Self {
        Self { entries: ChunkedTable::new(0), pending: Vec::new() }
    }
}

impl FreeVariableTable {
    /// Forgets all it has found, to be about a new program. The memory is
    /// kept for it.
    pub(crate) fn forget(&mut self) {
        self.entries.clear();
        self.pending.clear();
    }

    /// A table that knows the free variables of the code at every position
    /// already, for tests of what uses the table.
    #[cfg(test)]
    pub(crate) fn knowing(free_variables: &[FreeVariables]) -> Self {
        let mut table = Self::default();
        for (position, &free) in free_variables.iter().enumerate() {
            table.record(CodeId::new(position), free);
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

    /// The free variables of `at`, if they have been found.
    fn known(&self, at: CodeId) -> Option<FreeVariables> {
        FreeVariables::from_entry(self.entry(at))
    }

    /// The entry for `at`: zero if its free variables have not been found.
    #[inline(always)]
    fn entry(&self, at: CodeId) -> u64 {
        self.entries.get(at.position())
    }

    fn record(&mut self, at: CodeId, free: FreeVariables) {
        self.entries.set(at.position(), free.as_entry());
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
                let free = FreeVariables::of_instruction(instruction, |operand| {
                    self.known(operand).expect("the operands are found first")
                });
                self.record(next, free);
                self.pending.pop();
            }
        }
        self.known(at).expect("just found")
    }
}

/// The code an instruction refers to whose free variables are part of its
/// own: not that of closed abstractions or globals, which have none.
fn operands(instruction: Instruction) -> [Option<CodeId>; 2] {
    let head = |head: Head| match head.kind() {
        HeadKind::Code(function) => Some(function),
        HeadKind::Variable(_) => None,
    };
    match instruction {
        Instruction::Variable(_)
        | Instruction::Global(_)
        | Instruction::ClosedAbstraction { .. } => [None, None],
        Instruction::Abstraction { body } => [Some(body), None],
        Instruction::Apply { function, argument } => [head(function), Some(argument)],
        Instruction::ApplyVariable { function, .. } | Instruction::ApplyGlobal { function, .. } => {
            [head(function), None]
        }
        Instruction::ApplyAbstraction { function, body } => [head(function), Some(body)],
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{TermStore, TermTree};

    use super::*;
    use crate::machine::code::compile;

    fn set(indices: &[u32]) -> FreeVariables {
        indices.iter().fold(FreeVariables::NONE, |set, &index| {
            set.union(FreeVariables::variable(Index::new(index)))
        })
    }

    /// Whether the variable `index` is free, read through the binders one
    /// at a time as the collector reads a list.
    fn contains(set: FreeVariables, index: u32) -> bool {
        (0..index).fold(set, |set, _| set.under_binder()).includes_first()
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
    fn the_indices_from_sixty_two_on_are_used_together() {
        let far = set(&[1, 500]);
        assert!(contains(far, 1));
        assert!(!contains(far, 61));
        assert!(contains(far, 62) && contains(far, 63) && contains(far, 1_000));
        assert_eq!(set(&[62]), set(&[700]));
    }

    #[test]
    fn going_out_of_a_binder_drops_index_zero_and_lowers_the_others() {
        assert_eq!(set(&[0, 1, 5]).under_binder(), set(&[0, 4]));
        assert_eq!(set(&[0]).under_binder(), FreeVariables::NONE);
        // Index 62 in the body may be index 61 or 62 or more outside it.
        assert_eq!(set(&[62]).under_binder(), set(&[61, 62]));
        assert_eq!(FreeVariables::ALL.under_binder(), FreeVariables::ALL);
    }

    /// The free variables of a tree by the textbook definition, in the form
    /// the collector keeps them.
    fn free_in(tree: &TermTree) -> FreeVariables {
        match tree {
            TermTree::Var(index) => FreeVariables::variable(*index),
            TermTree::Abs(body) => free_in(body).under_binder(),
            TermTree::App(function, argument) => free_in(function).union(free_in(argument)),
        }
    }

    /// Terms with free variables, closed parts that become globals,
    /// variables applied to variables and to abstractions, and an index
    /// past the exact ones.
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
        let deep =
            (0..70).fold(T::app(T::app(T::var(65), T::var(3)), T::var(70)), |body, _| T::abs(body));
        vec![open, closed_inside, deep]
    }

    #[test]
    fn the_table_finds_for_every_instruction_what_its_source_has_free() {
        for tree in examples() {
            for share in [false, true] {
                let mut store = TermStore::new();
                let term = store.insert_tree(&tree);
                let (code, _) = compile(&store, term, share, CodeId::LIMIT).unwrap();
                let expected: Vec<FreeVariables> = (0..code.len())
                    .map(|position| {
                        free_in(&store.extract_tree(code.source(CodeId::new(position))))
                    })
                    .collect();
                // Asked from the last instruction down, most are found on the
                // way to others; asked from the first up, each is found alone.
                let mut downwards = FreeVariableTable::default();
                let mut upwards = FreeVariableTable::default();
                for (position, &free) in expected.iter().enumerate().rev() {
                    let at = CodeId::new(position);
                    assert_eq!(downwards.of(&code, at), free, "{tree:?} at {position}");
                }
                for (position, &free) in expected.iter().enumerate() {
                    let at = CodeId::new(position);
                    assert_eq!(upwards.of(&code, at), free, "{tree:?} at {position}");
                }
            }
        }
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
