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
    let spine = under(150, (1..200).fold(T::var(0), |spine, index| T::app(spine, T::var(index))));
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
                .map(|position| free_in(&store.extract_tree(code.source(CodeId::new(position)))))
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
