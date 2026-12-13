//! Translating terms into instructions.

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{StoreId, TermId, TermStore, TermTable};

use super::{Code, CodeId, GlobalId, Head, Instruction};
use crate::machine::error::MachineError;

/// How a compiled subterm is referred to from the term around it.
#[derive(Clone, Copy)]
struct Compiled {
    /// The instruction that evaluates the subterm.
    code: CodeId,
    /// Set if the subterm is evaluated through a shared global.
    global: Option<GlobalId>,
}

impl Compiled {
    /// Stands for a subterm that the program had no room for.
    const LEFT_OUT: Self = Self { code: CodeId::from_raw(0), global: None };
}

/// Compiles `root` and returns the program together with its entry point.
///
/// Each distinct subterm is compiled once, so the program is as large as the
/// term's graph: one instruction for every distinct subterm, and a second
/// for every closed application that is shared.
///
/// Closed subterms get special treatment, because they mean the same thing
/// wherever they occur and never need an environment:
///
/// * A closed abstraction is a constant. It becomes a global, a single thunk
///   that every use as an argument passes on, so using it allocates nothing
///   and retains nothing.
/// * A closed application is a computation whose result is the same every
///   time. With `share_closed_subterms` it becomes a global too, so that it
///   runs at most once.
///
/// # Errors
///
/// Returns [`MachineError::ProgramTooLarge`] if the term needs more than
/// `limit` instructions. The number it needs is still worked out, on the
/// graph, but no more than `limit` instructions are ever built.
#[cfg(test)]
pub(crate) fn compile(
    store: &TermStore,
    root: TermId,
    share_closed_subterms: bool,
    limit: u32,
) -> Result<(Code, CodeId), MachineError> {
    let mut code = Code::default();
    let (entry, _) =
        Compiler::default().compile_into(&mut code, store, root, share_closed_subterms, limit)?;
    Ok((code, entry))
}

/// Compiles one term after another into one program, with its table of the
/// subterms compiled so far.
///
/// The terms of one store share the program: a term whose subterms were
/// compiled for an earlier term costs only its new subterms, and one that
/// was compiled whole costs a look-up. A term of another store, or one that
/// does not fit beside the program, replaces it, in the memory it took.
///
/// The table is a [`TermTable`], which finds a subterm without hashing it:
/// entering a term of ten million nodes into a session, its copy
/// included, takes about 30% less time than with a hash map, whose
/// lookups and growth went to memory a node at a time.
#[derive(Default)]
pub(crate) struct Compiler {
    compiled: TermTable<Compiled>,
    /// The store whose terms the program and the table hold, and whether
    /// closed applications are shared in them; `None` when they hold
    /// nothing that can be added to, before the first term and after a
    /// term that did not fit.
    program_of: Option<(StoreId, bool)>,
}

/// What compiling a term did to the program that was there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Program {
    /// It is still there, with the new term's code added: every code and
    /// global it had means what it meant.
    Extended,
    /// It was replaced by the new term's.
    Replaced,
}

impl Compiler {
    /// [`compile`], into `code`: added to the program it holds if that
    /// program is of earlier terms of `store`, compiled with the same
    /// choice of sharing, and the term fits beside it within `limit`;
    /// otherwise in place of it, in the memory it took. Returns the entry
    /// point and what became of the program.
    ///
    /// # Errors
    ///
    /// Those of [`compile`], when the term does not fit in a program of its
    /// own. `code` is then left holding part of a program, which must not
    /// be run, and the next term replaces it.
    pub(crate) fn compile_into(
        &mut self,
        code: &mut Code,
        store: &TermStore,
        root: TermId,
        share_closed_subterms: bool,
        limit: u32,
    ) -> Result<(CodeId, Program), MachineError> {
        let program_of = (store.identity(), share_closed_subterms);
        if self.program_of == Some(program_of) {
            let entry =
                compile_with(code, &mut self.compiled, store, root, share_closed_subterms, limit);
            if let Ok(entry) = entry {
                return Ok((entry, Program::Extended));
            }
        }
        // Nothing to add to, or the term did not fit beside what was there.
        self.program_of = None;
        self.compiled.clear();
        code.clear();
        let entry =
            compile_with(code, &mut self.compiled, store, root, share_closed_subterms, limit)?;
        self.program_of = Some(program_of);
        Ok((entry, Program::Replaced))
    }

    /// [`compile`], into `code`, added to the program it holds, which
    /// stays as it is: for a machine with code of earlier terms still to
    /// run. The program must be of earlier terms of `store`, compiled with
    /// the same choice of sharing, unless it is empty.
    ///
    /// # Errors
    ///
    /// Those of [`compile`], when the term does not fit beside the program
    /// within `limit`; the instructions it states are those the program
    /// would have needed. Nothing has changed then, at the cost of making
    /// the table again from the program, a pass over it.
    ///
    /// # Panics
    ///
    /// Panics if the program is of another store or another choice of
    /// sharing.
    pub(crate) fn compile_beside(
        &mut self,
        code: &mut Code,
        store: &TermStore,
        root: TermId,
        share_closed_subterms: bool,
        limit: u32,
    ) -> Result<CodeId, MachineError> {
        let program_of = (store.identity(), share_closed_subterms);
        match self.program_of {
            Some(held) => assert_eq!(held, program_of, "a program is added to by its own store"),
            None => {
                assert_eq!(code.len(), 0, "a program is added to by its own store");
                self.compiled.clear();
            }
        }
        let (instructions, globals) = (code.len(), code.global_count());
        match compile_with(code, &mut self.compiled, store, root, share_closed_subterms, limit) {
            Ok(entry) => {
                self.program_of = Some(program_of);
                Ok(entry)
            }
            Err(error) => {
                code.truncate(instructions, globals);
                self.compiled = table_of(code, store);
                Err(error)
            }
        }
    }

    /// Takes `code` as the program, compacted from the one the compiler
    /// held into `store`: the table is made again from its instructions,
    /// with what compiling each subterm would give.
    ///
    /// Costs a pass over the program; the memory of the table before is
    /// given back.
    pub(crate) fn rebuild(&mut self, code: &Code, store: &TermStore, share_closed_subterms: bool) {
        self.compiled = table_of(code, store);
        self.program_of = Some((store.identity(), share_closed_subterms));
    }

    /// The number of subterms whose code the table holds.
    #[cfg(test)]
    pub(crate) fn remembered(&self) -> usize {
        self.compiled.len()
    }
}

/// The table of what compiling each subterm of `code`, a program of terms
/// of `store`, gives: what the compiler would hold had it compiled them.
fn table_of(code: &Code, store: &TermStore) -> TermTable<Compiled> {
    let mut constant_of = vec![None; code.len()];
    for position in 0..code.global_count() {
        let global = GlobalId::new(position);
        if let Instruction::ClosedAbstraction { .. } = code.instruction(code.global_body(global)) {
            constant_of[code.global_body(global).position()] = Some(global);
        }
    }
    let mut compiled = TermTable::new();
    compiled.attach(store);
    for (position, &constant) in constant_of.iter().enumerate() {
        let at = CodeId::new(position);
        let global = match code.instruction(at) {
            Instruction::Global(global) => Some(global),
            Instruction::ClosedAbstraction { .. } => {
                debug_assert!(constant.is_some(), "a closed abstraction keeps its global");
                constant
            }
            Instruction::Variable(_)
            | Instruction::Abstraction { .. }
            | Instruction::Apply { .. }
            | Instruction::ApplyVariable { .. }
            | Instruction::ApplyGlobal { .. }
            | Instruction::ApplyAbstraction { .. } => None,
        };
        // A shared computation has two instructions of one subterm, and
        // the one through its global, which comes second, is what the
        // subterm compiles to.
        compiled.insert(code.source(at), Compiled { code: at, global });
    }
    compiled
}

/// [`Compiler::compile_into`], adding to `code` and to the table `memo` of
/// what it holds, which describe one program with nothing missing.
fn compile_with(
    code: &mut Code,
    memo: &mut TermTable<Compiled>,
    store: &TermStore,
    root: TermId,
    share_closed_subterms: bool,
    limit: u32,
) -> Result<CodeId, MachineError> {
    let entry = tabulate(store, root, memo, |term, folded| {
        let shared_application =
            matches!(folded, Folded::App(..)) && share_closed_subterms && store.is_closed(term);
        let needed = if shared_application { 2 } else { 1 };
        if !code.has_room_for(needed, limit) {
            code.missing += u64::from(needed);
            return Compiled::LEFT_OUT;
        }
        match folded {
            Folded::Var(index) => {
                Compiled { code: code.emit(Instruction::Variable(index), term), global: None }
            }
            Folded::Abs(body) if store.is_closed(term) => {
                let abstraction =
                    code.emit(Instruction::ClosedAbstraction { body: body.code }, term);
                Compiled { code: abstraction, global: Some(code.declare_global(abstraction)) }
            }
            Folded::Abs(body) => {
                let instruction = Instruction::Abstraction { body: body.code };
                Compiled { code: code.emit(instruction, term), global: None }
            }
            Folded::App(function, argument) => {
                let function = match code.instruction(function.code) {
                    Instruction::Variable(index) => Head::variable(index),
                    _ => Head::code(function.code),
                };
                // An argument with a global is not looked at: it is often a
                // subterm compiled long before, such as a letter of an
                // alphabet a row of weights is spelled in, whose code is
                // far from the code being written.
                let instruction = match argument.global {
                    Some(global) => Instruction::ApplyGlobal { function, argument: global },
                    None => match code.instruction(argument.code) {
                        Instruction::Variable(index) => {
                            Instruction::ApplyVariable { function, argument: index }
                        }
                        Instruction::Abstraction { body } => {
                            Instruction::ApplyAbstraction { function, body }
                        }
                        Instruction::ClosedAbstraction { .. }
                        | Instruction::Global(_)
                        | Instruction::Apply { .. }
                        | Instruction::ApplyVariable { .. }
                        | Instruction::ApplyGlobal { .. }
                        | Instruction::ApplyAbstraction { .. } => {
                            Instruction::Apply { function, argument: argument.code }
                        }
                    },
                };
                let application = code.emit(instruction, term);
                if shared_application {
                    let global = code.declare_global(application);
                    Compiled {
                        code: code.emit(Instruction::Global(global), term),
                        global: Some(global),
                    }
                } else {
                    Compiled { code: application, global: None }
                }
            }
        }
    });
    if code.missing > 0 {
        let instructions = (code.len() as u64).saturating_add(code.missing);
        return Err(MachineError::ProgramTooLarge { instructions, limit });
    }
    Ok(entry.code)
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermTree};

    use super::*;

    fn compile_tree(tree: &TermTree, share: bool) -> (Code, CodeId, TermStore) {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        let (code, entry) = compile(&store, term, share, CodeId::LIMIT).unwrap();
        (code, entry, store)
    }

    /// The number of instructions `tree` compiles to, and the error for
    /// every limit below it.
    #[track_caller]
    fn assert_needs(tree: &TermTree, share: bool, instructions: u32) {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        let (code, _) = compile(&store, term, share, instructions).unwrap();
        assert_eq!(code.len(), instructions as usize);
        for limit in 0..instructions {
            assert_eq!(
                compile(&store, term, share, limit).map(|(code, _)| code.len()),
                Err(MachineError::ProgramTooLarge { instructions: u64::from(instructions), limit }),
                "limit {limit}"
            );
        }
    }

    #[test]
    fn a_program_past_the_limit_is_measured_and_not_built() {
        // λ. 0 ((λ. 0) (λ. 0)): five distinct subterms, and the closed
        // application takes a second instruction when it is shared.
        let identity = TermTree::abs(TermTree::var(0));
        let closed = TermTree::app(identity.clone(), identity);
        let tree = TermTree::abs(TermTree::app(TermTree::var(0), closed));
        assert_needs(&tree, false, 5);
        assert_needs(&tree, true, 6);
        // A closed application at the root: its two instructions fit or
        // neither is emitted.
        let identity = TermTree::abs(TermTree::var(0));
        let root = TermTree::app(identity.clone(), identity);
        assert_needs(&root, false, 3);
        assert_needs(&root, true, 4);
        assert_needs(&TermTree::var(5), true, 1);
    }

    #[test]
    fn the_size_of_a_program_is_worked_out_on_the_graph() {
        // A term of 2^60 nodes as a tree and 61 as a graph.
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..60 {
            term = store.app(term, term);
        }
        assert_eq!(
            compile(&store, term, true, 10).map(|(code, _)| code.len()),
            Err(MachineError::ProgramTooLarge { instructions: 61, limit: 10 })
        );
        assert_eq!(compile(&store, term, true, 61).map(|(code, _)| code.len()), Ok(61));
    }

    #[test]
    fn each_distinct_subterm_is_compiled_once() {
        // (λ. 0 0) (λ. 0 0): the two halves are one subterm.
        let half = TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(0)));
        let (code, entry, _) = compile_tree(&TermTree::app(half.clone(), half), false);
        // Variable, ApplyVariable, ClosedAbstraction, ApplyGlobal.
        assert_eq!(code.instructions.len(), 4);
        assert!(matches!(code.instruction(entry), Instruction::ApplyGlobal { .. }));
        assert_eq!(code.global_count(), 1, "the closed abstraction is a constant");
    }

    #[test]
    fn arguments_are_classified_by_what_they_are() {
        // λ. λ. 1 0 (1 0) (λ. 1) (λ. 0)
        let inner = TermTree::app(TermTree::var(1), TermTree::var(0));
        let tree = TermTree::abs(TermTree::abs(TermTree::app(
            TermTree::app(TermTree::app(inner.clone(), inner), TermTree::abs(TermTree::var(1))),
            TermTree::abs(TermTree::var(0)),
        )));
        let (code, _, _) = compile_tree(&tree, true);
        let count = |wanted: fn(&Instruction) -> bool| {
            code.instructions.iter().filter(|instruction| wanted(instruction)).count()
        };
        assert_eq!(
            count(
                |i| matches!(i, Instruction::ApplyVariable { argument, .. } if *argument == Index::ZERO)
            ),
            1
        );
        assert_eq!(count(|i| matches!(i, Instruction::Apply { .. })), 1);
        assert_eq!(count(|i| matches!(i, Instruction::ApplyAbstraction { .. })), 1);
        assert_eq!(count(|i| matches!(i, Instruction::ApplyGlobal { .. })), 1);
        assert_eq!(count(|i| matches!(i, Instruction::Abstraction { .. })), 2);
        assert_eq!(count(|i| matches!(i, Instruction::ClosedAbstraction { .. })), 2);
        assert_eq!(code.global_count(), 2, "the closed argument and the whole term");
    }

    #[test]
    fn closed_applications_become_globals_only_when_sharing_is_on() {
        // λ. 0 ((λ. 0) (λ. 0))
        let identity = TermTree::abs(TermTree::var(0));
        let closed = TermTree::app(identity.clone(), identity);
        let tree = TermTree::abs(TermTree::app(TermTree::var(0), closed));

        let (shared, _, store) = compile_tree(&tree, true);
        assert_eq!(shared.global_count(), 3, "the identity, the application, the whole term");
        for global in 0..shared.global_count() {
            let body = shared.global_body(GlobalId::new(global));
            assert!(store.is_closed(shared.source(body)));
        }
        assert!(shared.instructions.iter().any(|i| matches!(i, Instruction::Global(_))));

        let (plain, _, _) = compile_tree(&tree, false);
        assert_eq!(plain.global_count(), 2, "the identity and the whole term");
        assert!(plain.instructions.iter().all(|i| !matches!(i, Instruction::Global(_))));
        assert!(plain.instructions.iter().any(|i| matches!(i, Instruction::Apply { .. })));
    }

    #[test]
    fn a_closed_root_application_is_entered_through_its_global() {
        let identity = TermTree::abs(TermTree::var(0));
        let (code, entry, _) = compile_tree(&TermTree::app(identity.clone(), identity), true);
        assert!(matches!(code.instruction(entry), Instruction::Global(_)));
    }

    /// The instructions of `code` from `start` on, with their sources.
    fn emitted(code: &Code, start: usize) -> Vec<(Instruction, TermId)> {
        (start..code.len())
            .map(|position| (code.instructions[position], code.sources[position]))
            .collect()
    }

    #[test]
    fn a_term_of_the_same_store_adds_only_its_new_subterms() {
        for share in [true, false] {
            let mut store = TermStore::new();
            // λ. 0 0, then λ. (λ. 0 0) 0, which holds it.
            let self_application = store
                .insert_tree(&TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(0))));
            let x = store.var(Index::ZERO);
            let applied = store.app(self_application, x);
            let holding = store.abs(applied);
            let (mut code, mut compiler) = (Code::default(), Compiler::default());
            let compile = |code: &mut Code, compiler: &mut Compiler, term| {
                compiler.compile_into(code, &store, term, share, CodeId::LIMIT).unwrap()
            };
            let (first, program) = compile(&mut code, &mut compiler, self_application);
            assert_eq!(program, Program::Replaced);
            let before = code.len();
            let (entry, program) = compile(&mut code, &mut compiler, holding);
            assert_eq!(program, Program::Extended);
            // The application and the abstraction around it; the variable
            // and the self-application are there already.
            let added = emitted(&code, before);
            assert_eq!(
                added.iter().map(|&(_, source)| source).collect::<Vec<_>>(),
                [applied, holding]
            );
            assert_eq!(code.source(entry), holding);
            // A term compiled already costs a look-up and adds nothing.
            let after = code.len();
            assert_eq!(
                compile(&mut code, &mut compiler, self_application),
                (first, Program::Extended)
            );
            assert_eq!(code.len(), after);
            // One instruction for each distinct subterm: none is a closed
            // application.
            assert_eq!(compiler.remembered(), code.len());
            // The program is the one compiling the holding term alone gives,
            // but for the order of its instructions.
            let (alone, _) = super::compile(&store, holding, share, CodeId::LIMIT).unwrap();
            assert_eq!(alone.len(), code.len());
            assert_eq!(alone.global_count(), code.global_count());
        }
    }

    #[test]
    fn a_term_of_another_store_or_sharing_replaces_the_program() {
        let tree = TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(0)));
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let other = store.clone();
        let (mut code, mut compiler) = (Code::default(), Compiler::default());
        let mut compile = |store: &TermStore, share| {
            compiler.compile_into(&mut code, store, term, share, CodeId::LIMIT).unwrap().1
        };
        assert_eq!(compile(&store, true), Program::Replaced);
        assert_eq!(compile(&store, true), Program::Extended);
        assert_eq!(compile(&other, true), Program::Replaced, "a clone is another store");
        assert_eq!(compile(&other, false), Program::Replaced);
        assert_eq!(compile(&other, false), Program::Extended);
    }

    #[test]
    fn a_term_that_does_not_fit_beside_the_program_replaces_it() {
        let mut store = TermStore::new();
        // Two terms with no subterm in common: λ. 0 and λ λ. 1.
        let first = store.insert_tree(&TermTree::abs(TermTree::var(0)));
        let second = store.insert_tree(&TermTree::abs(TermTree::abs(TermTree::var(1))));
        let (mut code, mut compiler) = (Code::default(), Compiler::default());
        let limit = 3;
        let (_, program) = compiler.compile_into(&mut code, &store, first, true, limit).unwrap();
        assert_eq!((program, code.len()), (Program::Replaced, 2));
        let (entry, program) =
            compiler.compile_into(&mut code, &store, second, true, limit).unwrap();
        assert_eq!((program, code.len()), (Program::Replaced, 3));
        assert_eq!(code.source(entry), second);
        // What did not fit is not remembered: the first term is compiled
        // again, and replaces the second.
        let (_, program) = compiler.compile_into(&mut code, &store, first, true, limit).unwrap();
        assert_eq!((program, code.len()), (Program::Replaced, 2));
    }

    #[test]
    fn after_a_term_too_large_for_a_program_of_its_own_the_next_starts_afresh() {
        let mut store = TermStore::new();
        let small = store.insert_tree(&TermTree::abs(TermTree::var(0)));
        let large =
            store.insert_tree(&TermTree::abs(TermTree::abs(TermTree::abs(TermTree::var(2)))));
        let (mut code, mut compiler) = (Code::default(), Compiler::default());
        compiler.compile_into(&mut code, &store, small, true, 3).unwrap();
        assert_eq!(
            compiler.compile_into(&mut code, &store, large, true, 3),
            Err(MachineError::ProgramTooLarge { instructions: 4, limit: 3 })
        );
        let (entry, program) = compiler.compile_into(&mut code, &store, small, true, 3).unwrap();
        assert_eq!((program, code.len()), (Program::Replaced, 2));
        assert_eq!(code.source(entry), small);
    }

    #[test]
    fn a_term_that_does_not_fit_beside_a_running_program_changes_nothing() {
        let mut store = TermStore::new();
        let first = store.insert_tree(&TermTree::abs(TermTree::var(0)));
        // λ. 0 (λ λ. 1), too large, and λ λ. 1, part of it, which fits.
        let part = TermTree::abs(TermTree::abs(TermTree::var(1)));
        let large =
            store.insert_tree(&TermTree::abs(TermTree::app(TermTree::var(0), part.clone())));
        let part = store.insert_tree(&part);
        let (mut code, mut compiler) = (Code::default(), Compiler::default());
        let limit = 5;
        compiler.compile_beside(&mut code, &store, first, true, limit).unwrap();
        let before = emitted(&code, 0);
        assert_eq!(
            compiler.compile_beside(&mut code, &store, large, true, limit),
            Err(MachineError::ProgramTooLarge { instructions: 7, limit })
        );
        assert_eq!(emitted(&code, 0), before);
        assert_eq!(compiler.remembered(), before.len());
        // What the large term had compiled of its part before it ran out of
        // room is forgotten with it, so the part is compiled whole.
        let entry = compiler.compile_beside(&mut code, &store, part, true, limit).unwrap();
        assert_eq!(code.source(entry), part);
        assert_eq!(code.len(), 5);
        let sources = |code: &Code, start| -> Vec<TermId> {
            emitted(code, start).into_iter().map(|(_, source)| source).collect()
        };
        let (alone, _) = super::compile(&store, part, true, limit).unwrap();
        assert_eq!(sources(&alone, 0), sources(&code, 2));
    }
}
