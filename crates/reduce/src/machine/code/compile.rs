//! Translating terms into instructions.

use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{TermId, TermStore};

use super::{Code, CodeId, GlobalId, Instruction};

/// How a compiled subterm is referred to from the term around it.
#[derive(Clone, Copy)]
struct Compiled {
    /// The instruction that evaluates the subterm.
    code: CodeId,
    /// Set if the subterm is evaluated through a shared global.
    global: Option<GlobalId>,
}

/// Compiles `root` and returns the program together with its entry point.
///
/// Each distinct subterm is compiled once, so the program is as large as the
/// term's graph.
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
pub(crate) fn compile(
    store: &TermStore,
    root: TermId,
    share_closed_subterms: bool,
) -> (Code, CodeId) {
    let mut code = Code::default();
    let mut memo: FoldMemo<Compiled> = FoldMemo::default();
    let entry = fold(store, root, &mut memo, |term, folded| match folded {
        Folded::Var(index) => {
            Compiled { code: code.emit(Instruction::Variable(index), term), global: None }
        }
        Folded::Abs(body) if store.is_closed(term) => {
            let abstraction = code.emit(Instruction::ClosedAbstraction { body: body.code }, term);
            Compiled { code: abstraction, global: Some(code.declare_global(abstraction)) }
        }
        Folded::Abs(body) => {
            let instruction = Instruction::Abstraction { body: body.code };
            Compiled { code: code.emit(instruction, term), global: None }
        }
        Folded::App(function, argument) => {
            let function = function.code;
            let instruction = match (argument.global, code.instruction(argument.code)) {
                (Some(global), _) => Instruction::ApplyGlobal { function, argument: global },
                (None, Instruction::Variable(index)) => {
                    Instruction::ApplyVariable { function, argument: index }
                }
                (None, Instruction::Abstraction { body }) => {
                    Instruction::ApplyAbstraction { function, body }
                }
                (None, _) => Instruction::Apply { function, argument: argument.code },
            };
            let application = code.emit(instruction, term);
            if share_closed_subterms && store.is_closed(term) {
                let global = code.declare_global(application);
                Compiled {
                    code: code.emit(Instruction::Global(global), term),
                    global: Some(global),
                }
            } else {
                Compiled { code: application, global: None }
            }
        }
    });
    (code, entry.code)
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermTree};

    use super::*;

    fn compile_tree(tree: &TermTree, share: bool) -> (Code, CodeId, TermStore) {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        let (code, entry) = compile(&store, term, share);
        (code, entry, store)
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
}
