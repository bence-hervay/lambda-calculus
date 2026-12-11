//! What the weak strategies call finished.

use lambda_term::{Node, TermId, TermStore};

/// Whether a term is in weak head normal form, where call by name stops: an
/// abstraction, or a variable applied to any arguments at all.
pub fn is_weak_head_normal(store: &TermStore, term: TermId) -> bool {
    let mut head = term;
    loop {
        match store.node(head) {
            Node::Var(_) => return true,
            // Only the whole term may be an abstraction: one in function
            // position is a redex.
            Node::Abs(_) => return head == term,
            Node::App(function, _) => head = function,
        }
    }
}

/// Whether a term has no redex outside its abstractions, where call by
/// value stops: a value, or a term stuck on a variable.
pub fn has_no_redex_outside_abstractions(store: &TermStore, term: TermId) -> bool {
    let mut pending = vec![term];
    while let Some(term) = pending.pop() {
        match store.node(term) {
            Node::Var(_) | Node::Abs(_) => {}
            Node::App(function, argument) => {
                if store.is_abs(function) {
                    return false;
                }
                pending.push(function);
                pending.push(argument);
            }
        }
    }
    true
}
