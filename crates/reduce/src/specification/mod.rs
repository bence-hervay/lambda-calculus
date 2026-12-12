//! Beta-reduction exactly as a textbook states it.
//!
//! This module is the definition the other engines are tested against. It is
//! written for obviousness, not speed: plain recursion over [`TermTree`], in
//! the formulation of Pierce's *Types and Programming Languages*, chapter 6.
//!
//! # The inputs it is defined for
//!
//! Small terms only. The functions here keep the signatures of the textbook
//! and report nothing; what they need of their input is stated instead:
//!
//! * They recurse on the host stack as deep as the tree is high, and a step
//!   nests three of them. A caller who cannot bound the height bounds the
//!   size ([`normalize`] takes a [`SizeLimit`]) and sees to the stack.
//! * A step copies the tree, and can square its size: the tree after a step
//!   is built before it can be measured.
//! * Indices are those of [`TermTree`], at most
//!   [`Index::MAX`](lambda_term::Index::MAX). A step raises the free
//!   variables of an argument by one, then by the number of binders of the
//!   body they go under, and lowers them by one at the end. On a tree
//!   whose indices are all smaller than `Index::MAX` less its height, no
//!   step leaves the range; beyond that [`shift`] panics, even where the
//!   term after the step would be within it.

mod limit;
mod normalize;

use lambda_term::TermTree;

pub use self::limit::SizeLimit;
pub use self::normalize::{Normalized, Unfinished, normalize};

/// `↑ᵈ_c(t)`: adds `amount` to every variable of `tree` whose index is at
/// least `cutoff`, that is, to every variable free under `cutoff` binders.
///
/// # Panics
///
/// Panics if a shifted index would be negative or greater than
/// [`Index::MAX`](lambda_term::Index::MAX). The steps of this module shift
/// down only what they have shifted up, and up by no more than the tree is
/// high and one: see [the inputs this module is defined for](self).
#[must_use]
pub fn shift(tree: &TermTree, amount: i64, cutoff: u32) -> TermTree {
    match tree {
        TermTree::Var(index) if index.get() < cutoff => TermTree::Var(*index),
        TermTree::Var(index) => {
            let shifted = i64::from(index.get()) + amount;
            TermTree::var(u32::try_from(shifted).expect("shifted index is representable"))
        }
        TermTree::Abs(body) => TermTree::abs(shift(body, amount, cutoff + 1)),
        TermTree::App(function, argument) => {
            TermTree::app(shift(function, amount, cutoff), shift(argument, amount, cutoff))
        }
    }
}

/// `[j ↦ s]t`: replaces the variable `target` in `tree` by `replacement`.
#[must_use]
pub fn substitute(tree: &TermTree, target: u32, replacement: &TermTree) -> TermTree {
    match tree {
        TermTree::Var(index) if index.get() == target => replacement.clone(),
        TermTree::Var(index) => TermTree::Var(*index),
        TermTree::Abs(body) => {
            TermTree::abs(substitute(body, target + 1, &shift(replacement, 1, 0)))
        }
        TermTree::App(function, argument) => TermTree::app(
            substitute(function, target, replacement),
            substitute(argument, target, replacement),
        ),
    }
}

/// The contractum of the redex `(λ. body) argument`:
/// `↑⁻¹₀([0 ↦ ↑¹₀(argument)] body)`.
#[must_use]
pub fn contract(body: &TermTree, argument: &TermTree) -> TermTree {
    shift(&substitute(body, 0, &shift(argument, 1, 0)), -1, 0)
}

/// Whether `tree` contains no redex.
#[must_use]
pub fn is_normal(tree: &TermTree) -> bool {
    match tree {
        TermTree::Var(_) => true,
        TermTree::Abs(body) => is_normal(body),
        TermTree::App(function, argument) => {
            !matches!(**function, TermTree::Abs(_)) && is_normal(function) && is_normal(argument)
        }
    }
}

/// Performs one step of normal-order reduction: contracts the leftmost
/// outermost redex. Returns `None` if `tree` is in normal form.
///
/// Normal order is the standard of correctness because it is normalising:
/// if a term has a normal form at all, repeating this step reaches it.
#[must_use]
pub fn step(tree: &TermTree) -> Option<TermTree> {
    match tree {
        TermTree::Var(_) => None,
        TermTree::Abs(body) => step(body).map(TermTree::abs),
        TermTree::App(function, argument) => {
            if let TermTree::Abs(body) = &**function {
                return Some(contract(body, argument));
            }
            if let Some(function) = step(function) {
                return Some(TermTree::app(function, (**argument).clone()));
            }
            step(argument).map(|argument| TermTree::app((**function).clone(), argument))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(index: u32) -> TermTree {
        TermTree::var(index)
    }

    fn abs(body: TermTree) -> TermTree {
        TermTree::abs(body)
    }

    fn app(function: TermTree, argument: TermTree) -> TermTree {
        TermTree::app(function, argument)
    }

    fn identity() -> TermTree {
        abs(var(0))
    }

    fn omega() -> TermTree {
        let half = abs(app(var(0), var(0)));
        app(half.clone(), half)
    }

    #[test]
    fn shifting_follows_the_textbook_examples() {
        // TAPL exercise 6.2.2: ↑²(λ.λ. 1 (0 2)) = λ.λ. 1 (0 4)
        let tree = abs(abs(app(var(1), app(var(0), var(2)))));
        assert_eq!(shift(&tree, 2, 0), abs(abs(app(var(1), app(var(0), var(4))))));
        // ↑²(λ. 0 1 (λ. 0 1 2)) = λ. 0 3 (λ. 0 1 4)
        let tree = abs(app(app(var(0), var(1)), abs(app(app(var(0), var(1)), var(2)))));
        let expected = abs(app(app(var(0), var(3)), abs(app(app(var(0), var(1)), var(4)))));
        assert_eq!(shift(&tree, 2, 0), expected);
    }

    #[test]
    fn substitution_renumbers_under_binders() {
        // [0 ↦ 1] (λ. 1)  =  λ. 2      (TAPL exercise 6.2.5, in indices)
        assert_eq!(substitute(&abs(var(1)), 0, &var(1)), abs(var(2)));
        // [0 ↦ 1] (0 (λ. λ. 2))  =  1 (λ. λ. 3)
        let tree = app(var(0), abs(abs(var(2))));
        assert_eq!(substitute(&tree, 0, &var(1)), app(var(1), abs(abs(var(3)))));
    }

    #[test]
    fn contraction_removes_the_binder() {
        // (λ. 1 0 2) (λ. 0)  →  0 (λ. 0) 1     (TAPL §6.3)
        let body = app(app(var(1), var(0)), var(2));
        assert_eq!(contract(&body, &identity()), app(app(var(0), identity()), var(1)));
    }

    #[test]
    fn normal_order_contracts_the_leftmost_outermost_redex_first() {
        // (λ. 0 0) ((λ. 0) (λ. 0)): the outer redex goes first, duplicating the inner.
        let inner = app(identity(), identity());
        let tree = app(abs(app(var(0), var(0))), inner.clone());
        assert_eq!(step(&tree), Some(app(inner.clone(), inner)));
    }

    #[test]
    fn reduction_continues_under_binders_and_in_arguments() {
        let redex = app(identity(), var(0));
        assert_eq!(step(&abs(redex.clone())), Some(abs(var(0))));
        assert_eq!(step(&abs(app(var(0), redex))), Some(abs(app(var(0), var(0)))));
    }

    #[test]
    fn normal_forms_do_not_step() {
        for tree in [var(0), identity(), abs(app(var(0), identity())), app(var(1), var(0))] {
            assert!(is_normal(&tree));
            assert_eq!(step(&tree), None);
        }
        assert!(!is_normal(&omega()));
        assert!(!is_normal(&abs(app(var(0), app(identity(), var(0))))));
    }

    #[test]
    fn an_index_just_inside_the_range_survives_a_contraction() {
        use lambda_term::Index;

        // The argument is raised by one before it is put in place, and
        // lowered again afterwards: one below the largest index fits.
        let nearly_last = var(Index::MAX.get() - 1);
        assert_eq!(contract(&var(0), &nearly_last), nearly_last);
        let last = var(Index::MAX.get());
        assert_eq!(shift(&last, 0, 0), last);
    }

    #[test]
    #[should_panic(expected = "Index::MAX")]
    fn raising_the_largest_index_is_outside_what_the_module_is_defined_for() {
        // Even at the root, where the stepper leaves the argument alone.
        let _ = contract(&var(0), &var(lambda_term::Index::MAX.get()));
    }

    #[test]
    #[should_panic(expected = "shifted index is representable")]
    fn lowering_the_smallest_index_is_outside_what_the_module_is_defined_for() {
        let _ = shift(&var(0), -1, 0);
    }
}
