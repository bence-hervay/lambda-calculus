//! Beta-reduction exactly as a textbook states it.
//!
//! This module is the definition the other engines are tested against. It is
//! written for obviousness, not speed: plain recursion over [`TermTree`], in
//! the formulation of Pierce's *Types and Programming Languages*, chapter 6.
//! Use it on small terms only.

use lambda_term::TermTree;

/// `↑ᵈ_c(t)`: adds `amount` to every variable of `tree` whose index is at
/// least `cutoff`, that is, to every variable free under `cutoff` binders.
///
/// # Panics
///
/// Panics if a variable would leave the representable range, which a
/// well-formed beta-step never causes.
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

/// A term and the number of steps it took to reach it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Normalized {
    /// The normal form.
    pub tree: TermTree,
    /// The number of normal-order beta-steps that led to it.
    pub beta_steps: u64,
}

/// Repeats [`step`] until the term is normal. Returns `None` if that takes
/// more than `max_steps` steps or the term grows beyond `max_size` nodes.
#[must_use]
pub fn normalize(tree: &TermTree, max_steps: u64, max_size: usize) -> Option<Normalized> {
    let mut current = tree.clone();
    for beta_steps in 0..=max_steps {
        if current.size() > max_size {
            return None;
        }
        match step(&current) {
            None => return Some(Normalized { tree: current, beta_steps }),
            Some(next) => current = next,
        }
    }
    None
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
    fn a_discarded_diverging_argument_does_not_matter() {
        // (λ. λ. 0) Ω  →  λ. 0
        let tree = app(abs(identity()), omega());
        assert_eq!(
            normalize(&tree, 10, 1_000),
            Some(Normalized { tree: identity(), beta_steps: 1 })
        );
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
            assert_eq!(
                normalize(&tree, 0, 100),
                Some(Normalized { tree: tree.clone(), beta_steps: 0 })
            );
        }
        assert!(!is_normal(&omega()));
        assert!(!is_normal(&abs(app(var(0), app(identity(), var(0))))));
    }

    #[test]
    fn divergence_and_blow_up_hit_the_limits() {
        assert_eq!(normalize(&omega(), 1_000, 1_000), None);
        // (λ. 0 0 0) (λ. 0 0 0) triples in size with every step.
        let grower = abs(app(app(var(0), var(0)), var(0)));
        assert_eq!(normalize(&app(grower.clone(), grower), u64::MAX, 10_000), None);
    }

    #[test]
    fn step_counts_are_exact() {
        // (λ. 0 0) (I I) → (I I) (I I) → I (I I) → I I → I
        let tree = app(abs(app(var(0), var(0))), app(identity(), identity()));
        assert_eq!(
            normalize(&tree, 10, 1_000),
            Some(Normalized { tree: identity(), beta_steps: 4 })
        );
        assert_eq!(normalize(&tree, 3, 1_000), None, "one step short");
    }
}
