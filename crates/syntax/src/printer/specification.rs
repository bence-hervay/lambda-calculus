//! What printing means, on trees, written as plainly as possible.
//!
//! The printers of this crate walk a store with a stack of their own and
//! measure texts without writing them. These functions do neither: they
//! recurse over a [`TermTree`] and build strings, and they are what the
//! printers are tested against. They are for small terms only.

use lambda_term::TermTree;

use crate::LambdaSymbol;
use crate::de_bruijn::IndexBase;
use crate::named::default_name;

/// Where a term stands: at the top or as a body, as a function, or as an
/// argument.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Body,
    Function,
    Argument,
}

/// `text`, in parentheses if `needed`.
fn parenthesised(text: String, needed: bool) -> String {
    if needed { format!("({text})") } else { text }
}

/// The named notation of `tree`, with `free_variables` as the names of its
/// innermost free variables, outermost first.
///
/// Every binder is named after its depth: the binder under `n` others gets
/// the `n`-th generated name that is not one of the given names, counting
/// the free variables that have no given name as the outermost binders.
pub(crate) fn named(tree: &TermTree, free_variables: &[&str], lambda: LambdaSymbol) -> String {
    let needed = tree.free_depth().get() as usize;
    let unnamed = needed.saturating_sub(free_variables.len());
    let mut scope: Vec<String> = (0..unnamed)
        .map(|position| unreserved_name(free_variables, position))
        .chain(free_variables.iter().map(|&name| name.to_owned()))
        .collect();
    named_at(tree, Place::Body, &mut scope, free_variables, lambda)
}

fn named_at(
    tree: &TermTree,
    place: Place,
    scope: &mut Vec<String>,
    given: &[&str],
    lambda: LambdaSymbol,
) -> String {
    match tree {
        TermTree::Var(index) => scope[scope.len() - 1 - index.get() as usize].clone(),
        TermTree::Abs(_) => {
            // Directly nested abstractions are written with one lambda.
            let mut binders = Vec::new();
            let mut body = tree;
            while let TermTree::Abs(inner) = body {
                let name = unreserved_name(given, scope.len() - given.len());
                scope.push(name.clone());
                binders.push(name);
                body = inner;
            }
            let body = named_at(body, Place::Body, scope, given, lambda);
            scope.truncate(scope.len() - binders.len());
            let text = format!("{}{}. {body}", lambda.as_str(), binders.join(" "));
            parenthesised(text, place != Place::Body)
        }
        TermTree::App(function, argument) => {
            let function = named_at(function, Place::Function, scope, given, lambda);
            let argument = named_at(argument, Place::Argument, scope, given, lambda);
            parenthesised(format!("{function} {argument}"), place == Place::Argument)
        }
    }
}

/// The `position`-th generated name that is not among `reserved`.
fn unreserved_name(reserved: &[&str], position: usize) -> String {
    (0..)
        .map(default_name)
        .filter(|candidate| !reserved.contains(&candidate.as_str()))
        .nth(position)
        .expect("the names never run out")
}

/// The de Bruijn notation of `tree`.
pub(crate) fn de_bruijn(tree: &TermTree, base: IndexBase, lambda: LambdaSymbol) -> String {
    de_bruijn_at(tree, Place::Body, base, lambda)
}

fn de_bruijn_at(tree: &TermTree, place: Place, base: IndexBase, lambda: LambdaSymbol) -> String {
    match tree {
        TermTree::Var(index) => (u64::from(index.get()) + u64::from(base.offset())).to_string(),
        TermTree::Abs(body) => {
            let body = de_bruijn_at(body, Place::Body, base, lambda);
            parenthesised(format!("{} {body}", lambda.as_str()), place != Place::Body)
        }
        TermTree::App(function, argument) => {
            let function = de_bruijn_at(function, Place::Function, base, lambda);
            let argument = de_bruijn_at(argument, Place::Argument, base, lambda);
            parenthesised(format!("{function} {argument}"), place == Place::Argument)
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

    #[test]
    fn the_specification_prints_the_textbook_examples() {
        let s = abs(abs(abs(app(app(var(2), var(0)), app(var(1), var(0))))));
        assert_eq!(named(&s, &[], LambdaSymbol::Greek), "λa b c. a c (b c)");
        assert_eq!(de_bruijn(&s, IndexBase::Zero, LambdaSymbol::Greek), "λ λ λ 2 0 (1 0)");
        assert_eq!(de_bruijn(&s, IndexBase::One, LambdaSymbol::Backslash), "\\ \\ \\ 3 1 (2 1)");
        let omega = app(abs(app(var(0), var(0))), abs(app(var(0), var(0))));
        assert_eq!(named(&omega, &[], LambdaSymbol::Backslash), "(\\a. a a) (\\a. a a)");
        assert_eq!(de_bruijn(&omega, IndexBase::Zero, LambdaSymbol::Greek), "(λ 0 0) (λ 0 0)");
        let open = abs(app(app(var(3), var(2)), app(var(1), var(0))));
        assert_eq!(named(&open, &["b", "a"], LambdaSymbol::Greek), "λd. c b (a d)");
    }
}
