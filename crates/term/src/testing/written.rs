//! Trees written down in a few characters.

use crate::tree::TermTree;

/// The variable with the given de Bruijn index: [`TermTree::var`], short
/// enough to write a term with.
#[must_use]
pub fn var(index: u32) -> TermTree {
    TermTree::var(index)
}

/// The abstraction `λ. body`: [`TermTree::abs`], short enough to write a
/// term with.
#[must_use]
pub fn abs(body: TermTree) -> TermTree {
    TermTree::abs(body)
}

/// The application `function argument`: [`TermTree::app`], short enough to
/// write a term with.
#[must_use]
pub fn app(function: TermTree, argument: TermTree) -> TermTree {
    TermTree::app(function, argument)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shorthands_build_the_trees_their_long_forms_build() {
        assert_eq!(var(3), TermTree::var(3));
        assert_eq!(abs(var(0)), TermTree::abs(TermTree::var(0)));
        assert_eq!(
            app(abs(var(0)), var(1)),
            TermTree::app(TermTree::abs(TermTree::var(0)), TermTree::var(1))
        );
    }
}
