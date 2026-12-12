//! Random terms, decoded from bytes.

use proptest::prelude::*;

use crate::tree::TermTree;

/// The deepest nesting a decoded term can have.
const MAX_HEIGHT: u32 = 24;

/// Decodes a term with at most `free_variables` free variables.
#[must_use]
pub fn tree_from_choices(choices: &[u8], free_variables: u32) -> TermTree {
    decode(&mut choices.iter().copied(), free_variables, MAX_HEIGHT)
}

/// Random closed terms, steered by up to `max_choices` bytes.
pub fn closed_trees(max_choices: usize) -> impl Strategy<Value = TermTree> {
    trees(max_choices, 0)
}

/// Random terms with at most `free_variables` free variables.
pub fn trees(max_choices: usize, free_variables: u32) -> impl Strategy<Value = TermTree> {
    proptest::collection::vec(any::<u8>(), 0..=max_choices)
        .prop_map(move |choices| tree_from_choices(&choices, free_variables))
}

fn decode(choices: &mut impl Iterator<Item = u8>, binders: u32, height_left: u32) -> TermTree {
    let smallest = |binders: u32| {
        if binders == 0 { TermTree::abs(TermTree::var(0)) } else { TermTree::var(0) }
    };
    let Some(choice) = choices.next() else {
        return smallest(binders);
    };
    if height_left == 0 {
        return smallest(binders);
    }
    match choice % 8 {
        0 | 1 if binders > 0 => {
            let index = u32::from(choices.next().unwrap_or(0)) % binders;
            TermTree::var(index)
        }
        0..=4 => TermTree::abs(decode(choices, binders + 1, height_left - 1)),
        _ => {
            let function = decode(choices, binders, height_left - 1);
            let argument = decode(choices, binders, height_left - 1);
            TermTree::app(function, argument)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::binding::Depth;
    use crate::testing::small_trees;

    #[test]
    fn empty_choices_decode_to_the_smallest_term() {
        assert_eq!(tree_from_choices(&[], 0), TermTree::abs(TermTree::var(0)));
        assert_eq!(tree_from_choices(&[], 2), TermTree::var(0));
    }

    /// The number of edges on the longest path from the root to a leaf.
    fn height(tree: &TermTree) -> u32 {
        match tree {
            TermTree::Var(_) => 0,
            TermTree::Abs(body) => 1 + height(body),
            TermTree::App(function, argument) => 1 + height(function).max(height(argument)),
        }
    }

    #[test]
    fn a_decoded_term_is_no_deeper_than_the_height_limit_however_many_choices_it_has() {
        for first in 0..8 {
            for second in 0..8 {
                let choices: Vec<u8> = [first, second].repeat(1_000);
                for free_variables in [0, 2] {
                    let tree = tree_from_choices(&choices, free_variables);
                    // A path may end in the smallest closed term, `λ0`, at
                    // the full height.
                    assert!(height(&tree) <= MAX_HEIGHT + 1, "{first}, {second}: {tree:?}");
                }
            }
        }
    }

    #[test]
    fn every_small_term_is_decoded_from_some_short_choices() {
        // Bytes below eight are enough: a choice is read modulo eight.
        let mut sequences: Vec<Vec<u8>> = vec![Vec::new()];
        let mut decoded: [HashSet<TermTree>; 2] = [HashSet::new(), HashSet::new()];
        for _ in 0..6 {
            sequences = sequences
                .iter()
                .flat_map(|sequence| {
                    (0..8).map(move |byte| [sequence.as_slice(), &[byte]].concat())
                })
                .collect();
            for sequence in &sequences {
                for (free_variables, found) in (0..).zip(&mut decoded) {
                    found.insert(tree_from_choices(sequence, free_variables));
                }
            }
        }
        for (free_variables, found) in (0..).zip(&decoded) {
            for tree in small_trees(4, free_variables) {
                assert!(found.contains(&tree), "{tree:?} is never decoded");
            }
        }
    }

    proptest! {
        #[test]
        fn decoded_terms_respect_the_free_variable_bound(
            choices in proptest::collection::vec(any::<u8>(), 0..200),
            free_variables in 0_u32..4,
        ) {
            let tree = tree_from_choices(&choices, free_variables);
            prop_assert!(tree.free_depth() <= Depth::new(free_variables));
        }

        #[test]
        fn a_small_random_term_is_among_the_small_terms(
            choices in proptest::collection::vec(any::<u8>(), 0..12),
            free_variables in 0_u32..3,
        ) {
            let tree = tree_from_choices(&choices, free_variables);
            if tree.size() <= 5 {
                prop_assert!(small_trees(5, free_variables).contains(&tree), "{tree:?}");
            }
        }
    }
}
