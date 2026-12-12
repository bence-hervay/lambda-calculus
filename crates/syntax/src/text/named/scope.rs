//! The names a term is printed with, and how long they are.

use std::ops::Range;

use lambda_term::Depth;

use super::names::NameSupply;
use crate::text::printer::ScopeLevel;

/// The name of every binder a term is printed under or contains, by level.
///
/// From the outside in, a scope holds:
///
/// 1. generated names for the free variables that reach past the names the
///    caller gave, if there are any;
/// 2. the names the caller gave to free variables;
/// 3. generated names for the binders of the term itself, in the order they
///    are entered.
///
/// The generated names come from one supply that skips the given names, so
/// no two names in scope are ever the same.
///
/// A scope answers two questions: what the name at a level *is*, which a
/// printer asks as it writes, and how *long* it is, which is asked when the
/// length of a text is computed without writing it. The second never
/// generates a name: lengths are worked out from where the supply's names
/// gain a digit. The first generates the one name asked for, whatever the
/// level: a scope holds the given names, a few numbers about the supply,
/// and the last name it handed out, and nothing in proportion to the
/// number of levels.
///
/// # Why binders avoid every free variable
///
/// The binders of the term are named after all free variables in scope,
/// whether the term uses them or not, so `λ. 9` with nine free variables
/// prints as `λj. a`, its binder skipping `a` to `i`. Avoiding only the
/// free variables that occur would read better, but which ones occur is a
/// fact about every position of the term as a tree: one shared subterm
/// reaches different free variables at different depths. Finding them takes
/// a visit for each depth at which each subterm with free variables
/// occurs, a number that can grow with the square of the graph, while
/// measuring the text takes one visit for each distinct subterm. Naming by
/// level keeps the name of a level a function of the level alone, and that
/// is what lets the length be measured on the graph. A binder pays for it
/// with a longer name: under the most free variables a term can have, eight
/// bytes longer at most.
pub(super) struct Scope<'names> {
    given: &'names [&'names str],
    /// How many free variables receive generated names.
    generated_free: u64,
    supply: NameSupply,
    /// The positions in the supply at which names grow longer, ascending.
    length_steps: Vec<u64>,
    /// The levels whose name is not as long as that of the level before,
    /// ascending.
    length_changes: Vec<u64>,
}

impl<'names> Scope<'names> {
    /// The scope for a term of this free depth, whose innermost free
    /// variables are called `given`, outermost first.
    pub(super) fn new(given: &'names [&'names str], free_depth: Depth) -> Self {
        let supply = NameSupply::new(given);
        let mut scope = Self {
            given,
            generated_free: u64::from(free_depth.get()).saturating_sub(given.len() as u64),
            length_steps: supply.length_steps(),
            supply,
            length_changes: Vec::new(),
        };
        scope.length_changes = scope.find_length_changes();
        scope
    }

    /// The number of names around the term: the level its outermost binder
    /// receives.
    pub(super) fn outermost_level(&self) -> ScopeLevel {
        ScopeLevel::new(self.generated_free + self.given_count())
    }

    /// The name of the binder at `level`.
    pub(super) fn name(&mut self, level: ScopeLevel) -> &str {
        match self.place(level) {
            Place::Given(position) => self.given[position],
            Place::Generated(position) => self.supply.name(position),
        }
    }

    /// The length in bytes of [`name`](Self::name) at `level`.
    pub(super) fn name_length(&self, level: ScopeLevel) -> u64 {
        match self.place(level) {
            Place::Given(position) => self.given[position].len() as u64,
            Place::Generated(position) => {
                1 + self.length_steps.partition_point(|&step| step <= position) as u64
            }
        }
    }

    /// The length the names at `levels` share, or `None` if they differ.
    pub(super) fn uniform_name_length(&self, levels: Range<ScopeLevel>) -> Option<u64> {
        let (first, end) = (levels.start.get(), levels.end.get());
        let next_change = self.length_changes.partition_point(|&change| change <= first);
        match self.length_changes.get(next_change) {
            Some(&change) if change < end => None,
            Some(_) | None => Some(self.name_length(levels.start)),
        }
    }

    fn given_count(&self) -> u64 {
        self.given.len() as u64
    }

    /// The bytes the scope holds besides the names it was given: what it
    /// knows about the supply, and the last name it handed out.
    #[cfg(test)]
    pub(super) fn held_bytes(&self) -> usize {
        let numbers = self.length_steps.capacity() + self.length_changes.capacity();
        numbers * size_of::<u64>() + self.supply.held_bytes()
    }

    /// Where the name at `level` comes from.
    fn place(&self, level: ScopeLevel) -> Place {
        let level = level.get();
        if level < self.generated_free {
            Place::Generated(level)
        } else if level - self.generated_free < self.given_count() {
            Place::Given(usize::try_from(level - self.generated_free).expect("an index of a slice"))
        } else {
            Place::Generated(level - self.given_count())
        }
    }

    /// The levels at which the length of the name changes. Generated names
    /// change length at the steps of the supply, which lie at different
    /// levels before and after the given names; given names are as long as
    /// the caller made them.
    fn find_length_changes(&self) -> Vec<u64> {
        let first_given = self.generated_free;
        let after_given = self.generated_free + self.given_count();
        let mut candidates: Vec<u64> = (first_given..=after_given).collect();
        for &step in &self.length_steps {
            let level = if step < self.generated_free { step } else { step + self.given_count() };
            candidates.push(level);
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&level| {
            level > 0
                && self.name_length(ScopeLevel::new(level))
                    != self.name_length(ScopeLevel::new(level - 1))
        });
        candidates
    }
}

/// Where a name of a scope comes from.
enum Place {
    /// The name the caller gave at this position of its list.
    Given(usize),
    /// The name at this position of the supply.
    Generated(u64),
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::super::names::testing::nth_unreserved_name;
    use super::*;

    fn level(level: u64) -> ScopeLevel {
        ScopeLevel::new(level)
    }

    /// The names of the first `count` levels, each as the scope says it.
    fn names(scope: &mut Scope<'_>, count: u64) -> Vec<String> {
        (0..count).map(|at| scope.name(level(at)).to_owned()).collect()
    }

    /// The names of the first `count` levels as the documentation of
    /// [`Scope`] lists them, by trying every generated name in turn.
    fn expected_names(given: &[&str], free_depth: u32, count: usize) -> Vec<String> {
        let generated_free = (free_depth as usize).saturating_sub(given.len());
        let free = (0..generated_free).map(|position| nth_unreserved_name(given, position));
        let binders = (generated_free..).map(|position| nth_unreserved_name(given, position));
        free.chain(given.iter().map(|&name| name.to_owned())).chain(binders).take(count).collect()
    }

    #[test]
    fn a_closed_term_names_its_binders_from_the_start_of_the_alphabet() {
        let mut scope = Scope::new(&[], Depth::ZERO);
        assert_eq!(scope.outermost_level(), level(0));
        assert_eq!(names(&mut scope, 3), ["a", "b", "c"]);
        assert_eq!(scope.name(level(26)), "a1");
        assert_eq!(scope.name_length(level(25)), 1);
        assert_eq!(scope.name_length(level(26)), 2);
        assert_eq!(scope.name_length(level(259)), 2);
        assert_eq!(scope.name_length(level(260)), 3);
        assert_eq!(scope.length_changes[..3], [26, 260, 2_600]);
    }

    #[test]
    fn given_names_stand_between_the_generated_ones() {
        // Five free variables, the innermost two of which are named.
        let given = ["b", "größe"];
        let mut scope = Scope::new(&given, Depth::new(5));
        assert_eq!(scope.outermost_level(), level(5));
        assert_eq!(names(&mut scope, 8), ["a", "c", "d", "b", "größe", "e", "f", "g"]);
        let lengths: Vec<u64> = (0..8).map(|at| scope.name_length(level(at))).collect();
        assert_eq!(lengths, [1, 1, 1, 1, 7, 1, 1, 1]);
        assert_eq!(scope.length_changes[..2], [4, 5]);
    }

    #[test]
    fn more_given_names_than_free_variables_are_all_in_scope() {
        let given = ["x", "y", "z"];
        let mut scope = Scope::new(&given, Depth::new(1));
        assert_eq!(scope.outermost_level(), level(3));
        assert_eq!(names(&mut scope, 5), ["x", "y", "z", "a", "b"]);
    }

    #[test]
    fn a_range_of_levels_is_uniform_unless_a_change_lies_inside_it() {
        let given = ["b", "größe"];
        let scope = Scope::new(&given, Depth::new(5));
        let uniform = |from: u64, to: u64| scope.uniform_name_length(level(from)..level(to));
        assert_eq!(uniform(0, 4), Some(1));
        assert_eq!(uniform(0, 5), None, "the long name is the last of the range");
        assert_eq!(uniform(4, 5), Some(7), "the long name alone");
        assert_eq!(uniform(4, 6), None);
        assert_eq!(uniform(5, 20), Some(1));
        // The first name of two bytes is `a1`. It is the supply's 26th name,
        // since `b` is skipped, and the two given names stand before the
        // binders: level 27.
        assert_eq!(scope.name_length(level(26)), 1);
        assert_eq!(scope.name_length(level(27)), 2);
        assert_eq!(uniform(5, 27), Some(1));
        assert_eq!(uniform(5, 28), None);
        assert_eq!(uniform(27, 28), Some(2));
        assert_eq!(uniform(27, 200), Some(2));
    }

    #[test]
    fn lengths_are_known_far_beyond_any_name_that_was_generated() {
        // Asking for a length takes the scope by shared reference: it
        // cannot generate a name, however far out the level is.
        let scope = Scope::new(&[], Depth::ZERO);
        assert_eq!(scope.name_length(level(25)), 1);
        assert_eq!(scope.name_length(level(26)), 2);
        assert_eq!(scope.name_length(level(u64::from(u32::MAX))), 10);
        assert_eq!(scope.name_length(level(u64::MAX / 2)), 19);
        assert_eq!(scope.uniform_name_length(level(2_600)..level(26_000)), Some(4));
        assert_eq!(scope.uniform_name_length(level(2_600)..level(26_001)), None);
    }

    proptest! {
        #[test]
        fn names_and_their_lengths_are_those_of_the_documented_order(
            given in proptest::collection::vec("[a-z]|[a-c][1-2]|[a-z]{2,4}|ä|", 0..36),
            free_depth in 0_u32..40,
        ) {
            let given: Vec<&str> = given.iter().map(String::as_str).collect();
            let mut scope = Scope::new(&given, Depth::new(free_depth));
            let count = given.len().max(free_depth as usize) + 90;
            let expected = expected_names(&given, free_depth, count);
            prop_assert_eq!(scope.outermost_level().get(), given.len().max(free_depth as usize) as u64);
            for (at, name) in expected.iter().enumerate() {
                let at = level(at as u64);
                prop_assert_eq!(scope.name_length(at), name.len() as u64, "the length at {:?}", at);
                prop_assert_eq!(scope.name(at), name, "the name at {:?}", at);
            }
            // A range is uniform exactly when its names are of one length.
            let lengths: Vec<u64> = expected.iter().map(|name| name.len() as u64).collect();
            for from in 0..count {
                for to in from + 1..=count.min(from + 40) {
                    let all_alike = lengths[from..to].iter().all(|&length| length == lengths[from]);
                    let uniform = scope.uniform_name_length(level(from as u64)..level(to as u64));
                    prop_assert_eq!(uniform, all_alike.then_some(lengths[from]), "levels {}..{}", from, to);
                }
            }
        }
    }
}
