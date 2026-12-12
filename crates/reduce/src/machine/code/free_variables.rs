//! Which bindings of its environment a piece of code uses.

use lambda_term::Index;

/// The de Bruijn indices free in a piece of code, as far as the collector
/// needs to know them: exactly for the indices below 63, and as one for
/// all the others, which are taken to be used if any of them is.
///
/// The collector keeps of an environment only the bindings that the code
/// running in it can look up, and cuts the list after the last of them.
/// Indices from 63 on are so rare that keeping everything from there on is
/// no loss, and a set of free variables stays one word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FreeVariables(u64);

impl FreeVariables {
    /// The number of indices that each have a bit of their own.
    const EXACT: u32 = 63;

    /// No free variables: closed code.
    pub(crate) const NONE: Self = Self(0);

    /// Every index, as a spine needs: all its arguments are used.
    pub(crate) const ALL: Self = Self(u64::MAX);

    /// The variable with this index.
    pub(crate) fn variable(index: Index) -> Self {
        Self(1 << index.get().min(Self::EXACT))
    }

    /// The variables free in either.
    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every variable free here is free in `other` too.
    pub(crate) const fn is_within(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Whether index zero is free: in an environment, the first binding.
    pub(crate) const fn includes_first(self) -> bool {
        self.0 & 1 == 1
    }

    /// The free variables of an abstraction whose body has these: the
    /// body's index zero is its own binder, and the others are one less
    /// outside it. Read from a list instead, it is what is used of the
    /// list's rest. The bit that stands for all the indices from 63 on
    /// stands for 62 as well afterwards, since one of them may be 63.
    #[must_use]
    pub(crate) const fn under_binder(self) -> Self {
        // An arithmetic shift copies the top bit down.
        Self(((self.0 as i64) >> 1) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(indices: &[u32]) -> FreeVariables {
        indices.iter().fold(FreeVariables::NONE, |set, &index| {
            set.union(FreeVariables::variable(Index::new(index)))
        })
    }

    /// Whether the variable `index` is free, read through the binders one
    /// at a time as the collector reads a list.
    fn contains(set: FreeVariables, index: u32) -> bool {
        (0..index).fold(set, |set, _| set.under_binder()).includes_first()
    }

    #[test]
    fn a_set_holds_exactly_the_indices_below_sixty_three() {
        let free = set(&[0, 2, 62]);
        let used: Vec<u32> = (0..70).filter(|&index| contains(free, index)).collect();
        assert_eq!(used, [0, 2, 62]);
        assert!(!FreeVariables::NONE.includes_first());
        assert!(set(&[0, 2]).is_within(free) && !free.is_within(set(&[0, 2])));
        assert!(FreeVariables::NONE.is_within(FreeVariables::NONE));
        assert!(free.is_within(FreeVariables::ALL));
    }

    #[test]
    fn the_indices_from_sixty_three_on_are_used_together() {
        let far = set(&[1, 500]);
        assert!(contains(far, 1));
        assert!(!contains(far, 62));
        assert!(contains(far, 63) && contains(far, 64) && contains(far, 1_000));
        assert_eq!(set(&[63]), set(&[700]));
    }

    #[test]
    fn going_out_of_a_binder_drops_index_zero_and_lowers_the_others() {
        assert_eq!(set(&[0, 1, 5]).under_binder(), set(&[0, 4]));
        assert_eq!(set(&[0]).under_binder(), FreeVariables::NONE);
        // Index 63 in the body may be index 62 or 63 or more outside it.
        assert_eq!(set(&[63]).under_binder(), set(&[62, 63]));
        assert_eq!(FreeVariables::ALL.under_binder(), FreeVariables::ALL);
    }
}
