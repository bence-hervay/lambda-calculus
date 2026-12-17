//! Which bindings of its environment a piece of code uses.

use lambda_term::Index;

mod table;

pub(crate) use self::table::FreeVariableTable;

/// The de Bruijn indices below 62 free in a piece of code, one bit each,
/// and whether any index from 62 on is free too: code that is *far*.
///
/// The collector keeps of an environment only the bindings that the code
/// running in it can look up. Most code looks up only bindings near it,
/// and for it the word is exact. Of far code the word says only that it is
/// far, and the [`FreeVariableTable`] finds every index it has free, near
/// and far, when a collection asks. A copied cell remembers in this form
/// what has been asked of the list from it on, the far bit saying only
/// that the list was gone into past the cell for far indices, so that its
/// link stays.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FreeVariables(u64);

impl FreeVariables {
    /// The number of indices that each have a bit of their own.
    pub(crate) const EXACT: u32 = 62;

    /// The bits of the indices below [`EXACT`](Self::EXACT).
    const NEAR: u64 = (1 << Self::EXACT) - 1;

    /// The bit that says some index from [`EXACT`](Self::EXACT) on is free.
    const FAR: u64 = 1 << Self::EXACT;

    /// No free variables: closed code.
    pub(crate) const NONE: Self = Self(0);

    /// Index zero alone: the first binding of a list.
    pub(crate) const FIRST: Self = Self(1);

    /// What a cell that the collector went past for far indices
    /// remembers: that some index from [`EXACT`](Self::EXACT) on was asked
    /// for.
    pub(crate) const PASSED: Self = Self(Self::FAR);

    /// Every index, as a spine needs: all its arguments are used.
    pub(crate) const ALL: Self = Self(Self::NEAR | Self::FAR);

    /// The variable with this index, if it is below
    /// [`EXACT`](Self::EXACT); for another, only that there is one.
    pub(crate) const fn variable(index: Index) -> Self {
        let index = index.get();
        Self(if index < Self::EXACT { 1 << index } else { Self::FAR })
    }

    /// The variables free in either.
    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every index below [`EXACT`](Self::EXACT) free here is free
    /// in `other` too, and if one from there on is, `other` has one too.
    pub(crate) const fn is_within(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Whether index zero is free: in an environment, the first binding.
    pub(crate) const fn includes_first(self) -> bool {
        self.0 & 1 == 1
    }

    /// Whether some index from [`EXACT`](Self::EXACT) on is free.
    pub(crate) const fn has_far(self) -> bool {
        self.0 & Self::FAR != 0
    }

    /// The free variables of an abstraction whose body has these: the
    /// body's index zero is its own binder, and the others are one less
    /// outside it. Read from a list instead, it is what is used of the
    /// list's rest. The far bit stays: an index 62 of the body is 61
    /// outside it, which only the [`FreeVariableTable`] finds.
    #[must_use]
    pub(crate) const fn under_binder(self) -> Self {
        Self((self.0 & Self::NEAR) >> 1 | self.0 & Self::FAR)
    }

    /// These, with the far bit set if `far`, and cleared otherwise.
    const fn far(self, far: bool) -> Self {
        Self(self.0 & Self::NEAR | if far { Self::FAR } else { 0 })
    }

    /// The entry a [`FreeVariableTable`] holds for these: never zero, since
    /// the top bit, which no set has, is set.
    const fn as_entry(self) -> u64 {
        self.0 | 1 << 63
    }

    /// The free variables a [`FreeVariableTable`] entry holds, unless it
    /// holds nothing yet.
    const fn from_entry(entry: u64) -> Option<Self> {
        if entry == 0 { None } else { Some(Self(entry & !(1 << 63))) }
    }
}

/// The indices from `first` to `last`, both included.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Run {
    pub(crate) first: u32,
    pub(crate) last: u32,
}

impl Run {
    /// The index `index` alone.
    const fn single(index: u32) -> Self {
        Self { first: index, last: index }
    }

    /// These indices seen from `binders` binders further out: less
    /// `binders`, without those that this takes below zero.
    fn lowered(self, binders: u32) -> Option<Self> {
        (self.last >= binders)
            .then(|| Self { first: self.first.saturating_sub(binders), last: self.last - binders })
    }
}
