//! Linked lists of thunks: environments and spines.

/// Handle to a list cell on the heap. Zero is the empty list.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ListId(u32);

impl ListId {
    pub(super) const EMPTY: Self = Self(0);

    pub(super) fn new(position: usize) -> Self {
        // The last position of all is the link of the empty list.
        let raw = u32::try_from(position).ok().filter(|&raw| raw != Cell::NOWHERE);
        Self(raw.expect("heap exceeds 2^32 - 1 list cells"))
    }

    pub(super) const fn position(self) -> usize {
        self.0 as usize
    }

    pub(super) const fn to_raw(self) -> u32 {
        self.0
    }

    pub(super) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }
}

/// The bindings of the variables in scope: a list of thunks, the innermost
/// binder first, so that de Bruijn index `i` is the `i`-th element.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Environment(ListId);

impl Environment {
    /// No variables in scope.
    pub(crate) const EMPTY: Self = Self(ListId::EMPTY);

    pub(super) const fn from_list(list: ListId) -> Self {
        Self(list)
    }

    pub(super) const fn list(self) -> ListId {
        self.0
    }
}

/// The arguments a neutral head is applied to: a list of thunks, the last
/// argument first, so that applying to one more argument is a single cell.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Spine(ListId);

impl Spine {
    /// No arguments.
    pub(crate) const EMPTY: Self = Self(ListId::EMPTY);

    pub(super) const fn from_list(list: ListId) -> Self {
        Self(list)
    }

    pub(super) const fn list(self) -> ListId {
        self.0
    }
}

/// One cell of a list, in eight bytes. A `thunk` of zero marks the empty
/// list or a cell the collector has moved, with its destination in `next`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub(super) struct Cell {
    pub(super) thunk: u32,
    pub(super) next: u32,
}

impl Cell {
    /// A position at which there is never a cell.
    pub(super) const NOWHERE: u32 = u32::MAX;

    /// Fills slot zero of the heap, which stands for the empty list.
    ///
    /// The empty list links to no cell. Looking a variable up walks as many
    /// links as its index says, and every step of that walk checks that the
    /// position it goes to is inside the heap; a walk that runs off the end
    /// of an environment therefore stops at this cell, on the check it
    /// makes anyway, instead of having to ask at every cell whether the
    /// list has ended.
    pub(super) const EMPTY_LIST: Self = Self { thunk: 0, next: Self::NOWHERE };

    /// What slot zero holds while a collection runs: to the collector the
    /// empty list is a cell that has moved, to position zero.
    pub(super) const MOVED_EMPTY_LIST: Self = Self { thunk: 0, next: 0 };
}
