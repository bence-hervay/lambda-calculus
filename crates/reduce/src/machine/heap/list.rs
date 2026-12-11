//! Linked lists of thunks: environments and spines.

/// Handle to a list cell on the heap. Zero is the empty list.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ListId(u32);

impl ListId {
    pub(super) const EMPTY: Self = Self(0);

    pub(super) fn new(position: usize) -> Self {
        Self(u32::try_from(position).expect("heap exceeds 2^32 list cells"))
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

/// One cell of a list, in eight bytes. A `thunk` of zero marks a cell the
/// collector has moved, with its destination in `next`; that also makes cell
/// zero, the empty list, forward to itself.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Cell {
    pub(super) thunk: u32,
    pub(super) next: u32,
}

impl Cell {
    /// Fills slot zero of the heap, which stands for the empty list.
    pub(super) const EMPTY_LIST: Self = Self { thunk: 0, next: 0 };
}
