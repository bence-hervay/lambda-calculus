//! How much a machine has room for.

use super::code::CodeId;

/// The sizes at which a machine refuses a term.
///
/// A machine made through the public interface has the
/// [`REPRESENTABLE`](Self::REPRESENTABLE) capacity, the most its packed
/// words can hold. Nothing smaller is offered to callers: the type exists
/// so that the checks are made against a value, in one place each, and so
/// that tests can reach them with terms of a few nodes instead of half a
/// billion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Capacity {
    /// The number of binders the machine can number: those outside the
    /// term, which its free variables refer to, and those it is under while
    /// it reads a normal form back.
    pub(crate) levels: u32,
    /// The number of instructions a program may have.
    pub(crate) instructions: u32,
}

impl Capacity {
    /// What fits beside a three-bit tag in one word of a thunk.
    pub(crate) const REPRESENTABLE: Self =
        Self { levels: CodeId::LIMIT, instructions: CodeId::LIMIT };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_representable_capacity_is_twenty_nine_bits_of_each() {
        assert_eq!(Capacity::REPRESENTABLE, Capacity { levels: 1 << 29, instructions: 1 << 29 });
    }
}
