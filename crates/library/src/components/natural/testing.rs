//! What the tests of the natural numbers have in common: numbers of every
//! length, and the numbers where operations on bits change their behaviour.

use proptest::prelude::*;

use crate::number::Natural;

/// Numbers of every length up to 64 bits: a random number shifted right by
/// a random amount, so that short numerals are as likely as long ones.
pub(super) fn numbers() -> impl Strategy<Value = u64> {
    (any::<u64>(), 0_u32..64).prop_map(|(number, shift)| number >> shift)
}

/// Numbers of every length up to 160 bits, where no machine word and no
/// pair of them holds the number any more.
pub(super) fn wide_numbers() -> impl Strategy<Value = Natural> {
    proptest::collection::vec(any::<bool>(), 0..160).prop_map(Natural::from_bits)
}

/// A machine number as a number of any size.
pub(super) fn natural(number: u128) -> Natural {
    Natural::from_u128(number)
}

/// The numbers where the operations change the length of a numeral or run a
/// carry through all of it.
pub(super) const EDGES: [u64; 16] = [
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    15,
    16,
    0xFF,
    0x100,
    0xFFFF_FFFF,
    0x1_0000_0000,
    0x5555_5555_5555_5555,
    (1 << 63) - 1,
    u64::MAX,
];
