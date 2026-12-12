//! Binary numerals as strings of bits: shifts by a Church numeral of
//! places, the bitwise connectives, the length, the lowest bits, and
//! equality that stops at the first bit that differs.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::native::binary;
use crate::reference::native::unary;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Function, Function2};

component_group! {
    /// Shifts, connectives and lengths of binary numerals.
    pub struct BinaryBits {
        family: "natural",
        group: "binary_bits",
        names: Naming::Prefixed(&["binary"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `n · 2^c`: the number with `c` zero bits put in front.
    shift_left = "binary_shift_left": Function2<Binary, Church, Binary> => binary(
        |number: Natural, places: u64| number << places,
    );

    /// `n / 2^c`, rounded down: the number without its lowest `c` bits.
    shift_right = "binary_shift_right": Function2<Binary, Church, Binary> => binary(
        |number: Natural, places: u64| number >> places,
    );

    /// The bits that are one in both numbers.
    and = "binary_and": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left & right,
    );

    /// The bits that are one in either number.
    or = "binary_or": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left | right,
    );

    /// The bits that are one in exactly one of the numbers.
    xor = "binary_xor": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left ^ right,
    );

    /// The number of bits: zero for zero, `k` for a number from `2^(k-1)`
    /// to `2^k - 1`.
    bit_length = "binary_bit_length": Function<Binary, Binary> => unary(
        |number: Natural| Natural::from(number.bit_length()),
    );

    /// `n mod 2^c`: the lowest `c` bits.
    low_bits = "binary_low_bits": Function2<Binary, Church, Binary> => binary(
        |number: Natural, count: u64| number.low_bits(count),
    );

    /// Whether two numbers are equal, decided at the first bit that
    /// differs.
    equal_direct = "binary_equal_direct": Function2<Binary, Binary, Boolean> => binary(
        |left: Natural, right: Natural| left == right,
    );
}
