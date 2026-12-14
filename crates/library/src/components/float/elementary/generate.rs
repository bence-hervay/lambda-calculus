//! The text of the exponential's constants and table, written from the
//! patterns of [`exponential`](crate::number::float::exponential), so that
//! the terms and the native reference read the same numbers.

use std::collections::BTreeSet;
use std::fmt::Write;

use crate::number::float::exponential::{HIGH, INVERSE, LOW, SHIFT, TABLE, binary64, float8};
use crate::number::{FloatParts, Floating};

/// The text of the group: helpers to write numerals, the constants, the
/// table, and then the definitions of `definitions.lam`.
pub(super) fn definitions() -> String {
    let mut text = String::from(
        "-- Written by the generator of float/elementary from the patterns of\n\
         -- number::float::exponential.\n\n\
         -- Four bits below a numeral, the lowest first: the hexadecimal digit.\n",
    );
    for digit in 0..16_u32 {
        let bit = |place: u32| if digit >> place & 1 == 1 { "true" } else { "false" };
        writeln!(
            text,
            "_float_x{digit:x} = λn. _float_push {} (_float_push {} (_float_push {} (_float_push {} n)))",
            bit(0),
            bit(1),
            bit(2),
            bit(3)
        )
        .expect("writing to a string");
    }
    text.push_str(
        "\n-- A table by the lowest bits of m: a node chooses its half by the\n\
         -- lowest bit and hands on the rest, and a leaf hands its entry and the\n\
         -- rest to k.\n\
         _float_node = λa b m k. m (a binary_zero k) (λr. a r k) (λr. b r k)\n\
         _float_leaf = λv r k. k v r\n\n",
    );
    let constants = [
        ("_float32_one", 0x3F80_0000),
        ("_float32_inverse", INVERSE),
        ("_float32_shift", SHIFT),
        ("_float32_high", HIGH),
        ("_float32_low", LOW),
    ];
    text.push_str("-- The constants of the exponential.\n");
    for (name, bits) in constants {
        writeln!(text, "{name} = {}  -- {bits:#010x}", single(bits)).expect("writing to a string");
    }
    writeln!(text, "_float32_large = {}  -- 132: |x| ≥ 128 above it", numeral(132))
        .expect("writing to a string");
    writeln!(text, "_float32_bias = {}  -- 3 · 2^12", numeral(3 << 12))
        .expect("writing to a string");
    writeln!(text, "_float32_unit = λm. _float_finite false {} m", numeral(126))
        .expect("writing to a string");
    text.push_str(
        "\n-- 2^(j/1024) for j from 0 to 1023, by the lowest ten bits of j, each\n\
         -- entry handed to f once: _float32_exp_table f m k is k (f entry) rest.\n\
         _float32_exp_table = λf.\n  ",
    );
    let indices: Vec<usize> = (0..TABLE.len()).collect();
    let leaf = |index: usize| {
        let significand = u64::from(TABLE[index] & 0x7F_FFFF | 0x80_0000);
        format!("(_float_leaf (f (_float32_unit {})))", numeral(significand))
    };
    tree(&indices, &leaf, &mut text);
    text.push_str("\n\n");
    binary64_constants(&mut text);
    float8_constants(&mut text);
    text.push_str(include_str!("definitions.lam"));
    text
}

/// The constants and the table of the binary64 exponential.
fn binary64_constants(text: &mut String) {
    let constants = [
        ("_float64_one", 0x3FF0_0000_0000_0000),
        ("_float64_inverse", binary64::INVERSE),
        ("_float64_shift", binary64::SHIFT),
        ("_float64_high", binary64::HIGH),
        ("_float64_low", binary64::LOW),
        ("_float64_half", binary64::HALF),
        ("_float64_sixth", binary64::SIXTH),
    ];
    text.push_str("-- The constants of the binary64 exponential.\n");
    for (name, bits) in constants {
        writeln!(text, "{name} = {}  -- {bits:#018x}", double(bits)).expect("writing to a string");
    }
    writeln!(text, "_float64_large = {}  -- 1031: |x| ≥ 1024 above it", numeral(1031))
        .expect("writing to a string");
    writeln!(text, "_float64_bias = {}  -- 3 · 2^40", numeral(3 << 40))
        .expect("writing to a string");
    writeln!(text, "_float64_unit = λm. _float_finite false {} m", numeral(1022))
        .expect("writing to a string");
    text.push_str(
        "\n-- 2^(j/2048) for j from 0 to 2047, by the lowest eleven bits of j,\n\
         -- each entry handed to f once: _float64_exp_table f m k is\n\
         -- k (f entry) rest.\n\
         _float64_exp_table = λf.\n  ",
    );
    let indices: Vec<usize> = (0..binary64::TABLE.len()).collect();
    let leaf = |index: usize| {
        let significand = binary64::TABLE[index] & ((1 << 52) - 1) | 1 << 52;
        format!("(_float_leaf (f (_float64_unit {})))", numeral(significand))
    };
    tree(&indices, &leaf, text);
    text.push_str("\n\n");
}

/// The table of the exponential of float8, by the sign of the argument,
/// then the bits of its exponent and the lowest three of its significand,
/// a branch whose entries are all one result cut short; and the numerals
/// the table's results are written with, in normal form.
fn float8_constants(text: &mut String) {
    let mut numerals = BTreeSet::from([6, 8]);
    let mut tables = String::new();
    for (negative, name) in [(false, "positive"), (true, "negative")] {
        let rows: Vec<String> =
            (0..16).map(|exponent| float8_row(negative, exponent, &mut numerals)).collect();
        writeln!(tables, "_float8_exp_{name} = λe m. {} e (λv r. v m)", pruned(&rows))
            .expect("writing to a string");
    }
    text.push_str(
        "-- The numerals of float8's exponential, in normal form, so that its\n\
         -- results cost nothing to read.\n",
    );
    for value in numerals {
        writeln!(text, "_float8_n{value} = {}", normal_numeral(value))
            .expect("writing to a string");
    }
    text.push_str(
        "_float8_one = _float_finite false _float8_n6 _float8_n8\n\n\
         -- eˣ in float8 for x of this sign, exponent e and significand m, by\n\
         -- the bits of e and then the lowest three of m: a row of e is the\n\
         -- function of m that the table of number::float::exponential::float8\n\
         -- holds for it.\n",
    );
    text.push_str(&tables);
    text.push('\n');
}

/// The row of the exponential of float8 for the arguments of this sign
/// and exponent, a function of the significand; an exponent past the
/// largest has the row of the largest.
fn float8_row(negative: bool, exponent: u64, numerals: &mut BTreeSet<u64>) -> String {
    let exponent = exponent.min(Floating::<4, 4>::LARGEST_EXPONENT);
    let entries: Vec<String> = (0..8)
        .map(|fraction| {
            let parts = FloatParts::Finite { negative, exponent, significand: 8 | fraction };
            let argument = Floating::<4, 4>::from_parts(parts).expect("a normal number");
            match float8::exp(argument).parts() {
                FloatParts::Zero { negative: false } => String::from("float_zero"),
                FloatParts::Infinite { negative: false } => String::from("float_infinity"),
                FloatParts::Finite { negative: false, exponent, significand } => {
                    numerals.extend([exponent, significand]);
                    format!("(_float_finite false _float8_n{exponent} _float8_n{significand})")
                }
                parts => unreachable!("an exponential is never {parts:?}"),
            }
        })
        .collect();
    if entries.iter().all(|entry| *entry == entries[0]) {
        format!("(λm. {})", entries[0])
    } else {
        format!("(λm. {} m (λc r. c))", pruned(&entries))
    }
}

/// The table of `entries` by the lowest bits of a numeral, as [`tree`]
/// writes it, except that a branch whose entries are all one is that
/// entry's leaf, which reads no more bits.
fn pruned(entries: &[String]) -> String {
    if entries.iter().all(|entry| *entry == entries[0]) {
        return format!("(_float_leaf {})", entries[0]);
    }
    let even: Vec<String> = entries.iter().step_by(2).cloned().collect();
    let odd: Vec<String> = entries.iter().skip(1).step_by(2).cloned().collect();
    format!("(_float_node {} {})", pruned(&even), pruned(&odd))
}

/// The numeral of `value` in normal form: `λe z o. e` for zero, and
/// `λe z o. z n` or `λe z o. o n` for twice `n`, or once more.
fn normal_numeral(value: u64) -> String {
    let mut text = String::new();
    let mut rest = value;
    let mut open = 0;
    while rest > 0 {
        text.push_str(if rest & 1 == 1 { "λe z o. o (" } else { "λe z o. z (" });
        rest >>= 1;
        open += 1;
    }
    text.push_str("λe z o. e");
    text.push_str(&")".repeat(open));
    text
}

/// The numeral of `value`, as hexadecimal digits pushed below zero.
fn numeral(value: u64) -> String {
    let mut digits = Vec::new();
    let mut rest = value;
    while rest > 0 {
        digits.push(rest % 16);
        rest /= 16;
    }
    let mut text = String::new();
    for digit in &digits {
        write!(text, "(_float_x{digit:x} ").expect("writing to a string");
    }
    text.push_str("binary_zero");
    text.push_str(&")".repeat(digits.len()));
    text
}

/// The term of a positive normal binary32 number.
fn single(bits: u32) -> String {
    let exponent = u64::from(bits >> 23) - 1;
    let significand = u64::from(bits & 0x7F_FFFF | 0x80_0000);
    format!("(_float_finite false {} {})", numeral(exponent), numeral(significand))
}

/// The term of a normal binary64 number.
fn double(bits: u64) -> String {
    let negative = if bits >> 63 == 1 { "true" } else { "false" };
    let exponent = (bits >> 52 & 0x7FF) - 1;
    let significand = bits & ((1 << 52) - 1) | 1 << 52;
    format!("(_float_finite {negative} {} {})", numeral(exponent), numeral(significand))
}

/// The table of the entries at `indices`, which all agree in the bits
/// below the one this level reads, split by that bit, each entry's text
/// written by `leaf`. The depth is the base-two logarithm of the length.
fn tree(indices: &[usize], leaf: &impl Fn(usize) -> String, text: &mut String) {
    if let [index] = indices {
        text.push_str(&leaf(*index));
        return;
    }
    let even: Vec<usize> = indices.iter().copied().step_by(2).collect();
    let odd: Vec<usize> = indices.iter().copied().skip(1).step_by(2).collect();
    text.push_str("(_float_node ");
    tree(&even, leaf, text);
    text.push(' ');
    tree(&odd, leaf, text);
    text.push(')');
}
