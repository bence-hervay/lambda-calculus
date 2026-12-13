use lambda_reduce::Fuel;
use lambda_term::TermId;

use super::checks::EDGES;
use super::laws::LINE;
use super::repaired;
use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Byte, List, Text};

/// Enough for the beta-steps of the longest string here, about 90 a byte.
const FUEL: Fuel = Fuel::steps(50_000_000);

/// The term `utf8_repair` in a library of its own.
struct Repairing {
    library: Library,
    repair: TermId,
}

impl Repairing {
    fn new() -> Self {
        let StandardLibrary { library, components } = StandardLibrary::new();
        Self { library, repair: components.text.utf8.repair().term().term() }
    }

    /// The text the term makes of `bytes`.
    fn reduced(&mut self, bytes: &[u8]) -> String {
        let bytes = List::<Byte>::encode(&bytes.to_vec(), self.library.store_mut()).term();
        let applied = self.library.store_mut().app(self.repair, bytes);
        let normal = self.library.normalize(applied, FUEL).expect("a normal form").term;
        Text::decode(self.library.store(), normal).expect("a text")
    }
}

#[test]
fn every_part_that_is_no_utf8_becomes_one_replacement_character() {
    let cases: [(&[u8], &str); 9] = [
        (b"", ""),
        ("café ☃ 😀".as_bytes(), "café ☃ 😀"),
        (b"\xC3", "\u{FFFD}"),
        (b"\xC3 a", "\u{FFFD} a"),
        (b"\xE2\x98", "\u{FFFD}"),
        (b"\xE2\x98\xC3\xA9", "\u{FFFD}é"),
        (b"\xED\xA0\x80", "\u{FFFD}\u{FFFD}\u{FFFD}"),
        (b"\xF4\x90\x80\x80", "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"),
        (b"\xC0\xAF\xFF\x80", "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"),
    ];
    let mut repairing = Repairing::new();
    for (bytes, text) in cases {
        assert_eq!(repaired(bytes), text, "{bytes:?}");
        assert_eq!(repairing.reduced(bytes), text, "{bytes:?}");
    }
}

/// A byte after which no character goes on: what came before it is
/// finished, or replaced, whatever it was, and it starts afresh.
const AFRESH: u8 = b'A';

#[test]
fn every_pair_of_bytes_is_made_a_text_as_rust_makes_it() {
    // One reduction for all 65,536 pairs, each after a byte that leaves
    // nothing begun, which joins them without changing any.
    let mut bytes = Vec::new();
    for first in 0..=u8::MAX {
        for second in 0..=u8::MAX {
            bytes.extend([first, second, AFRESH]);
        }
    }
    assert_eq!(Repairing::new().reduced(&bytes), repaired(&bytes));
}

#[test]
fn every_character_of_three_and_four_bytes_at_the_edges_is_made_a_text_as_rust_makes_it() {
    let mut bytes = Vec::new();
    for first in 0xE0..=0xFF_u8 {
        for second in EDGES {
            for third in EDGES {
                bytes.extend([first, second, third, AFRESH]);
                for fourth in EDGES {
                    bytes.extend([first, second, third, fourth, AFRESH]);
                }
            }
        }
    }
    assert_eq!(Repairing::new().reduced(&bytes), repaired(&bytes));
}

#[test]
fn a_character_cut_short_by_the_end_is_replaced() {
    let mut repairing = Repairing::new();
    for first in 0xC2..=0xF4_u8 {
        for second in EDGES {
            for length in 0..3 {
                let mut bytes = vec![AFRESH, first, second];
                bytes.extend(std::iter::repeat_n(0x80, length));
                assert_eq!(repairing.reduced(&bytes), repaired(&bytes), "{bytes:?}");
            }
        }
    }
}

#[test]
fn the_line_of_the_law_has_every_kind_of_part() {
    assert_eq!(repaired(LINE), "It's café, ☃ or 😀: \u{FFFD} \u{FFFD}.\n");
}
