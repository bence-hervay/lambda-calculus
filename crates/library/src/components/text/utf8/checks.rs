//! The byte strings `utf8_repair` is checked on: every byte alone, every
//! first byte before the bytes at the edges of the ranges that may follow
//! it, characters cut short by a byte and by the end, and text.

use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::{Byte, List};

/// The bytes at the edges of the ranges that may follow a first byte, and
/// around them.
pub(super) const EDGES: [u8; 9] = [0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0];

/// The strings, each the bytes of one check.
pub(super) fn strings() -> Vec<Vec<u8>> {
    let mut strings: Vec<Vec<u8>> = vec![Vec::new()];
    strings.extend((0..=u8::MAX).map(|byte| vec![byte]));
    for first in 0xC0..=0xFF_u8 {
        for second in EDGES {
            strings.push(vec![first, second]);
            strings.push(vec![first, second, 0x80, 0x80]);
            strings.push(vec![first, second, 0x80]);
        }
    }
    strings.extend(
        [
            &b"caf\xC3\xA9 \xE2\x98\x83 \xF0\x9F\x98\x80."[..],
            b"\xE2\x98",
            b"\xF0\x9F\x98",
            b"\xED\xA0\x80",
            b"\xF4\x90\x80\x80",
            b"\xE2\x98\xC3\xA9",
            b"\xC3",
        ]
        .map(<[u8]>::to_vec),
    );
    strings
}

/// The strings of [`strings`] as specified lists of bytes.
pub(super) fn byte_strings(library: &mut Library) -> Supply<(Specified<List<Byte>>,)> {
    Ok(strings().into_iter().map(|bytes| (Specified::value(bytes, library.store_mut()),)).collect())
}
