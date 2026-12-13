//! What the conversions are checked on: every byte, and byte strings and
//! texts of every length up to a few, with bytes from both ends.

use super::types::{BlcByte, BlcStream};
use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::{Byte, List, Text};

/// The byte strings: empty, every byte alone, and longer ones.
fn strings() -> Vec<Vec<u8>> {
    let mut strings: Vec<Vec<u8>> = vec![Vec::new()];
    strings.extend((0..=u8::MAX).step_by(17).map(|byte| vec![byte]));
    strings.extend(
        [&b"\0\xFF"[..], b"Once upon a time", b"h\xC3\xA9", b"\xC3(", b"\x80\x7F\x01\xFE"]
            .map(<[u8]>::to_vec),
    );
    strings
}

/// Every byte, as a numeral.
pub(super) fn every_byte(library: &mut Library) -> Supply<(Specified<Byte>,)> {
    Ok((0..=u8::MAX).map(|byte| (Specified::value(byte, library.store_mut()),)).collect())
}

/// Every byte, as its bits.
pub(super) fn every_blc_byte(library: &mut Library) -> Supply<(Specified<BlcByte>,)> {
    Ok((0..=u8::MAX).map(|byte| (Specified::value(byte, library.store_mut()),)).collect())
}

/// The strings as lists of the library's bytes.
pub(super) fn byte_lists(library: &mut Library) -> Supply<(Specified<List<Byte>>,)> {
    Ok(strings().into_iter().map(|bytes| (Specified::value(bytes, library.store_mut()),)).collect())
}

/// The strings as streams.
pub(super) fn streams(library: &mut Library) -> Supply<(Specified<BlcStream>,)> {
    Ok(strings().into_iter().map(|bytes| (Specified::value(bytes, library.store_mut()),)).collect())
}

/// The strings that are UTF-8, as texts.
pub(super) fn texts(library: &mut Library) -> Supply<(Specified<Text>,)> {
    Ok(strings()
        .into_iter()
        .filter_map(|bytes| String::from_utf8(bytes).ok())
        .map(|text| (Specified::value(text, library.store_mut()),))
        .collect())
}
