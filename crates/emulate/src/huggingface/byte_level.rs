//! The byte-level alphabet: each of the 256 bytes written as a printable
//! character, so that a byte-level tokenizer's vocabulary can be written
//! as text.
//!
//! A byte that is a printable character of Latin-1 other than the soft
//! hyphen (`!` to `~`, `¡` to `¬`, `®` to `ÿ`) is written as that
//! character. Each of the other 68 bytes (the controls, the space, delete,
//! the no-break space and the soft hyphen) is written as the character
//! 256 + n, where n counts those bytes in increasing order: the space,
//! the 33rd of them, is `Ġ` (U+0120), a line feed `Ċ` (U+010A).

/// Whether `byte` is written as the Latin-1 character of its own value.
const fn is_printable(byte: u8) -> bool {
    matches!(byte, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff)
}

/// The character that writes `byte`.
#[must_use]
pub const fn byte_level_character(byte: u8) -> char {
    if is_printable(byte) {
        return byte as char;
    }
    // The bytes below `byte` that are not printable: those before the
    // first printable run, delete and the controls after it, and the
    // no-break space, and the soft hyphen.
    let before = match byte {
        0..=0x20 => byte as u32,
        0x7f..=0xa0 => 0x21 + (byte as u32 - 0x7f),
        _ => 0x21 + 0x22, // 0xad, the soft hyphen, the last of them
    };
    match char::from_u32(256 + before) {
        Some(character) => character,
        None => unreachable!(),
    }
}

/// The byte that `character` writes, if it is one of the alphabet's 256.
#[must_use]
pub const fn byte_level_byte(character: char) -> Option<u8> {
    let code = character as u32;
    if code < 256 {
        let byte = code as u8;
        return if is_printable(byte) { Some(byte) } else { None };
    }
    match code - 256 {
        index @ 0..=0x20 => Some(index as u8),
        index @ 0x21..=0x42 => Some((0x7f + index - 0x21) as u8),
        0x43 => Some(0xad),
        _ => None,
    }
}

/// The bytes that `text` writes, if every character of it is one of the
/// alphabet's.
#[must_use]
pub fn byte_level_bytes(text: &str) -> Option<Vec<u8>> {
    text.chars().map(byte_level_byte).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_alphabet_writes_each_byte_as_its_own_character_and_reads_it_back() {
        let mut characters: Vec<char> = (0..=255).map(byte_level_character).collect();
        for (byte, &character) in characters.iter().enumerate() {
            assert_eq!(byte_level_byte(character), Some(byte as u8), "{character:?}");
            assert!(!character.is_control() && !character.is_whitespace(), "{character:?}");
        }
        characters.sort_unstable();
        characters.dedup();
        assert_eq!(characters.len(), 256);
    }

    #[test]
    fn the_bytes_that_are_not_printable_take_the_characters_from_256_in_order() {
        let moved: Vec<u8> =
            (0..=255).filter(|&byte| byte_level_character(byte) as u32 >= 256).collect();
        assert_eq!(moved.len(), 68);
        for (index, &byte) in moved.iter().enumerate() {
            assert_eq!(byte_level_character(byte) as u32, 256 + index as u32);
        }
        assert_eq!(byte_level_character(b' '), 'Ġ');
        assert_eq!(byte_level_character(b'\n'), 'Ċ');
        assert_eq!(byte_level_character(b'a'), 'a');
        assert_eq!(byte_level_character(0xad), '\u{143}');
    }

    #[test]
    fn a_character_outside_the_alphabet_writes_no_byte() {
        assert_eq!(byte_level_byte(' '), None);
        assert_eq!(byte_level_byte('\u{ad}'), None);
        assert_eq!(byte_level_byte('\u{144}'), None);
        assert_eq!(byte_level_byte('€'), None);
        assert_eq!(byte_level_bytes("Ġthe"), Some(b" the".to_vec()));
        assert_eq!(byte_level_bytes("ÃŃ"), Some(vec![0xc3, 0xad]));
        assert_eq!(byte_level_bytes("<|endoftext|>"), Some(b"<|endoftext|>".to_vec()));
        assert_eq!(byte_level_bytes("a b"), None);
    }
}
