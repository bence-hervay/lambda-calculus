//! The classes of characters that the steps of a split test.

use super::tables::{DIGITS, LETTERS, NUMBERS, WHITE_SPACE};

/// What a character is to the pattern of a split: a letter (`\p{L}`), a
/// number (`\p{N}`), white space (`\s`), or none of these.
///
/// The classes are those of Unicode 16.0.0, which is what the regular
/// expressions of Hugging Face's tokenizers follow: they match with
/// Oniguruma 6.9.10, whose tables are of that version. No character is in
/// two classes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CharacterClass {
    /// A letter: the general categories `L*`.
    Letter,
    /// A number: the general categories `N*`, digits and others alike.
    Number,
    /// White space: the property `White_Space`, which takes in the space,
    /// the tab, the line breaks and the wide spaces.
    WhiteSpace,
    /// Everything else: punctuation, symbols, marks, controls that are no
    /// white space, and code points no version has assigned yet.
    Other,
}

impl CharacterClass {
    /// The class of `character`.
    #[must_use]
    pub fn of(character: char) -> Self {
        let code = u32::from(character);
        if contains(LETTERS, code) {
            Self::Letter
        } else if contains(NUMBERS, code) {
            Self::Number
        } else if contains(WHITE_SPACE, code) {
            Self::WhiteSpace
        } else {
            Self::Other
        }
    }
}

/// Whether the step [`Digits`](super::SplitStep::Digits) cuts `character`
/// off on its own: whether it is a number of Unicode 17.0.0.
///
/// The step is Hugging Face's, which tests Rust's `char::is_numeric`; the
/// version is that of the compiler its released package was built with,
/// and so it is a later one than the regular expressions'. Thirteen
/// characters are digits here that are [`CharacterClass::Other`] to the
/// pattern, such as `U+11DE0`.
#[must_use]
pub fn is_digit(character: char) -> bool {
    contains(DIGITS, u32::from(character))
}

/// Whether `code` lies in one of the sorted, disjoint ranges of `table`.
fn contains(table: &[(u32, u32)], code: u32) -> bool {
    let after = table.partition_point(|&(first, _)| first <= code);
    after > 0 && code <= table[after - 1].1
}

#[cfg(test)]
mod tests {
    use lambda_corpus::external::unicode::{
        BinaryProperty, CategoryFile, CategoryGroup, CodePointSet, PropertyFile,
    };

    use super::*;

    fn ranges(set: &CodePointSet) -> Vec<(u32, u32)> {
        set.ranges().iter().map(|range| (range.first().get(), range.last().get())).collect()
    }

    #[test]
    fn the_tables_are_the_ranges_of_the_vendored_unicode_files() {
        let regex = CategoryFile::UNICODE_16_0_0;
        assert_eq!(LETTERS, ranges(&regex.code_points_in(CategoryGroup::Letter).unwrap()));
        assert_eq!(NUMBERS, ranges(&regex.code_points_in(CategoryGroup::Number).unwrap()));
        let white_space = PropertyFile::UNICODE_16_0_0;
        assert_eq!(regex.version(), white_space.version());
        let white_space = white_space.code_points_with(BinaryProperty::WhiteSpace).unwrap();
        assert_eq!(WHITE_SPACE, ranges(&white_space));
        let digits = CategoryFile::UNICODE_17_0_0;
        assert_eq!(DIGITS, ranges(&digits.code_points_in(CategoryGroup::Number).unwrap()));
    }

    #[test]
    fn white_space_and_digits_are_what_rust_says_where_rust_follows_their_version() {
        // White_Space has not changed since Unicode 6.3; the numbers follow
        // the compiler's version, so they are compared only at 17.0.0.
        let digits_are_comparable = char::UNICODE_VERSION == (17, 0, 0);
        for character in '\0'..=char::MAX {
            let class = CharacterClass::of(character);
            assert_eq!(class == CharacterClass::WhiteSpace, character.is_whitespace());
            if digits_are_comparable {
                assert_eq!(is_digit(character), character.is_numeric(), "{character:?}");
            }
        }
    }

    #[test]
    fn characters_fall_into_the_classes_of_their_categories() {
        let cases = [
            ('a', CharacterClass::Letter),
            ('Z', CharacterClass::Letter),
            ('é', CharacterClass::Letter),
            ('ſ', CharacterClass::Letter),
            ('λ', CharacterClass::Letter),
            ('中', CharacterClass::Letter),
            ('7', CharacterClass::Number),
            ('٣', CharacterClass::Number),
            ('½', CharacterClass::Number),
            ('Ⅻ', CharacterClass::Number),
            (' ', CharacterClass::WhiteSpace),
            ('\t', CharacterClass::WhiteSpace),
            ('\n', CharacterClass::WhiteSpace),
            ('\u{85}', CharacterClass::WhiteSpace),
            ('\u{a0}', CharacterClass::WhiteSpace),
            ('\u{3000}', CharacterClass::WhiteSpace),
            ('\'', CharacterClass::Other),
            ('!', CharacterClass::Other),
            ('\u{301}', CharacterClass::Other),
            ('\u{200b}', CharacterClass::Other),
            ('\0', CharacterClass::Other),
            ('😀', CharacterClass::Other),
            ('\u{11de0}', CharacterClass::Other),
            (char::MAX, CharacterClass::Other),
        ];
        for (character, class) in cases {
            assert_eq!(CharacterClass::of(character), class, "{character:?}");
        }
    }

    #[test]
    fn digits_are_the_numbers_of_the_later_version() {
        assert!(is_digit('7') && is_digit('½') && is_digit('٣') && is_digit('\u{11de0}'));
        assert!(!is_digit('a') && !is_digit(' ') && !is_digit('\u{11df0}'));
        let numbers_only_to_digits = ('\0'..=char::MAX)
            .filter(|&character| {
                is_digit(character) != (CharacterClass::of(character) == CharacterClass::Number)
            })
            .count();
        assert_eq!(numbers_only_to_digits, 13);
    }

    #[test]
    fn every_table_is_sorted_with_its_ranges_apart() {
        for table in [LETTERS, NUMBERS, WHITE_SPACE, DIGITS] {
            assert!(table.iter().all(|&(first, last)| first <= last && last <= 0x10_FFFF));
            assert!(table.windows(2).all(|pair| pair[0].1 + 1 < pair[1].0));
        }
    }
}
