//! The parts of the Unicode Character Database that tokenizers depend on.
//!
//! A tokenizer cuts text into pieces by classes of characters: letters,
//! numbers, white space. Which characters fall into which class is set by
//! the Unicode Character Database, which changes from one version of the
//! standard to the next, and a tokenizer is only reproduced exactly with the
//! version its own code was built with. The files vendored here are those
//! versions' files, unchanged, in `corpus/external/unicode-<version>`; the
//! `README.md` there records where they came from, their checksums, and
//! which part of which tokenizer each version is for.
//!
//! | type             | file                         | holds                                     |
//! |------------------|------------------------------|-------------------------------------------|
//! | [`CategoryFile`] | `DerivedGeneralCategory.txt` | the general category of every code point  |
//! | [`PropertyFile`] | `PropList.txt`               | binary properties, such as `White_Space`  |
//!
//! Each file is read as a stream of lines ([`CategoryRanges`],
//! [`PropertyRanges`]), or gathered into the [`CodePointSet`] of a class at
//! once. The readers work on any text in the database's line format, which
//! is how their tests feed them malformed lines.

mod category;
mod code_point;
mod error;
mod lines;
mod property;
mod set;

#[cfg(test)]
mod tests;

use std::fmt;

pub use self::category::{CategoryGroup, GeneralCategory, UnknownCategory, UnknownCategoryGroup};
pub use self::code_point::{CodePoint, CodePointRange};
pub use self::error::{UnicodeError, UnicodeErrorKind};
pub use self::lines::{CategoryRange, CategoryRanges, PropertyRanges};
pub use self::property::BinaryProperty;
pub use self::set::CodePointSet;

/// A version of the Unicode Standard: `16.0.0`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Version {
    /// The major version: `16`.
    pub major: u8,
    /// The minor version: `0`.
    pub minor: u8,
    /// The update: `0`.
    pub update: u8,
}

impl fmt::Display for Version {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.update)
    }
}

/// Version 16.0.0, the version of the regular expressions of Hugging Face's
/// tokenizers.
const UNICODE_16_0_0: Version = Version { major: 16, minor: 0, update: 0 };

/// Version 17.0.0, the version of Rust's `char::is_numeric` in the build
/// of Hugging Face's tokenizers that splits off digits.
const UNICODE_17_0_0: Version = Version { major: 17, minor: 0, update: 0 };

/// `DerivedGeneralCategory.txt` of one version, as vendored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CategoryFile {
    version: Version,
    text: &'static str,
}

impl CategoryFile {
    /// The name of the file in the database.
    pub const NAME: &'static str = "DerivedGeneralCategory.txt";

    /// The general categories of Unicode 16.0.0.
    pub const UNICODE_16_0_0: Self = Self {
        version: UNICODE_16_0_0,
        text: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../corpus/external/unicode-16.0.0/DerivedGeneralCategory.txt"
        )),
    };

    /// The general categories of Unicode 17.0.0.
    pub const UNICODE_17_0_0: Self = Self {
        version: UNICODE_17_0_0,
        text: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../corpus/external/unicode-17.0.0/DerivedGeneralCategory.txt"
        )),
    };

    /// Every version vendored, oldest first.
    pub const ALL: [Self; 2] = [Self::UNICODE_16_0_0, Self::UNICODE_17_0_0];

    /// The version of the standard the file belongs to.
    #[must_use]
    pub const fn version(self) -> Version {
        self.version
    }

    /// The text of the file.
    #[must_use]
    pub const fn text(self) -> &'static str {
        self.text
    }

    /// The lines of the file, read one at a time.
    #[must_use]
    pub fn ranges(self) -> CategoryRanges<'static> {
        CategoryRanges::new(self.text)
    }

    /// Every code point whose category is in `group`: `\p{L}` of a regular
    /// expression for [`CategoryGroup::Letter`].
    ///
    /// # Errors
    ///
    /// The first line of the file that cannot be read; none can in the
    /// files as vendored, which the tests of this crate check.
    pub fn code_points_in(self, group: CategoryGroup) -> Result<CodePointSet, UnicodeError> {
        self.ranges()
            .filter_map(|line| match line {
                Ok(line) if line.category.group() == group => Some(Ok(line.range)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
            .collect()
    }
}

/// `PropList.txt` of one version, as vendored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PropertyFile {
    version: Version,
    text: &'static str,
}

impl PropertyFile {
    /// The name of the file in the database.
    pub const NAME: &'static str = "PropList.txt";

    /// The binary properties of Unicode 16.0.0.
    pub const UNICODE_16_0_0: Self = Self {
        version: UNICODE_16_0_0,
        text: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../corpus/external/unicode-16.0.0/PropList.txt"
        )),
    };

    /// Every version vendored, oldest first.
    pub const ALL: [Self; 1] = [Self::UNICODE_16_0_0];

    /// The version of the standard the file belongs to.
    #[must_use]
    pub const fn version(self) -> Version {
        self.version
    }

    /// The text of the file.
    #[must_use]
    pub const fn text(self) -> &'static str {
        self.text
    }

    /// The ranges the file gives `property`, read one line at a time.
    #[must_use]
    pub fn ranges(self, property: BinaryProperty) -> PropertyRanges<'static> {
        PropertyRanges::new(self.text, property)
    }

    /// Every code point that has `property`: `\s` of a regular expression
    /// for [`BinaryProperty::WhiteSpace`].
    ///
    /// # Errors
    ///
    /// The first line of the file that cannot be read; none can in the
    /// files as vendored, which the tests of this crate check.
    pub fn code_points_with(self, property: BinaryProperty) -> Result<CodePointSet, UnicodeError> {
        self.ranges(property).collect()
    }
}
