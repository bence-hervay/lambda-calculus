//! Binary properties of code points.

use std::fmt;

/// A property a code point has or lacks, of those `PropList.txt` lists.
///
/// Only the properties something here reads are variants; a line of
/// `PropList.txt` that gives another property is passed over once it has
/// been checked to be well formed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum BinaryProperty {
    /// `White_Space`: the code points that regular expressions match by
    /// `\s`, and that Rust's `char::is_whitespace` accepts.
    WhiteSpace,
}

impl BinaryProperty {
    /// Every property that is a variant.
    pub const ALL: [Self; 1] = [Self::WhiteSpace];

    /// The name of the property, as the files of the database write it:
    /// `White_Space`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::WhiteSpace => "White_Space",
        }
    }
}

impl fmt::Display for BinaryProperty {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}
