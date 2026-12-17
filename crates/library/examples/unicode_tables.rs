//! Prints the tables of character classes that the pre-tokenizer of
//! `lambda_library::components::text::split` reads, from the files of the
//! Unicode Character Database that `lambda-corpus` vendors:
//!
//! ```sh
//! cargo run -p lambda-library --example unicode_tables \
//!     > crates/library/src/components/text/split/tables.rs
//! ```
//!
//! A test of the library reads the same files and compares the ranges, so
//! the tables cannot drift from the files.

use std::fmt::Write as _;

use lambda_corpus::external::unicode::{
    BinaryProperty, CategoryFile, CategoryGroup, CodePointSet, PropertyFile, UnicodeError,
};

fn main() {
    match tables() {
        Ok(text) => print!("{text}"),
        Err(error) => {
            eprintln!("the vendored Unicode files do not read: {error}");
            std::process::exit(1);
        }
    }
}

/// The text of the file of tables.
fn tables() -> Result<String, UnicodeError> {
    let regex = CategoryFile::UNICODE_16_0_0;
    let digits = CategoryFile::UNICODE_17_0_0;
    let white_space = PropertyFile::UNICODE_16_0_0;
    let mut text = String::from(
        "//! The character classes of the pre-tokenizer, as ranges of code points.\n\
         //!\n\
         //! Generated from the Unicode Character Database that `lambda-corpus`\n\
         //! vendors, by\n\
         //! `cargo run -p lambda-library --example unicode_tables`; a test reads\n\
         //! the same files and compares. Each table is sorted, its ranges\n\
         //! disjoint and apart, both ends included.\n\
         //!\n\
         //! Derived from the Unicode Character Database, under the Unicode\n\
         //! License V3; see `corpus/external/unicode-16.0.0/LICENSE` and\n\
         //! `corpus/external/unicode-17.0.0/LICENSE`.\n",
    );
    table(
        &mut text,
        "LETTERS",
        &format!("The letters of Unicode {}: the general categories `L*`.", regex.version()),
        &regex.code_points_in(CategoryGroup::Letter)?,
    );
    table(
        &mut text,
        "NUMBERS",
        &format!("The numbers of Unicode {}: the general categories `N*`.", regex.version()),
        &regex.code_points_in(CategoryGroup::Number)?,
    );
    table(
        &mut text,
        "WHITE_SPACE",
        &format!(
            "The white space of Unicode {}: the property `White_Space`.",
            white_space.version()
        ),
        &white_space.code_points_with(BinaryProperty::WhiteSpace)?,
    );
    table(
        &mut text,
        "DIGITS",
        &format!("The numbers of Unicode {}: the general categories `N*`.", digits.version()),
        &digits.code_points_in(CategoryGroup::Number)?,
    );
    Ok(text)
}

/// Appends the table `name` of `set`, documented by `summary`.
fn table(text: &mut String, name: &str, summary: &str, set: &CodePointSet) {
    let _ = write!(text, "\n/// {summary}\npub(super) const {name}: &[(u32, u32)] = &[\n");
    for range in set.ranges() {
        let _ =
            writeln!(text, "    (0x{:04X}, 0x{:04X}),", range.first().get(), range.last().get());
    }
    text.push_str("];\n");
}
