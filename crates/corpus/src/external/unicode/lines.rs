//! The reader of the database's line format.
//!
//! ```text
//! 0041..005A    ; Lu #   [26] LATIN CAPITAL LETTER A..LATIN CAPITAL LETTER Z
//! 0020          ; White_Space # Zs       SPACE
//! ```
//!
//! A line holds a code point or a range of them, `;`, and a value; a `#`
//! begins a comment that runs to the end of the line. Code points are four
//! to six hexadecimal digits, a range is two of them joined by `..`, and
//! spaces around a field do not count. Blank lines and lines of comment
//! alone are passed over.
//!
//! The reader checks each line on its own. That the lines of a file cover
//! every code point once is a property of the file, which the tests of the
//! vendored files check.

use std::str::Lines;

use lambda_syntax::{LineNumber, Location, Span};

use super::category::GeneralCategory;
use super::code_point::{CodePoint, CodePointRange};
use super::error::{UnicodeError, UnicodeErrorKind};
use super::property::BinaryProperty;

/// A range of code points and the general category a file gives them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CategoryRange {
    /// The code points.
    pub range: CodePointRange,
    /// Their category.
    pub category: GeneralCategory,
}

/// The lines of a file of general categories, such as
/// `DerivedGeneralCategory.txt`, read one at a time.
///
/// A malformed line yields an error and the iteration goes on with the next
/// line.
#[derive(Clone, Debug)]
pub struct CategoryRanges<'text> {
    lines: DataLines<'text>,
}

impl<'text> CategoryRanges<'text> {
    /// Reads the lines of `text`.
    #[must_use]
    pub fn new(text: &'text str) -> Self {
        Self { lines: DataLines::new(text) }
    }
}

impl Iterator for CategoryRanges<'_> {
    type Item = Result<CategoryRange, UnicodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        let line = self.lines.next()?;
        Some(line.and_then(|line| {
            let category = line
                .value
                .parse()
                .map_err(|unknown| line.error(line.value, UnicodeErrorKind::Category(unknown)))?;
            Ok(CategoryRange { range: line.range, category })
        }))
    }
}

/// The ranges of code points that a file of binary properties, such as
/// `PropList.txt`, gives one property, read one line at a time.
///
/// A malformed line yields an error, whichever property it gives, and the
/// iteration goes on with the next line.
#[derive(Clone, Debug)]
pub struct PropertyRanges<'text> {
    lines: DataLines<'text>,
    property: BinaryProperty,
}

impl<'text> PropertyRanges<'text> {
    /// Reads the lines of `text` that give `property`.
    #[must_use]
    pub fn new(text: &'text str, property: BinaryProperty) -> Self {
        Self { lines: DataLines::new(text), property }
    }
}

impl Iterator for PropertyRanges<'_> {
    type Item = Result<CodePointRange, UnicodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let line = match self.lines.next()? {
                Ok(line) => line,
                Err(error) => return Some(Err(error)),
            };
            let well_formed = !line.value.is_empty()
                && line.value.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
            if !well_formed {
                let kind = UnicodeErrorKind::PropertyName(line.value.to_owned());
                return Some(Err(line.error(line.value, kind)));
            }
            if line.value == self.property.name() {
                return Some(Ok(line.range));
            }
        }
    }
}

/// The lines of a file that hold data, with their code points read and
/// their value still text.
#[derive(Clone, Debug)]
struct DataLines<'text> {
    lines: Lines<'text>,
    /// The number of the line `lines` yields next.
    line: LineNumber,
}

/// A line that holds data.
struct DataLine<'text> {
    number: LineNumber,
    /// The whole line, for the columns of errors.
    text: &'text str,
    range: CodePointRange,
    /// The value, without the spaces around it.
    value: &'text str,
}

impl<'text> DataLines<'text> {
    fn new(text: &'text str) -> Self {
        Self { lines: text.lines(), line: LineNumber::FIRST }
    }
}

impl<'text> Iterator for DataLines<'text> {
    type Item = Result<DataLine<'text>, UnicodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let text = self.lines.next()?;
            let number = self.line;
            self.line = number.next();
            let data = text.split_once('#').map_or(text, |(data, _)| data);
            if data.trim().is_empty() {
                continue;
            }
            return Some(DataLine::read(number, text, data));
        }
    }
}

impl<'text> DataLine<'text> {
    /// Reads the line `text`, of which `data` is the part before the
    /// comment.
    fn read(number: LineNumber, text: &'text str, data: &'text str) -> Result<Self, UnicodeError> {
        let at = |part: &str, kind| UnicodeError { location: locate(number, text, part), kind };
        let fields: Vec<&str> = data.split(';').collect();
        let [code_points, value] = fields[..] else {
            return Err(at(data.trim_start(), UnicodeErrorKind::FieldCount(fields.len())));
        };
        let code_points = code_points.trim();
        let (first_text, last_text) =
            code_points.split_once("..").unwrap_or((code_points, code_points));
        let first = code_point(first_text).map_err(|kind| at(first_text, kind))?;
        let last = code_point(last_text).map_err(|kind| at(last_text, kind))?;
        let range = CodePointRange::new(first, last)
            .ok_or_else(|| at(code_points, UnicodeErrorKind::ReversedRange { first, last }))?;
        Ok(Self { number, text, range, value: value.trim() })
    }

    /// The error `kind` at `part` of the line.
    fn error(&self, part: &str, kind: UnicodeErrorKind) -> UnicodeError {
        UnicodeError { location: locate(self.number, self.text, part), kind }
    }
}

/// Reads a code point written as four to six hexadecimal digits.
fn code_point(text: &str) -> Result<CodePoint, UnicodeErrorKind> {
    let syntax = || UnicodeErrorKind::CodePointSyntax(text.to_owned());
    if !(4..=6).contains(&text.len()) || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(syntax());
    }
    let number = u32::from_str_radix(text, 16).map_err(|_| syntax())?;
    CodePoint::try_new(number).ok_or(UnicodeErrorKind::PastLastCodePoint(number))
}

/// The location of `part`, which must be a part of the line `text`.
fn locate(number: LineNumber, text: &str, part: &str) -> Location {
    let offset = (part.as_ptr() as usize).saturating_sub(text.as_ptr() as usize);
    // A line is shorter than 4 GiB, which is what a span can point into.
    let column = Span::empty(u32::try_from(offset).unwrap_or(u32::MAX)).location(text).column;
    Location { line: number, column }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::ColumnNumber;

    use super::*;
    use crate::external::unicode::UnknownCategory;

    fn categories(text: &str) -> Vec<Result<CategoryRange, UnicodeError>> {
        CategoryRanges::new(text).collect()
    }

    fn range(first: u32, last: u32) -> CodePointRange {
        CodePointRange::new(CodePoint::new(first), CodePoint::new(last)).unwrap()
    }

    fn error(line: u32, column: u32, kind: UnicodeErrorKind) -> UnicodeError {
        UnicodeError {
            location: Location { line: LineNumber::new(line), column: ColumnNumber::new(column) },
            kind,
        }
    }

    #[test]
    fn lines_of_data_are_read_and_comments_and_blank_lines_passed_over() {
        let text = "# DerivedGeneralCategory-16.0.0.txt\n\n# @missing: 0000..10FFFF; Cn\n\
                    0041..005A    ; Lu #   [26] LATIN CAPITAL LETTER A..Z\r\n\
                    \t0020 ;Zs\n  \n10FFFF;Cn# the last";
        let ranges: Vec<CategoryRange> =
            categories(text).into_iter().collect::<Result<_, _>>().unwrap();
        assert_eq!(
            ranges,
            [
                CategoryRange {
                    range: range(0x41, 0x5A),
                    category: GeneralCategory::UppercaseLetter
                },
                CategoryRange {
                    range: range(0x20, 0x20),
                    category: GeneralCategory::SpaceSeparator
                },
                CategoryRange {
                    range: range(0x10_FFFF, 0x10_FFFF),
                    category: GeneralCategory::Unassigned
                },
            ]
        );
        assert_eq!(categories(""), []);
    }

    #[test]
    fn a_line_without_exactly_two_fields_is_reported_and_the_reading_goes_on() {
        let found = categories("0041 Lu\n0041;Lu\n  0041;Lu;extra # comment\n;\n");
        assert_eq!(found.len(), 4);
        assert_eq!(found[0], Err(error(1, 1, UnicodeErrorKind::FieldCount(1))));
        assert!(found[1].is_ok());
        assert_eq!(found[2], Err(error(3, 3, UnicodeErrorKind::FieldCount(3))));
        assert_eq!(
            found[2].as_ref().unwrap_err().to_string(),
            "line 3, column 3: expected two fields separated by `;`, code points and a value, \
             found 3"
        );
        assert_eq!(found[3], Err(error(4, 1, UnicodeErrorKind::CodePointSyntax(String::new()))));
    }

    #[test]
    fn code_points_have_four_to_six_hexadecimal_digits() {
        let found = categories(
            "041;Lu\n0000041;Lu\n00G1;Lu\n+041;Lu\n0041..;Lu\n0041...0042;Lu\n00e9;Ll\n",
        );
        let syntax = |line, column, text: &str| {
            Err(error(line, column, UnicodeErrorKind::CodePointSyntax(text.to_owned())))
        };
        assert_eq!(found[0], syntax(1, 1, "041"));
        assert_eq!(found[1], syntax(2, 1, "0000041"));
        assert_eq!(found[2], syntax(3, 1, "00G1"));
        assert_eq!(found[3], syntax(4, 1, "+041"));
        assert_eq!(found[4], syntax(5, 7, ""));
        assert_eq!(found[5], syntax(6, 7, ".0042"));
        assert_eq!(found[6].as_ref().map(|range| range.range), Ok(range(0xE9, 0xE9)));
        assert_eq!(
            found[2].as_ref().unwrap_err().to_string(),
            "line 3, column 1: expected a code point of four to six hexadecimal digits, \
             found \"00G1\""
        );
    }

    #[test]
    fn code_points_end_at_u_10ffff() {
        let found = categories("10FFFF;Cn\n110000;Cn\n0000..FFFFFF;Cn\n");
        assert!(found[0].is_ok());
        assert_eq!(found[1], Err(error(2, 1, UnicodeErrorKind::PastLastCodePoint(0x11_0000))));
        assert_eq!(found[2], Err(error(3, 7, UnicodeErrorKind::PastLastCodePoint(0xFF_FFFF))));
        assert_eq!(
            found[1].as_ref().unwrap_err().to_string(),
            "line 2, column 1: 110000 is past the last code point, U+10FFFF"
        );
    }

    #[test]
    fn a_range_that_ends_before_it_starts_is_reported_at_its_start() {
        let found = categories("  005A..0041 ; Lu\n0041..0041;Lu\n");
        let reversed = UnicodeErrorKind::ReversedRange {
            first: CodePoint::new(0x5A),
            last: CodePoint::new(0x41),
        };
        assert_eq!(found[0], Err(error(1, 3, reversed)));
        assert_eq!(
            found[0].as_ref().unwrap_err().to_string(),
            "line 1, column 3: the range ends at U+0041, before it starts at U+005A"
        );
        assert_eq!(found[1].as_ref().map(|range| range.range.count()), Ok(1));
    }

    #[test]
    fn a_value_that_is_no_general_category_is_reported_at_the_value() {
        let found = categories("0041; Letter\n0041;\n0041 ; lu # lowercase\n");
        let unknown = |line, column, name: &str| {
            Err(error(line, column, UnicodeErrorKind::Category(UnknownCategory(name.to_owned()))))
        };
        assert_eq!(found[0], unknown(1, 7, "Letter"));
        assert_eq!(found[1], unknown(2, 6, ""));
        assert_eq!(found[2], unknown(3, 8, "lu"));
        assert_eq!(
            found[0].as_ref().unwrap_err().to_string(),
            "line 1, column 7: \"Letter\" is not a general category"
        );
    }

    #[test]
    fn columns_count_characters_and_lines_count_comment_lines_too() {
        // Two no-break spaces, of two bytes each, stand before the field;
        // they are spaces to the reader, and one column each.
        let found = categories("# λλλ\n\n\u{a0}\u{a0}0041 ; Letter\n");
        let unknown = UnknownCategory("Letter".to_owned());
        assert_eq!(found, [Err(error(3, 10, UnicodeErrorKind::Category(unknown)))]);
    }

    #[test]
    fn properties_are_read_for_the_property_asked_for_and_others_are_passed_over() {
        let text = "0009..000D    ; White_Space # Cc   [5]\n\
                    0020          ; Bidi_Control\n\
                    0020          ; White_Space # Zs       SPACE\n";
        let found: Vec<CodePointRange> = PropertyRanges::new(text, BinaryProperty::WhiteSpace)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(found, [range(0x09, 0x0D), range(0x20, 0x20)]);
    }

    #[test]
    fn a_malformed_line_of_another_property_is_still_reported() {
        let text =
            "0020;White Space\n0020;\n0020 Bidi_Control\n0041..0040;Dash\n0009;White_Space\n";
        let found: Vec<_> = PropertyRanges::new(text, BinaryProperty::WhiteSpace).collect();
        let name = |line, column, text: &str| {
            Err(error(line, column, UnicodeErrorKind::PropertyName(text.to_owned())))
        };
        assert_eq!(found[0], name(1, 6, "White Space"));
        assert_eq!(found[1], name(2, 6, ""));
        assert_eq!(found[2], Err(error(3, 1, UnicodeErrorKind::FieldCount(1))));
        assert!(matches!(
            found[3],
            Err(UnicodeError { kind: UnicodeErrorKind::ReversedRange { .. }, .. })
        ));
        assert_eq!(found[4], Ok(range(0x09, 0x09)));
        assert_eq!(found.len(), 5);
        assert_eq!(
            found[0].as_ref().unwrap_err().to_string(),
            "line 1, column 6: \"White Space\" is not the name of a property"
        );
    }
}
