//! The general categories of code points.

use std::fmt;
use std::str::FromStr;

/// The general category of a code point, as the database assigns one to
/// every code point.
///
/// [`name`](Self::name) is the short alias the files of the database use,
/// `Lu`; each variant's documentation says what it holds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum GeneralCategory {
    /// `Lu`: an uppercase letter.
    UppercaseLetter,
    /// `Ll`: a lowercase letter.
    LowercaseLetter,
    /// `Lt`: a digraph whose first part is uppercase.
    TitlecaseLetter,
    /// `Lm`: a modifier letter.
    ModifierLetter,
    /// `Lo`: another letter, such as a syllable or an ideograph.
    OtherLetter,
    /// `Mn`: a nonspacing combining mark.
    NonspacingMark,
    /// `Mc`: a spacing combining mark.
    SpacingMark,
    /// `Me`: an enclosing combining mark.
    EnclosingMark,
    /// `Nd`: a decimal digit.
    DecimalNumber,
    /// `Nl`: a letterlike numeric character, such as a Roman numeral.
    LetterNumber,
    /// `No`: another numeric character, such as a fraction or a superscript.
    OtherNumber,
    /// `Pc`: a connecting punctuation mark, such as the low line.
    ConnectorPunctuation,
    /// `Pd`: a dash or hyphen.
    DashPunctuation,
    /// `Ps`: an opening punctuation mark of a pair.
    OpenPunctuation,
    /// `Pe`: a closing punctuation mark of a pair.
    ClosePunctuation,
    /// `Pi`: an initial quotation mark.
    InitialPunctuation,
    /// `Pf`: a final quotation mark.
    FinalPunctuation,
    /// `Po`: another punctuation mark.
    OtherPunctuation,
    /// `Sm`: a symbol of mathematics.
    MathSymbol,
    /// `Sc`: a currency sign.
    CurrencySymbol,
    /// `Sk`: a non-letterlike modifier symbol.
    ModifierSymbol,
    /// `So`: another symbol.
    OtherSymbol,
    /// `Zs`: a space character of non-zero width.
    SpaceSeparator,
    /// `Zl`: the line separator.
    LineSeparator,
    /// `Zp`: the paragraph separator.
    ParagraphSeparator,
    /// `Cc`: a control character.
    Control,
    /// `Cf`: a format control character.
    Format,
    /// `Cs`: a surrogate code point.
    Surrogate,
    /// `Co`: a code point for private use.
    PrivateUse,
    /// `Cn`: a reserved code point or a noncharacter.
    Unassigned,
}

/// The seven groups the general categories fall into, named by the first
/// letter their categories share: `\p{L}` of a regular expression is
/// [`CategoryGroup::Letter`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum CategoryGroup {
    /// `L`: letters.
    Letter,
    /// `M`: marks.
    Mark,
    /// `N`: numbers.
    Number,
    /// `P`: punctuation.
    Punctuation,
    /// `S`: symbols.
    Symbol,
    /// `Z`: separators.
    Separator,
    /// `C`: everything else: controls, formats, surrogates, private use and unassigned code points.
    Other,
}

impl GeneralCategory {
    /// Every general category, in the order of the standard's table.
    pub const ALL: [Self; 30] = [
        Self::UppercaseLetter,
        Self::LowercaseLetter,
        Self::TitlecaseLetter,
        Self::ModifierLetter,
        Self::OtherLetter,
        Self::NonspacingMark,
        Self::SpacingMark,
        Self::EnclosingMark,
        Self::DecimalNumber,
        Self::LetterNumber,
        Self::OtherNumber,
        Self::ConnectorPunctuation,
        Self::DashPunctuation,
        Self::OpenPunctuation,
        Self::ClosePunctuation,
        Self::InitialPunctuation,
        Self::FinalPunctuation,
        Self::OtherPunctuation,
        Self::MathSymbol,
        Self::CurrencySymbol,
        Self::ModifierSymbol,
        Self::OtherSymbol,
        Self::SpaceSeparator,
        Self::LineSeparator,
        Self::ParagraphSeparator,
        Self::Control,
        Self::Format,
        Self::Surrogate,
        Self::PrivateUse,
        Self::Unassigned,
    ];

    /// The short alias of the category, as the files of the database write
    /// it: `Lu`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::UppercaseLetter => "Lu",
            Self::LowercaseLetter => "Ll",
            Self::TitlecaseLetter => "Lt",
            Self::ModifierLetter => "Lm",
            Self::OtherLetter => "Lo",
            Self::NonspacingMark => "Mn",
            Self::SpacingMark => "Mc",
            Self::EnclosingMark => "Me",
            Self::DecimalNumber => "Nd",
            Self::LetterNumber => "Nl",
            Self::OtherNumber => "No",
            Self::ConnectorPunctuation => "Pc",
            Self::DashPunctuation => "Pd",
            Self::OpenPunctuation => "Ps",
            Self::ClosePunctuation => "Pe",
            Self::InitialPunctuation => "Pi",
            Self::FinalPunctuation => "Pf",
            Self::OtherPunctuation => "Po",
            Self::MathSymbol => "Sm",
            Self::CurrencySymbol => "Sc",
            Self::ModifierSymbol => "Sk",
            Self::OtherSymbol => "So",
            Self::SpaceSeparator => "Zs",
            Self::LineSeparator => "Zl",
            Self::ParagraphSeparator => "Zp",
            Self::Control => "Cc",
            Self::Format => "Cf",
            Self::Surrogate => "Cs",
            Self::PrivateUse => "Co",
            Self::Unassigned => "Cn",
        }
    }

    /// The group the category belongs to.
    #[must_use]
    pub const fn group(self) -> CategoryGroup {
        match self {
            Self::UppercaseLetter
            | Self::LowercaseLetter
            | Self::TitlecaseLetter
            | Self::ModifierLetter
            | Self::OtherLetter => CategoryGroup::Letter,
            Self::NonspacingMark | Self::SpacingMark | Self::EnclosingMark => CategoryGroup::Mark,
            Self::DecimalNumber | Self::LetterNumber | Self::OtherNumber => CategoryGroup::Number,
            Self::ConnectorPunctuation
            | Self::DashPunctuation
            | Self::OpenPunctuation
            | Self::ClosePunctuation
            | Self::InitialPunctuation
            | Self::FinalPunctuation
            | Self::OtherPunctuation => CategoryGroup::Punctuation,
            Self::MathSymbol | Self::CurrencySymbol | Self::ModifierSymbol | Self::OtherSymbol => {
                CategoryGroup::Symbol
            }
            Self::SpaceSeparator | Self::LineSeparator | Self::ParagraphSeparator => {
                CategoryGroup::Separator
            }
            Self::Control
            | Self::Format
            | Self::Surrogate
            | Self::PrivateUse
            | Self::Unassigned => CategoryGroup::Other,
        }
    }
}

impl CategoryGroup {
    /// Every group, in the order of the standard's table.
    pub const ALL: [Self; 7] = [
        Self::Letter,
        Self::Mark,
        Self::Number,
        Self::Punctuation,
        Self::Symbol,
        Self::Separator,
        Self::Other,
    ];

    /// The letter that names the group: `L`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Letter => "L",
            Self::Mark => "M",
            Self::Number => "N",
            Self::Punctuation => "P",
            Self::Symbol => "S",
            Self::Separator => "Z",
            Self::Other => "C",
        }
    }
}

impl fmt::Display for GeneralCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for CategoryGroup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A name that is not the short alias of a general category.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownCategory(pub String);

impl fmt::Display for UnknownCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} is not a general category", self.0)
    }
}

impl std::error::Error for UnknownCategory {}

impl FromStr for GeneralCategory {
    type Err = UnknownCategory;

    /// The category of a short alias, `Lu`. Only the short aliases are
    /// accepted, and only as the database spells them.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|category| category.name() == name)
            .ok_or_else(|| UnknownCategory(name.to_owned()))
    }
}

/// A name that is not the letter of a group of general categories.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownCategoryGroup(pub String);

impl fmt::Display for UnknownCategoryGroup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} is not a group of general categories", self.0)
    }
}

impl std::error::Error for UnknownCategoryGroup {}

impl FromStr for CategoryGroup {
    type Err = UnknownCategoryGroup;

    /// The group named by its letter, `L`.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|group| group.name() == name)
            .ok_or_else(|| UnknownCategoryGroup(name.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_category_reads_back_from_its_name() {
        for category in GeneralCategory::ALL {
            assert_eq!(category.name().parse(), Ok(category));
            assert_eq!(category.to_string(), category.name());
        }
        for group in CategoryGroup::ALL {
            assert_eq!(group.name().parse(), Ok(group));
            assert_eq!(group.to_string(), group.name());
        }
    }

    #[test]
    fn a_category_belongs_to_the_group_its_name_begins_with() {
        for category in GeneralCategory::ALL {
            assert!(category.name().starts_with(category.group().name()), "{category}");
        }
        for group in CategoryGroup::ALL {
            assert!(GeneralCategory::ALL.iter().any(|category| category.group() == group));
        }
    }

    #[test]
    fn long_names_lowercase_and_groups_are_no_categories() {
        for name in ["Lowercase_Letter", "lu", "LU", "L", "", "Lu "] {
            assert_eq!(name.parse::<GeneralCategory>(), Err(UnknownCategory(name.to_owned())));
        }
        assert_eq!(
            "Letter".parse::<GeneralCategory>().unwrap_err().to_string(),
            "\"Letter\" is not a general category"
        );
        assert_eq!(
            "Lu".parse::<CategoryGroup>().unwrap_err().to_string(),
            "\"Lu\" is not a group of general categories"
        );
    }
}
