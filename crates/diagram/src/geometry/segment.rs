//! Lines that know what they depict.

use std::fmt;

use lambda_term::TermId;

use super::line::Line;

/// What a line of a diagram depicts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Role {
    /// The horizontal line of an abstraction, spanning everything in its
    /// body.
    AbstractionLine,
    /// The vertical line of a variable occurrence, hanging down from the line
    /// of the abstraction that binds it.
    VariableStem,
    /// The horizontal line of an application, joining the stem of its
    /// function to the stem of its argument.
    ApplicationLink,
    /// The vertical line that lengthens the stem of an application's function
    /// down to the link, or past it.
    FunctionStemExtension,
    /// The vertical line that lengthens the stem of an application's argument
    /// down to the link.
    ArgumentStemExtension,
}

/// One line of a diagram, and what it stands for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Segment {
    /// Where the line is.
    pub line: Line,
    /// What the line depicts.
    pub role: Role,
    /// The node the line was drawn for: an abstraction for
    /// [`Role::AbstractionLine`], a variable for [`Role::VariableStem`] and
    /// an application for the other three roles.
    ///
    /// Terms are stored with maximal sharing, so a node that occurs several
    /// times in a term has one handle and several sets of segments.
    pub node: TermId,
}

impl Role {
    /// Every role, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::AbstractionLine,
        Self::VariableStem,
        Self::ApplicationLink,
        Self::FunctionStemExtension,
        Self::ArgumentStemExtension,
    ];

    /// A stable, machine-readable name: lower-case words joined by hyphens.
    /// The SVG export uses it as the class of a segment.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AbstractionLine => "abstraction-line",
            Self::VariableStem => "variable-stem",
            Self::ApplicationLink => "application-link",
            Self::FunctionStemExtension => "function-stem-extension",
            Self::ArgumentStemExtension => "argument-stem-extension",
        }
    }

    /// Whether lines of this role run horizontally. Abstraction lines and
    /// application links do; everything that is part of a stem is vertical.
    #[must_use]
    pub const fn is_horizontal(self) -> bool {
        match self {
            Self::AbstractionLine | Self::ApplicationLink => true,
            Self::VariableStem | Self::FunctionStemExtension | Self::ArgumentStemExtension => false,
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_names_are_distinct_and_fit_an_xml_class_attribute() {
        let names: Vec<&str> = Role::ALL.iter().map(|role| role.name()).collect();
        for (position, name) in names.iter().enumerate() {
            assert!(!names[position + 1..].contains(name), "{name} is listed twice");
            assert!(
                name.chars().all(|character| character.is_ascii_lowercase() || character == '-')
            );
            assert_eq!(Role::ALL[position].to_string(), *name);
        }
    }

    #[test]
    fn exactly_the_lines_and_links_are_horizontal() {
        let horizontal: Vec<Role> =
            Role::ALL.into_iter().filter(|role| role.is_horizontal()).collect();
        assert_eq!(horizontal, [Role::AbstractionLine, Role::ApplicationLink]);
    }

    #[test]
    fn a_segment_is_six_words() {
        // Three coordinates and a tag for the line, the node, and the role.
        assert_eq!(size_of::<Segment>(), 24);
    }
}
