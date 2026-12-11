//! What a line of a diagram depicts.

use lambda_term::option::named_option;

use crate::geometry::Orientation;

/// What a line of a diagram depicts.
///
/// The [name](Self::name) of a role is lower-case words joined by hyphens;
/// the SVG export uses it as the class of a segment.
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

named_option! {
    Role: "role" {
        AbstractionLine => "abstraction-line",
        VariableStem => "variable-stem",
        ApplicationLink => "application-link",
        FunctionStemExtension => "function-stem-extension",
        ArgumentStemExtension => "argument-stem-extension",
    }
}

impl Role {
    /// The direction lines of this role run in. Abstraction lines and
    /// application links are horizontal; everything that is part of a stem
    /// is vertical.
    #[must_use]
    pub const fn orientation(self) -> Orientation {
        match self {
            Self::AbstractionLine | Self::ApplicationLink => Orientation::Horizontal,
            Self::VariableStem | Self::FunctionStemExtension | Self::ArgumentStemExtension => {
                Orientation::Vertical
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_names_fit_an_xml_class_attribute() {
        assert_eq!(Role::ALL.len(), 5);
        for name in Role::NAMES {
            assert!(
                name.chars().all(|character| character.is_ascii_lowercase() || character == '-'),
                "{name} is not lower-case words joined by hyphens"
            );
        }
        assert_eq!(Role::VariableStem.to_string(), "variable-stem");
        assert_eq!("application-link".parse(), Ok(Role::ApplicationLink));
        assert_eq!("stem".parse::<Role>().unwrap_err().kind, "role");
    }

    #[test]
    fn exactly_the_lines_and_links_are_horizontal() {
        let horizontal: Vec<Role> = Role::ALL
            .into_iter()
            .filter(|role| role.orientation() == Orientation::Horizontal)
            .collect();
        assert_eq!(horizontal, [Role::AbstractionLine, Role::ApplicationLink]);
    }
}
