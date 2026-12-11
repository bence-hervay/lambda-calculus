//! The two ways of drawing applications.

use lambda_term::option::named_option;

/// How variables and applications are drawn. Abstractions look the same in
/// both styles.
///
/// The names are those of [Tromp's page](https://tromp.github.io/cl/diagrams.html),
/// which shows every example in both styles.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Style {
    /// Applications link the leftmost variables of function and argument.
    ///
    /// Every variable hangs down to the level it occurs at, and the stem of
    /// an application's function continues one level below the link. The
    /// picture of a term therefore always ends in a single stem, in the
    /// column of its leftmost variable.
    #[default]
    Standard,
    /// Applications link the nearest variables of function and argument.
    ///
    /// A variable stops at the line of the innermost abstraction around it
    /// and is lengthened only as far as the links that use it; nothing
    /// continues below a link. An application is entered from above through
    /// the stem its function ends in, and left through the stem its argument
    /// starts with, so the links form a path instead of a comb. The picture
    /// is two pixel rows shorter than the standard one.
    Alternative,
}

named_option! {
    Style: "style" {
        Standard => "standard",
        Alternative => "alternative",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_styles_are_named_as_on_tromps_page() {
        assert_eq!(Style::ALL, [Style::Standard, Style::Alternative]);
        assert_eq!(Style::NAMES, ["standard", "alternative"]);
        assert_eq!("alternative".parse(), Ok(Style::Alternative));
        assert_eq!(
            "cubist".parse::<Style>().unwrap_err().to_string(),
            "unknown style \"cubist\": expected standard or alternative"
        );
        assert_eq!(Style::default(), Style::Standard);
    }
}
