//! The error for a name that names nothing.

use std::fmt;

/// A name that is not one of the names an option has.
///
/// Returned by the `FromStr` implementation of every enum that
/// [`named_option!`](macro@super::named_option) has given names, all of which
/// accept exactly the names their `name` methods return.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct UnknownName {
    /// What kind of thing was being named, such as `style`.
    pub kind: &'static str,
    /// The name that was given.
    pub given: String,
    /// The names that would have been accepted.
    pub expected: &'static [&'static str],
}

/// For example `unknown style "cubist": expected standard or alternative`.
impl fmt::Display for UnknownName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "unknown {} {:?}: expected ", self.kind, self.given)?;
        for (position, name) in self.expected.iter().enumerate() {
            let separator = match position {
                0 => "",
                last if last + 1 == self.expected.len() => " or ",
                _ => ", ",
            };
            write!(formatter, "{separator}{name}")?;
        }
        Ok(())
    }
}

impl std::error::Error for UnknownName {}

#[cfg(test)]
mod tests {
    use super::*;

    fn unknown(expected: &'static [&'static str]) -> UnknownName {
        UnknownName { kind: "shape", given: "blob".to_owned(), expected }
    }

    #[test]
    fn the_message_names_the_kind_the_name_and_what_would_have_been_accepted() {
        assert_eq!(
            unknown(&["round", "square", "flat"]).to_string(),
            "unknown shape \"blob\": expected round, square or flat"
        );
        assert_eq!(
            unknown(&["round", "square"]).to_string(),
            "unknown shape \"blob\": expected round or square"
        );
        assert_eq!(unknown(&["round"]).to_string(), "unknown shape \"blob\": expected round");
    }

    #[test]
    fn a_name_that_would_garble_the_message_is_quoted() {
        let error =
            UnknownName { kind: "shape", given: "a \"b\"\nc".to_owned(), expected: &["round"] };
        assert_eq!(error.to_string(), "unknown shape \"a \\\"b\\\"\\nc\": expected round");
        let empty = UnknownName { kind: "shape", given: String::new(), expected: &["round"] };
        assert_eq!(empty.to_string(), "unknown shape \"\": expected round");
    }

    #[test]
    fn it_is_an_error_like_any_other() {
        let error: Box<dyn std::error::Error + Send + Sync> = Box::new(unknown(&["round"]));
        assert!(error.source().is_none());
        assert_eq!(unknown(&["round"]), unknown(&["round"]));
        assert_ne!(unknown(&["round"]), unknown(&["flat"]));
    }
}
