//! JSON, as much of it as the reports need.
//!
//! | module    | what it does                                                  |
//! |-----------|---------------------------------------------------------------|
//! | `write`   | puts values together as text; the reports are built with it   |
//! | [`parse`] | reads a document back into a [`Json`], or says where it fails |
//!
//! A number is kept as the text it was written as, so that a count of
//! beta-steps comes back as exactly the count that was written.

mod read;
pub(crate) mod write;

pub use self::read::{JsonError, JsonErrorKind, NESTING_LIMIT, parse};

/// A JSON value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Json {
    /// `null`.
    Null,
    /// `true` or `false`.
    Boolean(bool),
    /// A number, as it is written.
    Number(String),
    /// A string, with its escapes resolved.
    String(String),
    /// An array.
    Array(Vec<Json>),
    /// An object: its members in the order they are written, each name
    /// once.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// The member of an object with this name, if the value is an object
    /// and has one.
    #[must_use]
    pub fn member(&self, name: &str) -> Option<&Json> {
        match self {
            Self::Object(members) => {
                members.iter().find(|(member, _)| member == name).map(|(_, value)| value)
            }
            Self::Null | Self::Boolean(_) | Self::Number(_) | Self::String(_) | Self::Array(_) => {
                None
            }
        }
    }

    /// What kind of value this is, as it reads in a sentence.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Boolean(_) => "a boolean",
            Self::Number(_) => "a number",
            Self::String(_) => "a string",
            Self::Array(_) => "an array",
            Self::Object(_) => "an object",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_is_found_by_its_name_in_an_object_only() {
        let object = parse(r#"{"a": 1, "b": [true, null]}"#).unwrap();
        assert_eq!(object.member("a"), Some(&Json::Number("1".to_owned())));
        assert_eq!(object.member("b"), Some(&Json::Array(vec![Json::Boolean(true), Json::Null])));
        assert_eq!(object.member("c"), None);
        assert_eq!(Json::Array(Vec::new()).member("a"), None);
        assert_eq!(Json::Null.member("a"), None);
    }

    #[test]
    fn every_kind_of_value_has_a_name() {
        let kinds: Vec<&str> = ["null", "true", "1", "\"\"", "[]", "{}"]
            .into_iter()
            .map(|text| parse(text).unwrap().kind())
            .collect();
        assert_eq!(kinds, ["null", "a boolean", "a number", "a string", "an array", "an object"]);
    }
}
