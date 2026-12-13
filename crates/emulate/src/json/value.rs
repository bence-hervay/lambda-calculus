//! A JSON value, with the offset in the text where each part of it stands.

use std::fmt;

use super::number::Number;

/// A value and the offset in the text, in bytes, where it starts.
///
/// Two values are equal when they are the same JSON, wherever they stand:
/// equality compares what the values hold, objects member by member in
/// order, and not their offsets. Dropping, comparing and printing a value
/// use a stack of their own, never the host's, so a value nested as deep
/// as [`NestingLimit::UNLIMITED`](super::NestingLimit::UNLIMITED) allows is
/// as safe to drop as a shallow one.
pub struct Value {
    /// Where the value starts: its first byte in the text.
    pub offset: u64,
    /// What the value is.
    pub data: Data,
}

/// What a value is.
#[derive(Debug, Default)]
pub enum Data {
    /// `null`.
    #[default]
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number, as the text writes it.
    Number(Number),
    /// A string, its escapes resolved.
    String(String),
    /// An array.
    Array(Vec<Value>),
    /// An object.
    Object(Object),
}

/// The kinds of value, for saying what a value is not.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// [`Data::Null`].
    Null,
    /// [`Data::Bool`].
    Bool,
    /// [`Data::Number`].
    Number,
    /// [`Data::String`].
    String,
    /// [`Data::Array`].
    Array,
    /// [`Data::Object`].
    Object,
}

lambda_term::option::named_option! {
    Kind: "kind of value" {
        Null => "null",
        Bool => "boolean",
        Number => "number",
        String => "string",
        Array => "array",
        Object => "object",
    }
}

/// An object: its members in the order of the text, no two with the same
/// key.
#[derive(Debug, Default)]
pub struct Object {
    members: Vec<Member>,
}

/// A member of an object.
#[derive(Debug)]
pub struct Member {
    /// The key, its escapes resolved.
    pub key: String,
    /// Where the key starts: its opening quote.
    pub key_offset: u64,
    /// The value.
    pub value: Value,
}

impl Value {
    /// The kind of value.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        match self.data {
            Data::Null => Kind::Null,
            Data::Bool(_) => Kind::Bool,
            Data::Number(_) => Kind::Number,
            Data::String(_) => Kind::String,
            Data::Array(_) => Kind::Array,
            Data::Object(_) => Kind::Object,
        }
    }

    /// Whether the value is `null`.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self.data, Data::Null)
    }

    /// The boolean, if the value is one.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self.data {
            Data::Bool(value) => Some(value),
            _ => None,
        }
    }

    /// The number, if the value is one.
    #[must_use]
    pub const fn as_number(&self) -> Option<&Number> {
        match &self.data {
            Data::Number(number) => Some(number),
            _ => None,
        }
    }

    /// The string, if the value is one.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match &self.data {
            Data::String(string) => Some(string),
            _ => None,
        }
    }

    /// The elements, if the value is an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Value]> {
        match &self.data {
            Data::Array(values) => Some(values),
            _ => None,
        }
    }

    /// The object, if the value is one.
    #[must_use]
    pub const fn as_object(&self) -> Option<&Object> {
        match &self.data {
            Data::Object(object) => Some(object),
            _ => None,
        }
    }
}

impl Object {
    /// The object of `members`, whose keys the caller has checked are
    /// distinct.
    pub(super) const fn from_distinct(members: Vec<Member>) -> Self {
        Self { members }
    }

    /// The members, in the order of the text.
    #[must_use]
    pub fn members(&self) -> &[Member] {
        &self.members
    }

    /// The number of members.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether there are no members.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// The member with key `key`, if there is one. The search is linear:
    /// for a large object, go through [`members`](Self::members) once.
    #[must_use]
    pub fn member(&self, key: &str) -> Option<&Member> {
        self.members.iter().find(|member| member.key == key)
    }

    /// The value of the member with key `key`, if there is one.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.member(key).map(|member| &member.value)
    }

    /// Takes the members out, in order, leaving the object empty.
    pub fn take_members(&mut self) -> Vec<Member> {
        std::mem::take(&mut self.members)
    }
}

/// Moves the values that `data` holds onto `pending`, leaving it without
/// them.
fn take_children(data: &mut Data, pending: &mut Vec<Value>) {
    match data {
        Data::Array(values) => pending.append(values),
        Data::Object(object) => {
            pending.extend(object.members.drain(..).map(|member| member.value));
        }
        Data::Null | Data::Bool(_) | Data::Number(_) | Data::String(_) => {}
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        let mut pending = Vec::new();
        take_children(&mut self.data, &mut pending);
        // Each value popped has its children taken before it is dropped, so
        // its own drop finds none: the host's stack stays one frame deep.
        while let Some(mut value) = pending.pop() {
            take_children(&mut value.data, &mut pending);
        }
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        let mut pending = vec![(self, other)];
        while let Some((left, right)) = pending.pop() {
            match (&left.data, &right.data) {
                (Data::Null, Data::Null) => {}
                (Data::Bool(left), Data::Bool(right)) if left == right => {}
                (Data::Number(left), Data::Number(right)) if left == right => {}
                (Data::String(left), Data::String(right)) if left == right => {}
                (Data::Array(left), Data::Array(right)) if left.len() == right.len() => {
                    pending.extend(left.iter().zip(right));
                }
                (Data::Object(left), Data::Object(right)) if left.len() == right.len() => {
                    for (left, right) in left.members.iter().zip(&right.members) {
                        if left.key != right.key {
                            return false;
                        }
                        pending.push((&left.value, &right.value));
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl Eq for Value {}

impl fmt::Debug for Value {
    /// The value as compact JSON, after the offset where it starts.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "@{} ", self.offset)?;
        self.write(formatter)
    }
}

impl fmt::Display for Value {
    /// The value as compact JSON.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(formatter)
    }
}
