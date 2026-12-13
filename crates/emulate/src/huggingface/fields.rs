//! Reading the fields of a JSON object one by one, so that a field the
//! reader never asked for is an error rather than ignored.

use super::field_error::{FieldError, FieldErrorKind};
use crate::json::{Kind, Object, Value};

/// The longest a value is quoted in an error.
const QUOTE_LENGTH: usize = 80;

/// An object whose fields are being read, which remembers the ones read.
pub(super) struct Fields<'a> {
    object: &'a Object,
    /// Where the object stands, as a path from the top of the file.
    path: String,
    offset: u64,
    read: Vec<bool>,
}

/// The path of `key` inside the object at `path`.
pub(super) fn join(path: &str, key: &str) -> String {
    if path.is_empty() { key.to_owned() } else { format!("{path}.{key}") }
}

/// The error of the value at `path`, `value`, being of the wrong kind.
pub(super) fn wrong_kind(path: &str, value: &Value, expected: Kind) -> FieldError {
    FieldError {
        offset: value.offset,
        field: path.to_owned(),
        kind: FieldErrorKind::WrongKind { expected, found: value.kind() },
    }
}

/// The error of the value at `path`, `value`, being one the reader does
/// not take.
pub(super) fn unsupported(path: &str, value: &Value, supported: &'static str) -> FieldError {
    let mut found = value.to_string();
    if found.len() > QUOTE_LENGTH {
        let mut end = QUOTE_LENGTH;
        while !found.is_char_boundary(end) {
            end -= 1;
        }
        found.truncate(end);
        found.push('…');
    }
    FieldError {
        offset: value.offset,
        field: path.to_owned(),
        kind: FieldErrorKind::Unsupported { found, supported },
    }
}

/// The error of the number at `path`, `value`, not fitting `wanted`.
pub(super) fn out_of_range(path: &str, value: &Value, wanted: &'static str) -> FieldError {
    FieldError {
        offset: value.offset,
        field: path.to_owned(),
        kind: FieldErrorKind::OutOfRange { wanted },
    }
}

/// The count `value` at `path` stands for: a whole number from 0 to
/// `usize::MAX`.
pub(super) fn count(path: &str, value: &Value) -> Result<usize, FieldError> {
    let number = value.as_number().ok_or_else(|| wrong_kind(path, value, Kind::Number))?;
    number
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| out_of_range(path, value, "a whole number of things"))
}

/// The `f32` nearest the number `value` at `path`, which must be finite.
pub(super) fn float(path: &str, value: &Value) -> Result<f32, FieldError> {
    let number = value.as_number().ok_or_else(|| wrong_kind(path, value, Kind::Number))?;
    number.as_f32().ok_or_else(|| out_of_range(path, value, "a finite 32-bit float"))
}

/// The string `value` at `path`.
pub(super) fn string<'a>(path: &str, value: &'a Value) -> Result<&'a str, FieldError> {
    value.as_str().ok_or_else(|| wrong_kind(path, value, Kind::String))
}

/// The boolean `value` at `path`.
pub(super) fn boolean(path: &str, value: &Value) -> Result<bool, FieldError> {
    value.as_bool().ok_or_else(|| wrong_kind(path, value, Kind::Bool))
}

impl<'a> Fields<'a> {
    /// The fields of `value`, which stands at `path` and must be an
    /// object.
    pub(super) fn new(path: &str, value: &'a Value) -> Result<Self, FieldError> {
        let object = value.as_object().ok_or_else(|| wrong_kind(path, value, Kind::Object))?;
        Ok(Self {
            object,
            path: path.to_owned(),
            offset: value.offset,
            read: vec![false; object.len()],
        })
    }

    /// The path of field `key`.
    pub(super) fn path(&self, key: &str) -> String {
        join(&self.path, key)
    }

    /// The value of field `key`, if there is one, marked as read.
    pub(super) fn optional(&mut self, key: &str) -> Option<&'a Value> {
        let position = self.object.members().iter().position(|member| member.key == key)?;
        self.read[position] = true;
        Some(&self.object.members()[position].value)
    }

    /// The value of field `key`, if there is one and it is not `null`.
    pub(super) fn present(&mut self, key: &str) -> Option<&'a Value> {
        self.optional(key).filter(|value| !value.is_null())
    }

    /// The value of field `key`, which must be there.
    pub(super) fn required(&mut self, key: &str) -> Result<&'a Value, FieldError> {
        self.optional(key).ok_or_else(|| FieldError {
            offset: self.offset,
            field: self.path(key),
            kind: FieldErrorKind::Missing,
        })
    }

    /// Field `key`, a count.
    pub(super) fn count(&mut self, key: &str) -> Result<usize, FieldError> {
        let value = self.required(key)?;
        count(&self.path(key), value)
    }

    /// Field `key`, a finite float.
    pub(super) fn float(&mut self, key: &str) -> Result<f32, FieldError> {
        let value = self.required(key)?;
        float(&self.path(key), value)
    }

    /// Field `key`, a string.
    pub(super) fn string(&mut self, key: &str) -> Result<&'a str, FieldError> {
        let value = self.required(key)?;
        string(&self.path(key), value)
    }

    /// Field `key`, a boolean.
    pub(super) fn boolean(&mut self, key: &str) -> Result<bool, FieldError> {
        let value = self.required(key)?;
        boolean(&self.path(key), value)
    }

    /// Field `key`, a boolean, or `default` if it is absent.
    pub(super) fn boolean_or(&mut self, key: &str, default: bool) -> Result<bool, FieldError> {
        match self.optional(key) {
            Some(value) => boolean(&self.path(key), value),
            None => Ok(default),
        }
    }

    /// Checks that field `key`, if there, is `null` or absent: the reader
    /// takes nothing else.
    pub(super) fn null(&mut self, key: &str) -> Result<(), FieldError> {
        match self.present(key) {
            Some(value) => Err(unsupported(&self.path(key), value, "null")),
            None => Ok(()),
        }
    }

    /// Marks field `key` as read without using it: a field that says
    /// nothing about what the file computes.
    pub(super) fn ignore(&mut self, key: &str) {
        let _ = self.optional(key);
    }

    /// Checks that every field was read.
    pub(super) fn finish(self) -> Result<(), FieldError> {
        match self.read.iter().position(|&read| !read) {
            Some(position) => {
                let member = &self.object.members()[position];
                Err(FieldError {
                    offset: member.key_offset,
                    field: join(&self.path, &member.key),
                    kind: FieldErrorKind::Unknown,
                })
            }
            None => Ok(()),
        }
    }
}
