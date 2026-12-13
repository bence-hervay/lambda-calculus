//! A strict reader of JSON (RFC 8259), for the files models are released
//! with: a safetensors header, `config.json`, `tokenizer.json`.
//!
//! The files are untrusted, so the reader takes nothing on faith:
//!
//! | rule                     | what happens                                        |
//! |--------------------------|-----------------------------------------------------|
//! | grammar                  | RFC 8259 exactly: no comments, trailing commas, `NaN`, single quotes, leading `+` or zeros |
//! | encoding                 | UTF-8 without a byte order mark                     |
//! | strings                  | control characters must be escaped; an escape of half a surrogate pair is an error |
//! | numbers                  | kept as their text; converted exactly ([`Number`])  |
//! | objects                  | a key twice in one object is an error               |
//! | length                   | checked against [`LengthLimit`] before anything is read |
//! | nesting                  | checked against [`NestingLimit`]; the reader's stack is its own, never the host's |
//!
//! Every error says at which byte of the text it is ([`JsonError`]).
//! Every value keeps the offset where it starts, so a reader built on top
//! can say where a field it rejects stands.

mod error;
mod limit;
mod number;
mod parser;
mod value;
mod write;

#[cfg(test)]
mod tests;

pub use error::{Expected, JsonError, JsonErrorKind, Literal, NumberPart};
pub use limit::{LengthLimit, NestingLimit, ParseOptions};
pub use number::Number;
pub use parser::{parse, parse_with};
pub use value::{Data, Kind, Member, Object, Value};
pub use write::write_string;
