//! Reports: what a command has found out, as aligned text or as JSON.
//!
//! A command that reports numbers builds a [`Record`] (one thing, several
//! facts) or a [`Table`] (several things, the same facts of each) and
//! writes it in the form the user asked for. Both forms come from the same
//! values under the same keys, so they cannot drift apart:
//!
//! ```text
//! tree nodes   7        {
//! graph nodes  5          "tree_nodes": 7,
//! height       4          "graph_nodes": 5,
//!                         "height": 4
//!                       }
//! ```
//!
//! A key is written in lower case with underscores. JSON uses it as it is;
//! text shows it with spaces.

pub mod json;
mod record;
mod table;
mod value;

pub use self::json::JsonWriter;
pub use self::record::Record;
pub use self::table::Table;
pub use self::value::Value;

/// A key as text shows it: with spaces for its underscores.
fn label(key: &str) -> String {
    key.replace('_', " ")
}
