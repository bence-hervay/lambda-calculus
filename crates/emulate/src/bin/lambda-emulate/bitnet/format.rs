//! The formats a pass runs in.

use lambda_term::option::named_option;

/// A format the pass runs in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Binary64,
    Binary32,
}

named_option! {
    Format: "format" {
        Binary64 => "binary64",
        Binary32 => "binary32",
    }
}
