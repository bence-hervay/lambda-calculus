//! The tests of the split: a plain backtracking matcher that the scanner
//! of each pattern is held to, cases worked out by hand, and properties
//! over random text.

mod cases;
mod matcher;
mod properties;
mod special;
mod term;

use super::{SplitStep, split};

/// The pieces of `text` after `steps`, as text.
fn pieces<'text>(steps: &[SplitStep], text: &'text str) -> Vec<&'text str> {
    split(steps, text).into_iter().map(|piece| &text[piece]).collect()
}
