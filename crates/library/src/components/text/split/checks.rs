//! The splitters and texts the component is checked on: the orders of
//! the steps, and texts that take every case of the patterns and
//! characters of every class and length.

use super::{SplitStep, split_term};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::{Splitter, Text};

/// A splitter and a text, the arguments the component is checked on.
pub(super) type Arguments = (Specified<Splitter>, Specified<Text>);

/// The steps of the splitters: none, each alone, Digits and GPT-2's
/// pattern in either order, and Digits before Llama 3's pattern.
pub(super) const STEPS: [&[SplitStep]; 7] = [
    &[],
    &[SplitStep::Digits],
    &[SplitStep::Gpt2],
    &[SplitStep::Llama3],
    &[SplitStep::Digits, SplitStep::Gpt2],
    &[SplitStep::Gpt2, SplitStep::Digits],
    &[SplitStep::Digits, SplitStep::Llama3],
];

/// Texts that take every case of the patterns: contractions in either
/// case and apostrophes that make none, a space before letters, numbers
/// and anything else, numbers in threes, white space before something, at
/// the end and up to a line break, a single character of white space other
/// than a space, digits that are numbers and digits that are not, and
/// characters of one to four bytes.
pub(super) const TEXTS: [&str; 21] = [
    "",
    "a",
    "It's 2025:  done",
    "it's 'sam ''s 'S",
    "they'll we've I'm you'd 're'd",
    "a  b",
    "\n\nx",
    "  ",
    "end \n",
    " \t\n x",
    "x\u{a0}\u{a0}y \u{3000}z",
    "½ Ⅻ ٣7\u{11de0}x9",
    "中文 λx.é",
    "😀 !!' ?'",
    "$12.5k, 3rd",
    "\u{85}\u{2028}a\u{200b}b",
    "' '' 'll'",
    "tab\there\r\nnext",
    "IT'S 'REally x'VEy it'ſ 'Łx",
    " 2024 12345 3rd",
    ".\n\nabc  \r\n  y\t.b",
];

/// Every splitter with every text.
pub(super) fn texts(library: &mut Library) -> Supply<Arguments> {
    let mut supply = Vec::new();
    for steps in STEPS {
        let splitter = split_term(steps, library.store_mut(), DEFAULT_NODE_LIMIT)
            .expect("a splitter is far below the limit");
        for text in TEXTS {
            supply.push((splitter.clone(), Specified::value(text.to_owned(), library.store_mut())));
        }
    }
    Ok(supply)
}
