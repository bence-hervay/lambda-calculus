//! Third-party data, embedded in the crate and read as a stream: suites of
//! terms, the Unicode data tokenizers cut text by, and a font.
//!
//! A suite can be far larger than anything written by hand, so nothing here
//! decodes it up front: a suite is an iterator that reads one case at a
//! time, and a case becomes terms only when it is
//! [decoded](crate::Case::decode) into a store. The files of the Unicode
//! Character Database are read the same way, one line at a time.
//!
//! | module                     | contents                                         |
//! |----------------------------|--------------------------------------------------|
//! | [`pairs`]                  | the reader for lines of term / normal-form pairs |
//! | [`strong_reduction_tests`] | Marvin Borner's suite of 1,197 such pairs        |
//! | [`unicode`]                | general categories and properties of code points |
//! | [`fonts`]                  | the bitmaps of characters: unscii-8              |

pub mod fonts;
pub mod pairs;
pub mod strong_reduction_tests;
pub mod unicode;
