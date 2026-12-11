//! Third-party suites, embedded in the crate and read as a stream.
//!
//! A suite can be far larger than anything written by hand, so nothing here
//! decodes it up front: a suite is an iterator that reads one case at a
//! time, and a case becomes terms only when it is
//! [decoded](crate::Case::decode) into a store.
//!
//! | module                     | contents                                         |
//! |----------------------------|--------------------------------------------------|
//! | [`pairs`]                  | the reader for lines of term / normal-form pairs |
//! | [`strong_reduction_tests`] | Marvin Borner's suite of 1,197 such pairs        |

pub mod pairs;
pub mod strong_reduction_tests;
