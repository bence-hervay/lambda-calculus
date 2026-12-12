//! Building the terms of workloads.
//!
//! Workloads are written in the named notation over a small vocabulary of
//! definitions, so that what is being measured can be read: `fib (add eight
//! (mul ten one))` rather than a page of constructor calls.

mod builder;
mod numeral;
mod prelude;
mod transplant;

pub use self::builder::{Builder, Definition};
pub use self::numeral::church_numeral;
pub use self::prelude::PRELUDE;
pub use self::transplant::transplant;
