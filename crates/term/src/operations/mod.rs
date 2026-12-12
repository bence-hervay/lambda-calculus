//! Operations that rebuild terms: shifting free variables and instantiating a
//! bound variable. Together they are everything beta-reduction needs.
//!
//! An operation is a struct that keeps its scratch space between calls; the
//! maps among it are [`ScratchMap`]s, which other crates' workers use too.

mod instantiate;
mod rewrite;
mod scratch;
mod shift;

pub use self::instantiate::{IndexOverflow, Instantiation, Instantiator};
pub use self::scratch::ScratchMap;
pub use self::shift::{ShiftError, Shifter};
