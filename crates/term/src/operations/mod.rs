//! Operations that rebuild terms: shifting free variables and instantiating a
//! bound variable. Together they are everything beta-reduction needs.

mod instantiate;
mod rewrite;
mod shift;

pub use self::instantiate::{Instantiation, Instantiator};
pub use self::shift::{ShiftError, Shifter};
