//! How long something took, written as every command writes it.

use std::fmt::{self, Display, Formatter};
use std::time::Duration;

/// A duration written in seconds to a tenth, as `1.3 s`.
#[derive(Clone, Copy, Debug)]
pub struct Seconds(pub Duration);

/// `duration`, to be written in seconds.
pub fn seconds(duration: Duration) -> Seconds {
    Seconds(duration)
}

impl Display for Seconds {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:.1} s", self.0.as_secs_f64())
    }
}
