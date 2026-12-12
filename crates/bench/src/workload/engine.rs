//! The engines a workload can be run on.

use std::fmt;

/// What reduces the term of a workload.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Engine {
    /// The call-by-need machine, [`lambda_reduce::machine`], to full normal
    /// form.
    Machine,
    /// The stepper, [`lambda_reduce::stepper`], contracting the leftmost
    /// outermost redex until none is left.
    NormalOrder,
}

impl Engine {
    /// Every engine.
    pub const ALL: [Self; 2] = [Self::Machine, Self::NormalOrder];

    /// A stable, machine-readable name: lower-case words joined by hyphens.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Machine => "machine",
            Self::NormalOrder => "normal-order",
        }
    }
}

impl fmt::Display for Engine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_names_are_distinct() {
        for (position, engine) in Engine::ALL.iter().enumerate() {
            match engine {
                // A new variant that is missing from `ALL` breaks this match.
                Engine::Machine | Engine::NormalOrder => {}
            }
            assert_eq!(engine.to_string(), engine.name());
            for other in &Engine::ALL[position + 1..] {
                assert_ne!(engine.name(), other.name());
            }
        }
    }
}
