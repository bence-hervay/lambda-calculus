//! What a run does with the steps of each kind.

use std::fmt;
use std::str::FromStr;

use super::step::Step;

/// What a run does with a step that has a term. A step without one runs
/// natively whatever its policy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Policy {
    /// Natively, never reduced.
    Native,
    /// Natively, and one step in `one_in`, drawn, also reduced and
    /// compared: the policy for a kind that has agreed long enough.
    Sample {
        /// One step in how many is reduced; at least one.
        one_in: u32,
    },
    /// Reduced, and compared with the native result: the policy to start
    /// a kind with.
    Compare,
    /// Reduced, and nothing computed natively: the model in lambda
    /// calculus alone.
    Lambda,
}

/// Writes what [`FromStr`] reads: `native`, `sample:N`, `compare` or
/// `lambda`.
impl fmt::Display for Policy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native => write!(formatter, "native"),
            Self::Sample { one_in } => write!(formatter, "sample:{one_in}"),
            Self::Compare => write!(formatter, "compare"),
            Self::Lambda => write!(formatter, "lambda"),
        }
    }
}

/// A name that is no [`Policy`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownPolicy {
    /// What was given.
    pub given: String,
}

impl fmt::Display for UnknownPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "`{}` is no policy: native, sample:N with N at least one, compare or lambda",
            self.given
        )
    }
}

impl std::error::Error for UnknownPolicy {}

/// Reads what [`Display`](fmt::Display) writes.
impl FromStr for Policy {
    type Err = UnknownPolicy;

    fn from_str(text: &str) -> Result<Self, UnknownPolicy> {
        match text {
            "native" => Ok(Self::Native),
            "compare" => Ok(Self::Compare),
            "lambda" => Ok(Self::Lambda),
            _ => text
                .strip_prefix("sample:")
                .and_then(|one_in| one_in.parse().ok())
                .filter(|&one_in| one_in > 0)
                .map(|one_in| Self::Sample { one_in })
                .ok_or_else(|| UnknownPolicy { given: text.to_owned() }),
        }
    }
}

/// A policy for every kind of step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Policies {
    by_step: [Policy; Step::ALL.len()],
}

impl Policies {
    /// `policy` for every kind.
    #[must_use]
    pub const fn uniform(policy: Policy) -> Self {
        Self { by_step: [policy; Step::ALL.len()] }
    }

    /// The same, with `policy` for the steps of kind `step`.
    #[must_use]
    pub const fn with(mut self, step: Step, policy: Policy) -> Self {
        self.by_step[step.index()] = policy;
        self
    }

    /// The policy for the steps of kind `step`.
    #[must_use]
    pub const fn get(&self, step: Step) -> Policy {
        self.by_step[step.index()]
    }
}

impl Default for Policies {
    /// [`Policy::Compare`] for every kind: where every new kind starts.
    fn default() -> Self {
        Self::uniform(Policy::Compare)
    }
}
