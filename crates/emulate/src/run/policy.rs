//! A policy by component name: what each component is computed by.

use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;

use lambda_library::evaluation::{ComponentIdentity, Policy, Stage};

/// What the applications of one component are computed by.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Rule {
    /// Every application at this stage.
    Stage(Stage),
    /// One application in `every` reduced and compared, the first of each
    /// run of that many, and the rest computed natively.
    Sample {
        /// How many applications one compared stands for.
        every: NonZeroU64,
    },
}

impl fmt::Display for Rule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stage(stage) => stage.fmt(formatter),
            Self::Sample { every } => write!(formatter, "sample:{every}"),
        }
    }
}

/// A rule that is neither a stage nor `sample:N` for a positive `N`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownRule {
    /// The text.
    pub text: String,
}

impl fmt::Display for UnknownRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stages: Vec<&str> = Stage::ALL.iter().map(|stage| stage.name()).collect();
        write!(
            formatter,
            "`{}` is not a rule: one of {} or sample:N for N from 1",
            self.text,
            stages.join(", ")
        )
    }
}

impl std::error::Error for UnknownRule {}

impl FromStr for Rule {
    type Err = UnknownRule;

    fn from_str(text: &str) -> Result<Self, UnknownRule> {
        let unknown = || UnknownRule { text: text.to_owned() };
        if let Some(every) = text.strip_prefix("sample:") {
            let every = every.parse().map_err(|_| unknown())?;
            return Ok(Self::Sample { every });
        }
        text.parse().map(Self::Stage).map_err(|_| unknown())
    }
}

/// A rule for every component named, and one for the rest.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ComponentPolicy {
    rest: Rule,
    rules: HashMap<String, Rule>,
    /// The applications of each sampled component so far.
    applications: HashMap<&'static str, u64>,
}

impl ComponentPolicy {
    /// `rest` for every component.
    #[must_use]
    pub fn new(rest: Rule) -> Self {
        Self { rest, rules: HashMap::new(), applications: HashMap::new() }
    }

    /// The same, with `rule` for the component named `name`.
    #[must_use]
    pub fn with(mut self, name: impl Into<String>, rule: Rule) -> Self {
        self.rules.insert(name.into(), rule);
        self
    }

    /// The rule of the component named `name`.
    #[must_use]
    pub fn rule(&self, name: &str) -> Rule {
        self.rules.get(name).copied().unwrap_or(self.rest)
    }
}

impl Policy for ComponentPolicy {
    fn stage(&mut self, component: &ComponentIdentity) -> Stage {
        match self.rule(component.name) {
            Rule::Stage(stage) => stage,
            Rule::Sample { every } => {
                let count = self.applications.entry(component.name).or_insert(0);
                let stage = if (*count).is_multiple_of(every.get()) {
                    Stage::Compare
                } else {
                    Stage::Native
                };
                *count += 1;
                stage
            }
        }
    }
}

/// A policy that is not `rest` or `rest,name=rule,…`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownPolicy {
    /// The text.
    pub text: String,
    /// What is wrong with it.
    pub reason: String,
}

impl fmt::Display for UnknownPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "`{}` is not a policy: {}", self.text, self.reason)
    }
}

impl std::error::Error for UnknownPolicy {}

/// `rest,name=rule,…`: the rule for the rest, then a rule for each
/// component named, as `native,accumulator_dot=compare`.
impl FromStr for ComponentPolicy {
    type Err = UnknownPolicy;

    fn from_str(text: &str) -> Result<Self, UnknownPolicy> {
        let fail = |reason: String| UnknownPolicy { text: text.to_owned(), reason };
        let mut parts = text.split(',');
        let rest = parts.next().unwrap_or_default();
        let mut policy =
            Self::new(rest.parse().map_err(|error: UnknownRule| fail(error.to_string()))?);
        for part in parts {
            let (name, rule) =
                part.split_once('=').ok_or_else(|| fail(format!("`{part}` is not name=rule")))?;
            let rule = rule.parse().map_err(|error: UnknownRule| fail(error.to_string()))?;
            policy = policy.with(name, rule);
        }
        Ok(policy)
    }
}
