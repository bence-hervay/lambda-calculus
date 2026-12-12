//! A law of either kind, and the kinds.

use std::ops::RangeInclusive;

use lambda_reduce::{Fuel, MachineOptions};
use lambda_term::option::named_option;

use super::{Growth, LawFailure, Pattern, SharingPair, Unit};
use crate::library::Library;

/// What a [`Law`] claims, and so how long it is meant to hold.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LawKind {
    /// A law of [growth](Growth): the shape of a cost, which holds whatever
    /// the machine does inside.
    Growth,
    /// A [sharing pair](SharingPair): work the machine repeats today, meant
    /// to fail on the day it learns to share it.
    Sharing,
}

named_option! {
    LawKind: "kind of law" {
        Growth => "growth",
        Sharing => "sharing",
    }
}

/// A law that a group states about the costs of its components.
///
/// The closed forms are not among them: they are measured from the laws of
/// growth, not stated.
#[derive(Clone, Debug)]
pub enum Law {
    /// How a cost grows with the size of the input.
    Growth(Growth),
    /// How much more a form against a rule of writing costs.
    Sharing(SharingPair),
}

impl Law {
    /// The kind of the law.
    #[must_use]
    pub const fn kind(&self) -> LawKind {
        match self {
            Self::Growth(_) => LawKind::Growth,
            Self::Sharing(_) => LawKind::Sharing,
        }
    }

    /// The name of a law of growth, the rule of a sharing pair.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Growth(growth) => &growth.name,
            Self::Sharing(pair) => &pair.rule,
        }
    }

    /// What the law counts.
    #[must_use]
    pub const fn unit(&self) -> Unit {
        match self {
            Self::Growth(growth) => growth.unit,
            Self::Sharing(pair) => pair.unit,
        }
    }

    /// The machine the law is measured on.
    #[must_use]
    pub const fn machine(&self) -> MachineOptions {
        match self {
            Self::Growth(growth) => growth.machine,
            Self::Sharing(pair) => pair.machine,
        }
    }

    /// The patterns of the inputs the law is measured on: the one input of
    /// a sharing pair.
    #[must_use]
    pub fn patterns(&self) -> &[Pattern] {
        match self {
            Self::Growth(growth) => &growth.patterns,
            Self::Sharing(pair) => std::slice::from_ref(&pair.input.pattern),
        }
    }

    /// The sizes of the inputs the law is measured on: the one size of a
    /// sharing pair.
    #[must_use]
    pub fn sizes(&self) -> RangeInclusive<u64> {
        match self {
            Self::Growth(growth) => growth.sizes.clone(),
            Self::Sharing(pair) => pair.input.size..=pair.input.size,
        }
    }

    /// What the law claims, in words: the [shape](super::Shape) of a law
    /// of growth, the gap of a sharing pair.
    ///
    /// ```
    /// use lambda_library::StandardLibrary;
    /// use lambda_library::cost::law::LawKind;
    ///
    /// let StandardLibrary { components, .. } = StandardLibrary::new();
    /// let laws = components.laws();
    /// let pair = laws.iter().find(|listed| listed.law.kind() == LawKind::Sharing).unwrap();
    /// assert!(pair.law.statement().starts_with("the form against the rule takes at least "));
    /// ```
    #[must_use]
    pub fn statement(&self) -> String {
        match self {
            Self::Growth(growth) => growth.shape.to_string(),
            Self::Sharing(pair) => format!(
                "the form against the rule takes at least {}% of the {} of the form that \
                 follows it",
                pair.at_least_percent, pair.unit
            ),
        }
    }

    /// The law of growth, if it is one.
    #[must_use]
    pub const fn growth(&self) -> Option<&Growth> {
        match self {
            Self::Growth(growth) => Some(growth),
            Self::Sharing(_) => None,
        }
    }

    /// Measures the law in `library` on its own machine and checks it.
    ///
    /// # Errors
    ///
    /// Fails as [`Growth::check`] and [`SharingPair::check`] do.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<(), LawFailure> {
        match self {
            Self::Growth(growth) => growth.check(library, fuel),
            Self::Sharing(pair) => pair.check(library, fuel).map(drop),
        }
    }
}

impl From<Growth> for Law {
    fn from(growth: Growth) -> Self {
        Self::Growth(growth)
    }
}

impl From<SharingPair> for Law {
    fn from(pair: SharingPair) -> Self {
        Self::Sharing(pair)
    }
}
