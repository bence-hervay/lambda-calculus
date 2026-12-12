//! Names for the stepper's strategies.
//!
//! TEMPORARY: `lambda_reduce::Strategy` does not carry names yet. This
//! file is the one place that gives it some, and it goes away, with
//! [`StrategyName`] replaced by `Strategy` itself wherever it is used, once
//! `Strategy` has `NAMES`, `name()`, `Display` and `FromStr` of its own.

use lambda_reduce::Strategy;
use lambda_term::option::named_option;

/// A [`Strategy`] under the name the command line knows it by.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StrategyName {
    /// [`Strategy::NormalOrder`].
    NormalOrder,
    /// [`Strategy::ApplicativeOrder`].
    ApplicativeOrder,
    /// [`Strategy::CallByName`].
    CallByName,
    /// [`Strategy::CallByValue`].
    CallByValue,
}

named_option! {
    StrategyName: "strategy" {
        NormalOrder => "normal-order",
        ApplicativeOrder => "applicative-order",
        CallByName => "call-by-name",
        CallByValue => "call-by-value",
    }
}

impl From<StrategyName> for Strategy {
    fn from(name: StrategyName) -> Self {
        match name {
            StrategyName::NormalOrder => Self::NormalOrder,
            StrategyName::ApplicativeOrder => Self::ApplicativeOrder,
            StrategyName::CallByName => Self::CallByName,
            StrategyName::CallByValue => Self::CallByValue,
        }
    }
}

impl From<Strategy> for StrategyName {
    fn from(strategy: Strategy) -> Self {
        match strategy {
            Strategy::NormalOrder => Self::NormalOrder,
            Strategy::ApplicativeOrder => Self::ApplicativeOrder,
            Strategy::CallByName => Self::CallByName,
            Strategy::CallByValue => Self::CallByValue,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_strategy_has_exactly_one_name() {
        let named: Vec<Strategy> = StrategyName::ALL.into_iter().map(Strategy::from).collect();
        assert_eq!(named, Strategy::ALL);
        for strategy in Strategy::ALL {
            assert_eq!(Strategy::from(StrategyName::from(strategy)), strategy);
        }
        assert_eq!(
            StrategyName::NAMES,
            ["normal-order", "applicative-order", "call-by-name", "call-by-value"]
        );
    }
}
