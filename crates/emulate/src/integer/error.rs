//! What can stop the native integer pass.

use std::fmt;

use crate::model::TokenId;

/// A quantity of the integer pass, for errors and for magnitudes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Quantity {
    /// The residual stream.
    Residual,
    /// The root of a residual's sum of squares, in a normalisation.
    Root,
    /// A normalised vector.
    Normalised,
    /// A query.
    Query,
    /// A key.
    Key,
    /// A value.
    Value,
    /// A score: a query's dot product with a key.
    Score,
    /// A score's distance below its row's greatest, the table's input.
    Exponent,
    /// What a head receives.
    Attended,
    /// The gate of a feed-forward layer.
    Gate,
    /// The up projection of a feed-forward layer.
    Up,
    /// The gated unit.
    Hidden,
    /// A token's score.
    Logit,
}

lambda_term::option::named_option! {
    Quantity: "quantity" {
        Residual => "residual",
        Root => "root",
        Normalised => "normalised",
        Query => "query",
        Key => "key",
        Value => "value",
        Score => "score",
        Exponent => "exponent",
        Attended => "attended",
        Gate => "gate",
        Up => "up",
        Hidden => "hidden",
        Logit => "logit",
    }
}

/// Why a position could not be computed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IntegerError {
    /// The token is past the end of the vocabulary.
    TokenOutOfRange {
        /// The token.
        token: TokenId,
        /// The tokens of the vocabulary.
        vocabulary: usize,
    },
    /// Every position of the context has been computed.
    ContextFull {
        /// The positions of the context.
        context: usize,
    },
    /// A quantity does not fit the native pass's `i64`; the definition
    /// has no bound, but this implementation of it has.
    TooLarge {
        /// Which.
        quantity: Quantity,
    },
}

impl fmt::Display for IntegerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TokenOutOfRange { token, vocabulary } => {
                write!(formatter, "token {token} is past the {vocabulary} tokens of the model")
            }
            Self::ContextFull { context } => {
                write!(formatter, "all {context} positions of the context are taken")
            }
            Self::TooLarge { quantity } => {
                write!(formatter, "a {quantity} does not fit the 64 bits of the native pass")
            }
        }
    }
}

impl std::error::Error for IntegerError {}
