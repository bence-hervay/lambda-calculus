//! Pairs: two values side by side.

#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, unary};
use crate::typed::{Function, Function2, Pair};

component_group! {
    /// Building pairs and taking them apart.
    pub struct Pairs {
        family: "data",
        group: "pair",
        names: Naming::Prelude,
        definitions: include_str!("definitions.lam"),
    }

    /// The pair of two values.
    pair<A, B> = "pair": Function2<A, B, Pair<A, B>> => binary(
        |first: A::Value, second: B::Value| (first, second),
    );

    /// The first component of a pair.
    first<A, B> = "first": Function<Pair<A, B>, A> => unary(
        |pair: (A::Value, B::Value)| pair.0,
    );

    /// The second component of a pair.
    second<A, B> = "second": Function<Pair<A, B>, B> => unary(
        |pair: (A::Value, B::Value)| pair.1,
    );

    /// The pair with its components exchanged.
    swap<A, B> = "swap": Function<Pair<A, B>, Pair<B, A>> => unary(
        |pair: (A::Value, B::Value)| (pair.1, pair.0),
    );
}
