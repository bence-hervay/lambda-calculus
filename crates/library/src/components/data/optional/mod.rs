//! Optional values: nothing, or just a value.

#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, unary};
use crate::typed::{Boolean, Function, Function2, NativeFunction, Optional};

component_group! {
    /// Building optional values and taking them apart.
    pub struct Optionals {
        family: "data",
        group: "optional",
        names: Naming::Prelude,
        definitions: include_str!("definitions.lam"),
    }

    /// The optional without a value: `λn s. n`.
    none<A> = "none": Optional<A> => None;

    /// The optional that holds a value.
    some<A> = "some": Function<A, Optional<A>> => unary(Some);

    /// Whether the optional holds a value.
    is_some<A> = "is_some": Function<Optional<A>, Boolean> => unary(
        |optional: Option<A::Value>| optional.is_some(),
    );

    /// The value the optional holds, or the given default if it holds none.
    unwrap_or<A> = "unwrap_or": Function2<Optional<A>, A, A> => binary(
        |optional: Option<A::Value>, default: A::Value| optional.unwrap_or(default),
    );

    /// The optional with a function applied to the value it holds, if any.
    map<A, B> = "map_optional": Function2<Function<A, B>, Optional<A>, Optional<B>> => binary(
        |function: NativeFunction<A, B>, optional: Option<A::Value>| {
            optional.map(|value| function(value)).transpose()
        },
    );
}
