//! What every group of components has in common, and the table notation
//! that declares one.

#[cfg(test)]
mod tests;

use lambda_reduce::Fuel;
use lambda_term::TermId;

use crate::library::{DefinitionFile, Library, LoadError};
use crate::reference::Disagreement;
use crate::typed::Signature;

/// A group of components: one definition file, and for each of its
/// definitions a type and a reference.
pub trait ComponentGroup: Sized {
    /// The name of the group, which is also the name of its directory.
    const NAME: &'static str;

    /// The definitions of the group's components.
    const DEFINITIONS: DefinitionFile<'static>;

    /// Adds the group's definitions to `library` and returns the handles of
    /// its components.
    ///
    /// The groups build on each other; [`Components::load`] loads them in
    /// the right order.
    ///
    /// # Errors
    ///
    /// Fails if the library already defines one of the group's names, for
    /// example because the group was loaded before, or lacks a definition
    /// the group builds on.
    ///
    /// # Panics
    ///
    /// Panics if the group's table names a definition that its file does
    /// not contain. Both are part of the program, so this is a mistake in
    /// the program and nothing a caller can cause.
    ///
    /// [`Components::load`]: super::Components::load
    fn load(library: &mut Library) -> Result<Self, LoadError>;

    /// Every component of the group with its type, in the order of the
    /// definition file.
    fn listing(&self) -> Vec<Listed>;

    /// Compares every component with its reference on the sample values of
    /// its argument types ([`Checkable`](crate::reference::Checkable)).
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Checked>, Disagreement>;
}

/// A component as a catalogue sees it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Listed {
    /// The name of the definition.
    pub name: &'static str,
    /// The type of the component. A component that works at every type has
    /// [`Signature::Parameter`]s in it.
    pub signature: Signature,
    /// The component's term.
    pub term: TermId,
}

/// The outcome of checking one component against its reference.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Checked {
    /// The name of the definition.
    pub name: &'static str,
    /// The number of evaluations that were compared with the reference.
    pub evaluations: usize,
}

/// The name of a type parameter as a character: `'A'` for `A`.
#[must_use]
pub(crate) const fn parameter_name(identifier: &str) -> char {
    identifier.as_bytes()[0] as char
}

/// Declares a group of components as a table: for each one the name of the
/// accessor, the name of the definition, its type and its reference.
///
/// ```text
/// component_group! {
///     /// Documentation of the group.
///     pub struct Booleans: "boolean" from "definitions.lam";
///
///     /// Documentation of the component.
///     not = "not": Function<Boolean, Boolean> => unary(|p: bool| !p);
///     /// A component that works at every type names its type parameters.
///     conditional<A> = "if": Function3<Boolean, A, A, A> => ternary(…);
/// }
/// ```
///
/// From the table the macro generates the struct of handles, an accessor
/// per component that returns its [`Specified`](crate::reference::Specified)
/// term, and the [`ComponentGroup`] implementation. There is no way to
/// declare a component without a type and a reference, and the tests of
/// [`components`](super) check that the table and the definition file list
/// the same names.
macro_rules! component_group {
    (
        $(#[$group_attribute:meta])*
        pub struct $Group:ident: $group_name:literal from $file:literal;

        $(
            $(#[$attribute:meta])*
            $accessor:ident $(<$($parameter:ident),+>)? = $definition:literal:
                $signature:ty => $reference:expr;
        )+
    ) => {
        $(#[$group_attribute])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct $Group {
            $($accessor: ::lambda_term::TermId,)+
        }

        impl $Group {
            $(
                $(#[$attribute])*
                #[must_use]
                pub fn $accessor$(<$($parameter: $crate::typed::TermType),+>)?(
                    &self,
                ) -> $crate::reference::Specified<$signature> {
                    $crate::reference::Specified::new(
                        $crate::typed::Typed::assume(self.$accessor),
                        $reference,
                    )
                }
            )+
        }

        impl $crate::components::ComponentGroup for $Group {
            const NAME: &'static str = $group_name;

            const DEFINITIONS: $crate::library::DefinitionFile<'static> =
                $crate::library::DefinitionFile {
                    name: concat!("components/", $group_name, "/", $file),
                    text: include_str!($file),
                };

            fn load(
                library: &mut $crate::library::Library,
            ) -> Result<Self, $crate::library::LoadError> {
                library.load(&Self::DEFINITIONS)?;
                Ok(Self {
                    $($accessor: library.lookup($definition).unwrap_or_else(|| {
                        panic!(
                            "{} does not define `{}`, which its group declares",
                            Self::DEFINITIONS.name,
                            $definition,
                        )
                    }),)+
                })
            }

            fn listing(&self) -> Vec<$crate::components::Listed> {
                vec![$({
                    // In the listing a type parameter stands for itself.
                    $($(
                        type $parameter = $crate::typed::Parameter<
                            { $crate::components::group::parameter_name(stringify!($parameter)) },
                        >;
                    )+)?
                    $crate::components::Listed {
                        name: $definition,
                        signature: <$signature as $crate::typed::TermType>::signature(),
                        term: self.$accessor,
                    }
                }),+]
            }

            fn check(
                &self,
                library: &mut $crate::library::Library,
                fuel: ::lambda_reduce::Fuel,
            ) -> Result<Vec<$crate::components::Checked>, $crate::reference::Disagreement> {
                let mut checked = Vec::new();
                $({
                    // A component that works at every type is checked at one.
                    $($(type $parameter = $crate::typed::Church;)+)?
                    let specified: $crate::reference::Specified<$signature> = self.$accessor();
                    let evaluations =
                        <$signature as $crate::reference::Checkable>::check(
                            &specified, library, fuel,
                        )
                        .map_err(|disagreement| disagreement.in_component($definition))?;
                    checked.push($crate::components::Checked { name: $definition, evaluations });
                })+
                Ok(checked)
            }
        }
    };
}

pub(crate) use component_group;
