//! The components: closed terms with names, types and references.
//!
//! Components come in groups, and groups in families, a directory each. A
//! group consists of [definitions](crate::library::file) with the lambda
//! terms and a Rust table that gives every definition its type and its
//! [reference](crate::reference):
//!
//! | family        | group                    | handles            | what it provides                                  |
//! |---------------|--------------------------|--------------------|---------------------------------------------------|
//! | [`logic`]     | [`boolean`](logic::boolean)       | [`Booleans`]       | truth values and connectives             |
//! |               | [`comparison`](logic::comparison) | [`Comparisons`]    | the three outcomes of a comparison       |
//! | [`data`]      | [`pair`](data::pair)              | [`Pairs`]          | pairs and projections                    |
//! |               | [`optional`](data::optional)      | [`Optionals`]      | values that may be missing               |
//! | [`recursion`] | [`fix`](recursion::fix)           | [`Recursion`]      | the fixed-point combinator               |
//! | [`natural`]   | [`church`](natural::church)       | [`ChurchNumerals`] | unary arithmetic                         |
//! |               | [`binary`](natural::binary)       | [`BinaryNumerals`] | binary arithmetic and conversions        |
//! | [`data`]      | [`list`](data::list)              | [`Lists`]          | Scott lists, maps, folds and sums        |
//! | [`composite`] | [`numeric`](composite::numeric)   | [`Composites`]     | factorial and dot product in both numeral systems |
//! | [`data`]      | [`tuple`](data::tuple)            | [`Tuples`]         | tuples of `N` fields; generated, loaded on request |
//!
//! The groups build on each other in this order. [`Components::load`] loads
//! all but the generated one into a library, and [`StandardLibrary`] is a
//! library that has them.
//!
//! A group hands out its components as [`Specified`](crate::reference::Specified)
//! terms, each a typed handle together with the native function it should
//! agree with:
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::number::Natural;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let multiply = components.binary.multiply();
//! let product = multiply
//!     .apply_to(6, library.store_mut())
//!     .apply_to(7, library.store_mut());
//! // The reference is computed natively, alongside the term …
//! assert_eq!(product.reference(), Ok(&Natural::from(42)));
//! // … and the term reduces to the encoding of the same number.
//! assert_eq!(library.evaluate(product.term(), Fuel::steps(10_000)), Ok(Natural::from(42)));
//! ```
//!
//! # Adding a component
//!
//! Write the definition in the group's `definitions.lam` and add a line to
//! the table in its `mod.rs` with the type and the reference. The tests of
//! this module then compare the two on sample inputs without further ado,
//! and fail if a definition has no line in the table.
//!
//! # Adding a group
//!
//! A group is declared with [`component_group!`](crate::component_group),
//! in this crate or in any other: the macro and everything it expands to
//! are exported. A group whose definitions depend on a parameter writes its
//! text with a function and implements [`ComponentGroup`] by hand, as
//! [`data::tuple`] does.

pub mod composite;
pub mod data;
mod group;
pub mod logic;
pub mod natural;
pub mod recursion;
#[cfg(test)]
mod tests;

use lambda_reduce::Fuel;
use lambda_term::StoreId;

pub use self::composite::numeric::Composites;
pub use self::data::list::Lists;
pub use self::data::optional::Optionals;
pub use self::data::pair::Pairs;
pub use self::data::tuple::{FieldMap, FieldSetter, NoSuchField, Tuples};
#[doc(hidden)]
pub use self::group::expansion;
pub use self::group::{
    Checked, ComponentGroup, GroupSource, Listed, ListedGroup, Naming, load_definitions, load_named,
};
pub use self::logic::boolean::Booleans;
pub use self::logic::comparison::Comparisons;
pub use self::natural::binary::BinaryNumerals;
pub use self::natural::church::ChurchNumerals;
pub use self::recursion::fix::Recursion;
use crate::library::{Library, LoadError};
use crate::reference::{CheckOptions, Disagreement};

/// The handles of every component that [`Components::load`] loads: the
/// groups whose definitions stand in files.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Components {
    /// Truth values and connectives.
    pub booleans: Booleans,
    /// The three outcomes of a comparison.
    pub comparisons: Comparisons,
    /// Pairs and projections.
    pub pairs: Pairs,
    /// Values that may be missing.
    pub optionals: Optionals,
    /// The fixed-point combinator.
    pub recursion: Recursion,
    /// Unary arithmetic.
    pub church: ChurchNumerals,
    /// Binary arithmetic and conversions.
    pub binary: BinaryNumerals,
    /// Scott lists.
    pub lists: Lists,
    /// Factorial and dot product in both numeral systems.
    pub composites: Composites,
    /// The store the components were loaded into.
    store: StoreId,
}

impl Components {
    /// Adds the definitions of every group to `library`, in the order in
    /// which they build on each other, and returns the handles.
    ///
    /// # Errors
    ///
    /// Fails if the library already defines one of the names. Nothing is
    /// added then: the groups that loaded before the one that failed are
    /// taken back.
    pub fn load(library: &mut Library) -> Result<Self, LoadError> {
        let mark = library.mark();
        let loaded = (|| {
            Ok(Self {
                booleans: Booleans::load(library)?,
                comparisons: Comparisons::load(library)?,
                pairs: Pairs::load(library)?,
                optionals: Optionals::load(library)?,
                recursion: Recursion::load(library)?,
                church: ChurchNumerals::load(library)?,
                binary: BinaryNumerals::load(library)?,
                lists: Lists::load(library)?,
                composites: Composites::load(library)?,
                store: library.store().identity(),
            })
        })();
        if loaded.is_err() {
            library.rollback(mark);
        }
        loaded
    }

    /// The store that holds the components' terms. The handles mean
    /// something in that store only.
    #[must_use]
    pub const fn store(&self) -> StoreId {
        self.store
    }

    /// Checks that the components were loaded into `library`.
    ///
    /// # Panics
    ///
    /// Panics if they were loaded into another one, a copy of the same
    /// included: a handle is a position in one store.
    #[track_caller]
    pub fn assert_loaded_into(&self, library: &Library) {
        assert!(
            self.store == library.store().identity(),
            "the components were loaded into another library; a copy of a library needs its own \
             (clone a `StandardLibrary` as a whole)"
        );
    }

    /// Every component with its type, group by group.
    #[must_use]
    pub fn listing(&self) -> Vec<ListedGroup> {
        vec![
            self.booleans.listed(),
            self.comparisons.listed(),
            self.pairs.listed(),
            self.optionals.listed(),
            self.recursion.listed(),
            self.church.listed(),
            self.binary.listed(),
            self.lists.listed(),
            self.composites.listed(),
        ]
    }

    /// Compares every component with its reference on sample inputs.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    ///
    /// # Panics
    ///
    /// Panics if the components were loaded into another library.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Checked>, Disagreement> {
        self.check_with(library, fuel, CheckOptions::default())
    }

    /// [`check`](Self::check) with a choice of how the terms are evaluated.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    ///
    /// # Panics
    ///
    /// Panics if the components were loaded into another library.
    pub fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<Vec<Checked>, Disagreement> {
        self.assert_loaded_into(library);
        let mut checked = self.booleans.check_with(library, fuel, options)?;
        checked.extend(self.comparisons.check_with(library, fuel, options)?);
        checked.extend(self.pairs.check_with(library, fuel, options)?);
        checked.extend(self.optionals.check_with(library, fuel, options)?);
        checked.extend(self.recursion.check_with(library, fuel, options)?);
        checked.extend(self.church.check_with(library, fuel, options)?);
        checked.extend(self.binary.check_with(library, fuel, options)?);
        checked.extend(self.lists.check_with(library, fuel, options)?);
        checked.extend(self.composites.check_with(library, fuel, options)?);
        Ok(checked)
    }

    /// The same handles for the store `store`, which must hold the same
    /// terms at the same positions: a copy of the store they were loaded
    /// into.
    fn in_copy(self, store: StoreId) -> Self {
        Self { store, ..self }
    }
}

/// A library with every component of this crate loaded, and the handles of
/// those components.
///
/// The two belong together: a handle is a position in the library's store.
/// Cloning a `StandardLibrary` copies both and keeps them together, which
/// cloning a [`Library`] next to its [`Components`] would not: the copy is
/// a store of its own, and the old handles are not its handles.
///
/// ```
/// use lambda_library::{ComponentGroup, StandardLibrary};
/// use lambda_reduce::Fuel;
///
/// let standard = StandardLibrary::new();
/// let mut copy = standard.clone();
/// // The copy is checked with its own handles …
/// assert!(copy.components.booleans.check(&mut copy.library, Fuel::steps(100)).is_ok());
/// // … which are no handles of the original.
/// assert_ne!(copy.components.store(), standard.components.store());
/// ```
#[derive(Debug)]
pub struct StandardLibrary {
    /// The library.
    pub library: Library,
    /// The handles of its components.
    pub components: Components,
}

impl StandardLibrary {
    /// A new library with every component of this crate loaded.
    ///
    /// # Panics
    ///
    /// Panics if one of the definition files built into the crate is
    /// broken, which the crate's tests rule out.
    #[must_use]
    pub fn new() -> Self {
        let mut library = Library::new();
        match Components::load(&mut library) {
            Ok(components) => Self { library, components },
            Err(error) => panic!("a built-in definition file is broken: {error}"),
        }
    }
}

impl Default for StandardLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for StandardLibrary {
    fn clone(&self) -> Self {
        let library = self.library.clone();
        let components = self.components.in_copy(library.store().identity());
        Self { library, components }
    }
}

impl Library {
    /// A new library with every component of this crate loaded, and the
    /// handles of those components: the parts of a [`StandardLibrary`].
    ///
    /// # Panics
    ///
    /// Panics if one of the definition files built into the crate is
    /// broken, which the crate's tests rule out.
    #[must_use]
    pub fn standard() -> (Self, Components) {
        let StandardLibrary { library, components } = StandardLibrary::new();
        (library, components)
    }
}
