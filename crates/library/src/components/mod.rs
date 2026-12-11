//! The components: closed terms with names, types and references.
//!
//! Components come in groups, one directory each. A group consists of a
//! [definition file](crate::library::file) with the lambda terms and a Rust
//! table that gives every definition its type and its
//! [reference](crate::reference):
//!
//! | group          | handles            | what it provides                                  |
//! |----------------|--------------------|---------------------------------------------------|
//! | [`boolean`]    | [`Booleans`]       | truth values and connectives                      |
//! | [`comparison`] | [`Comparisons`]    | the three outcomes of a comparison                |
//! | [`pair`]       | [`Pairs`]          | pairs and projections                             |
//! | [`optional`]   | [`Optionals`]      | values that may be missing                        |
//! | [`recursion`]  | [`Recursion`]      | the fixed-point combinator                        |
//! | [`church`]     | [`ChurchNumerals`] | unary arithmetic                                  |
//! | [`binary`]     | [`BinaryNumerals`] | binary arithmetic and conversions                 |
//! | [`list`]       | [`Lists`]          | Scott lists, maps, folds and sums                 |
//! | [`composite`]  | [`Composites`]     | factorial and dot product in both numeral systems |
//!
//! The groups build on each other in this order. [`Components::load`] loads
//! all of them into a library, and [`Library::standard`] makes a library
//! that has them.
//!
//! A group hands out its components as [`Specified`](crate::reference::Specified)
//! terms, each a typed handle together with the native function it should
//! agree with:
//!
//! ```
//! use lambda_library::Library;
//! use lambda_reduce::Fuel;
//!
//! let (mut library, components) = Library::standard();
//! let multiply = components.binary.multiply();
//! let product = multiply
//!     .apply_to(6, library.store_mut())
//!     .apply_to(7, library.store_mut());
//! // The reference is computed natively, alongside the term …
//! assert_eq!(*product.reference(), 42);
//! // … and the term reduces to the encoding of the same number.
//! assert_eq!(library.evaluate(product.term(), Fuel::steps(10_000)), Ok(42));
//! ```
//!
//! # Adding a component
//!
//! Write the definition in the group's `definitions.lam` and add a line to
//! the table in its `mod.rs` with the type and the reference. The tests of
//! this module then compare the two on sample inputs without further ado,
//! and fail if a definition has no line in the table.

pub mod binary;
pub mod boolean;
pub mod church;
pub mod comparison;
pub mod composite;
mod group;
pub mod list;
pub mod optional;
pub mod pair;
pub mod recursion;
#[cfg(test)]
mod tests;

use lambda_reduce::Fuel;

pub use self::binary::BinaryNumerals;
pub use self::boolean::Booleans;
pub use self::church::ChurchNumerals;
pub use self::comparison::Comparisons;
pub use self::composite::Composites;
pub use self::group::{Checked, ComponentGroup, Listed};
pub use self::list::Lists;
pub use self::optional::Optionals;
pub use self::pair::Pairs;
pub use self::recursion::Recursion;
use crate::library::{Library, LoadError};
use crate::reference::Disagreement;

/// The handles of every component of this crate.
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
}

/// The components of one group, as [`Components::listing`] reports them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ListedGroup {
    /// The name of the group.
    pub group: &'static str,
    /// Its components, in the order of the definition file.
    pub components: Vec<Listed>,
}

impl Components {
    /// Adds the definitions of every group to `library`, in the order in
    /// which they build on each other, and returns the handles.
    ///
    /// # Errors
    ///
    /// Fails if the library already defines one of the names; nothing of
    /// the group that failed is added then, but the groups before it stay.
    pub fn load(library: &mut Library) -> Result<Self, LoadError> {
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
        })
    }

    /// Every component with its type, group by group.
    #[must_use]
    pub fn listing(&self) -> Vec<ListedGroup> {
        fn listed<Group: ComponentGroup>(group: &Group) -> ListedGroup {
            ListedGroup { group: Group::NAME, components: group.listing() }
        }
        vec![
            listed(&self.booleans),
            listed(&self.comparisons),
            listed(&self.pairs),
            listed(&self.optionals),
            listed(&self.recursion),
            listed(&self.church),
            listed(&self.binary),
            listed(&self.lists),
            listed(&self.composites),
        ]
    }

    /// Compares every component with its reference on sample inputs.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Checked>, Disagreement> {
        let mut checked = self.booleans.check(library, fuel)?;
        checked.extend(self.comparisons.check(library, fuel)?);
        checked.extend(self.pairs.check(library, fuel)?);
        checked.extend(self.optionals.check(library, fuel)?);
        checked.extend(self.recursion.check(library, fuel)?);
        checked.extend(self.church.check(library, fuel)?);
        checked.extend(self.binary.check(library, fuel)?);
        checked.extend(self.lists.check(library, fuel)?);
        checked.extend(self.composites.check(library, fuel)?);
        Ok(checked)
    }
}

impl Library {
    /// A new library with every component of this crate loaded, and the
    /// handles of those components.
    ///
    /// # Panics
    ///
    /// Panics if one of the definition files built into the crate is
    /// broken, which the crate's tests rule out.
    #[must_use]
    pub fn standard() -> (Self, Components) {
        let mut library = Self::new();
        match Components::load(&mut library) {
            Ok(components) => (library, components),
            Err(error) => panic!("a built-in definition file is broken: {error}"),
        }
    }
}
