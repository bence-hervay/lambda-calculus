//! What every group of components has in common, and the table notation
//! that declares one.

#[doc(hidden)]
pub mod expansion;
mod notation;
#[cfg(test)]
mod tests;

use std::borrow::Cow;

use lambda_reduce::Fuel;
use lambda_syntax::Span;
use lambda_term::TermId;

use crate::cost::law::Law;
use crate::library::{Definition, DefinitionFile, Library, LoadError, LoadErrorKind, Origin};
use crate::reference::{CheckOptions, Disagreement};
use crate::typed::{ParameterName, Signature, SignatureArgument};

/// A group of components: definitions as text, and for each of them a type
/// and a reference.
///
/// Most groups are declared as a table with
/// [`component_group!`](crate::component_group), which writes this
/// implementation. A group whose definitions depend on a parameter (tuples
/// of `N` fields, say) generates its text and implements the trait by hand;
/// [`tuple`](super::data::tuple) is the example.
pub trait ComponentGroup: Sized {
    /// The family the group belongs to. The groups of a family share their
    /// internal definitions (names that start with an underscore).
    const FAMILY: &'static str;

    /// The name of the group.
    const NAME: &'static str;

    /// How the names of the group's definitions are formed.
    const NAMING: Naming;

    /// The definitions of the group's components, as the text of a
    /// [definition file](crate::library::file): the contents of a file, or
    /// what a generator writes.
    fn definitions() -> GroupSource;

    /// The handles of the group's components in a library that has loaded
    /// its definitions: looks up every name the group declares.
    ///
    /// # Errors
    ///
    /// Fails with [`LoadErrorKind::NotDefined`] if the library lacks one of
    /// the names: the group declares a component that its text does not
    /// define, or the text was not loaded.
    fn bind(library: &Library) -> Result<Self, LoadError>;

    /// Adds the group's definitions to `library` and returns the handles of
    /// its components.
    ///
    /// The groups build on each other: the definitions this group mentions
    /// must be there already. A [family](super::ComponentFamily) loads its
    /// groups, and [`Components::load`] every group of this crate, in an
    /// order that sees to it.
    ///
    /// # Errors
    ///
    /// Fails if the library already defines one of the group's names, for
    /// example because the group was loaded before, if it lacks a
    /// definition the group builds on, and if the group declares a
    /// component that its text does not define
    /// ([`LoadErrorKind::NotDefined`]). Nothing of the group is added then.
    ///
    /// [`Components::load`]: super::Components::load
    fn load(library: &mut Library) -> Result<Self, LoadError> {
        let mark = library.mark();
        library.load(&Self::definitions().file(Self::FAMILY))?;
        Self::bind(library).inspect_err(|_| library.rollback(mark))
    }

    /// Every component of the group with its type, in the order of the
    /// definitions.
    fn listing(&self) -> Vec<Listed>;

    /// Compares every component with its reference on the sample values of
    /// its argument types ([`Checkable`](crate::reference::Checkable)).
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Vec<Checked>, Disagreement> {
        self.check_with(library, fuel, CheckOptions::default())
    }

    /// [`check`](Self::check) with a choice of how the terms are evaluated.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement. Each evaluation may take up to
    /// `fuel` beta-steps.
    fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<Vec<Checked>, Disagreement>;

    /// The group's [laws](crate::cost::law): how the costs of its
    /// components grow with their inputs, and the work the machine repeats
    /// in forms they are not written in. None, unless the table says where
    /// they are (`laws: path::to::function` in its header).
    fn laws(&self) -> Vec<Law> {
        Vec::new()
    }

    /// The group as a catalogue lists it: its names, its text and its
    /// components.
    fn listed(&self) -> ListedGroup {
        ListedGroup {
            family: Self::FAMILY,
            group: Self::NAME,
            naming: Self::NAMING,
            source: Self::definitions(),
            components: self.listing(),
        }
    }
}

/// How the names of a group's definitions are formed. See the
/// [rules for names](crate::library#names).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Naming {
    /// Bare words: the group is part of the small vocabulary that
    /// everything else is written with (`true`, `pair`, `map`, `fix`).
    Prelude,
    /// Every name starts with one of these prefixes, which say what the
    /// component works on: `binary` for `binary_add`. After the prefix the
    /// name ends, or goes on with an underscore or a digit (`tuple3_get_0`
    /// carries the prefix `tuple`).
    Prefixed(&'static [&'static str]),
}

impl Naming {
    /// Whether a definition of the group may be called `name`.
    #[must_use]
    pub fn admits(&self, name: &str) -> bool {
        match self {
            Self::Prelude => true,
            Self::Prefixed(prefixes) => prefixes.iter().any(|prefix| {
                name.strip_prefix(prefix).is_some_and(|rest| {
                    rest.chars().next().is_none_or(|next| next == '_' || next.is_ascii_digit())
                })
            }),
        }
    }
}

/// The definitions of a group as text, and what to call the text in
/// messages.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GroupSource {
    /// The name the text goes by in errors and origins: by convention
    /// `family/group/definitions.lam`, or the same with the parameters of a
    /// generated text in the name of the file.
    pub label: Cow<'static, str>,
    /// The text, in the notation of
    /// [definition files](crate::library::file).
    pub text: Cow<'static, str>,
}

impl GroupSource {
    /// The text as a definition file of `family`.
    #[must_use]
    pub fn file<'source>(&'source self, family: &'source str) -> DefinitionFile<'source> {
        DefinitionFile { name: &self.label, text: &self.text, family: Some(family) }
    }
}

/// A component as a catalogue sees it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Listed {
    /// The name of the definition: borrowed from the table of a group that
    /// is declared as one, owned where a generator made it up.
    pub name: Cow<'static, str>,
    /// The type of the component. A component that works at every type has
    /// [`Signature::Parameter`]s in it.
    pub signature: Signature,
    /// The component's term.
    pub term: TermId,
}

/// The components of one group, as [`ComponentGroup::listed`] reports them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ListedGroup {
    /// The family of the group.
    pub family: &'static str,
    /// The name of the group.
    pub group: &'static str,
    /// How the names of its definitions are formed.
    pub naming: Naming,
    /// The text of its definitions.
    pub source: GroupSource,
    /// Its components, in the order of the definitions.
    pub components: Vec<Listed>,
}

/// The outcome of checking one component against its reference.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Checked {
    /// The name of the definition.
    pub name: String,
    /// What the type parameters and sizes of the component stood for while
    /// it was checked: a component that works at every type is checked at
    /// one. Empty for a component without parameters.
    pub instantiation: Vec<(ParameterName, SignatureArgument)>,
    /// The number of evaluations that were compared with the reference.
    pub evaluations: usize,
}

/// The terms of the definitions called `names` that `library` loaded from
/// `source`, in that order: the `bind` of a group that is declared as a
/// table.
///
/// # Errors
///
/// Fails with [`LoadErrorKind::NotDefined`] if one of the names is not
/// defined by the text of `source`: the library lacks it, or has it from
/// somewhere else.
pub fn bind_definitions<const COUNT: usize>(
    library: &Library,
    source: &GroupSource,
    names: [&str; COUNT],
) -> Result<[TermId; COUNT], LoadError> {
    let terms = bind_named(library, source, names)?;
    Ok(terms.try_into().unwrap_or_else(|_| unreachable!("one term is returned for every name")))
}

/// [`bind_definitions`] for a number of names that is only known when the
/// program runs: the `bind` of a generated group.
///
/// # Errors
///
/// Fails as [`bind_definitions`] does.
pub fn bind_named<'name>(
    library: &Library,
    source: &GroupSource,
    names: impl IntoIterator<Item = &'name str>,
) -> Result<Vec<TermId>, LoadError> {
    names
        .into_iter()
        .map(|name| {
            let from_source = |definition: &&Definition| match &definition.origin {
                Origin::File { file, .. } => *file == source.label,
                Origin::Direct => false,
            };
            let found = library.definition(name).filter(from_source);
            found.map(|definition| definition.term).ok_or_else(|| {
                let end = u32::try_from(source.text.len()).unwrap_or(u32::MAX);
                LoadError {
                    file: source.label.clone().into_owned(),
                    definition: None,
                    kind: LoadErrorKind::NotDefined { name: name.to_owned() },
                    span: Span::new(end, end),
                }
            })
        })
        .collect()
}
