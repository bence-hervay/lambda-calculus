//! The catalogue: every component of a set of groups, with its type, its
//! sizes, where its definition stands and what it mentions.
//!
//! ```
//! use lambda_library::{Catalogue, StandardLibrary};
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let catalogue = Catalogue::new(&mut library, &components.listing());
//! let multiply = catalogue.entry("binary_multiply").unwrap();
//! assert_eq!((multiply.family, multiply.group), ("natural", "binary"));
//! assert_eq!(multiply.signature.to_string(), "Binary → Binary → Binary");
//! println!("{catalogue}");
//! ```
//!
//! # Sizes
//!
//! A component is a closed term that contains everything it mentions:
//! `binary_multiply` contains `binary_add`, which contains `fix`. The
//! catalogue reports its size ([`TermSize`]) in three ways:
//!
//! * **tree nodes**: the size of the term written out in full, as a tree.
//!   This is the size of the component as a self-contained program.
//! * **graph nodes**: the number of distinct subterms, which is what the
//!   term occupies in the store, where equal subterms exist once.
//! * **BLC bits**: the length of the term in binary lambda calculus
//!   ([`lambda_syntax::blc`]), the customary measure of program size.
//!
//! It reports them for the component in two forms: *spliced*, as above,
//! and [*linked*](Library::link), with each definition it uses bound once.
//! Next to them it gives the size of the definition's own text, in which
//! each definition it mentions is one word, and the names it mentions. It
//! lists any set of groups, generated ones and those of other crates
//! included, and keeps the text of every group.
//!
//! The sizes are those of the *definitions*. A component built with a
//! fixed-point combinator has no normal form, so there is no smaller
//! "reduced" size to report for it.

use std::collections::HashSet;
use std::fmt;

use lambda_term::TermId;

use crate::components::{GroupSource, ListedGroup};
use crate::library::{Library, Origin, own_nodes};
use crate::typed::Signature;

pub use self::size::TermSize;

mod size;
#[cfg(test)]
mod tests;

/// One component, as the catalogue lists it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CatalogueEntry {
    /// The family of the component's group.
    pub family: &'static str,
    /// The group the component belongs to.
    pub group: &'static str,
    /// The name of its definition.
    pub name: String,
    /// Its type.
    pub signature: Signature,
    /// Where its definition stands in the text of its group, if the
    /// library knows the name.
    pub origin: Option<Origin>,
    /// The names its definition mentions, in the order the text first
    /// mentions them ([`Definition::mentions`](crate::library::Definition::mentions)).
    /// Empty if the library does not know the name.
    pub mentions: Vec<String>,
    /// The size of the definition as its text writes it: the nodes of its
    /// tree, with each definition it mentions counted as one. The whole
    /// tree if the library does not know the name.
    pub own_nodes: u64,
    /// Its term: the definition with everything it mentions spliced in.
    pub term: TermId,
    /// The size of that term.
    pub spliced: TermSize,
    /// The same component [linked](Library::link).
    pub linked: TermId,
    /// The number of definitions the linked term binds.
    pub bindings: u32,
    /// The size of the linked term.
    pub linked_size: TermSize,
}

/// The components of a set of groups, in the order of their definitions,
/// and the text of each group.
///
/// ```
/// use lambda_library::{Catalogue, StandardLibrary};
/// use lambda_library::components::{ComponentGroup, Tuples};
///
/// let StandardLibrary { mut library, components } = StandardLibrary::new();
/// // A generated group is listed like any other.
/// let triples = Tuples::<3>::load(&mut library)?;
/// let mut groups = components.listing();
/// groups.push(triples.listed());
/// let catalogue = Catalogue::new(&mut library, &groups);
///
/// let product = catalogue.entry("binary_dot_product").unwrap();
/// assert_eq!((product.family, product.group), ("composite", "numeric"));
/// // Written out, the linked form is less than half the spliced one.
/// assert!(product.bindings >= 5);
/// assert!(product.linked_size.tree_nodes * 2 < product.spliced.tree_nodes);
///
/// let getter = catalogue.entry("tuple3_get_1").unwrap();
/// assert_eq!(getter.signature.to_string(), "Tuple A 3 → A");
/// assert_eq!(getter.origin.as_ref().unwrap().to_string(), "data/tuple/definitions(3).lam:6");
/// let text = &catalogue.source("data", "tuple").unwrap().text;
/// assert_eq!(text.lines().nth(5), Some("tuple3_get_1 = λt. t (λx0 x1 x2. x1)"));
/// # Ok::<(), lambda_library::Error>(())
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Catalogue {
    entries: Vec<CatalogueEntry>,
    sources: Vec<(&'static str, &'static str, GroupSource)>,
}

impl Catalogue {
    /// Lists `groups`, whose terms live in `library`, and links every
    /// component. The linked terms are added to the library's store.
    ///
    /// # Panics
    ///
    /// Panics if a listed term is not closed, which no component is: the
    /// groups were then not loaded into this library.
    #[must_use]
    pub fn new(library: &mut Library, groups: &[ListedGroup]) -> Self {
        let mut entries = Vec::new();
        let mut sources = Vec::new();
        for group in groups {
            sources.push((group.family, group.group, group.source.clone()));
            for listed in &group.components {
                let linked = library
                    .link(listed.term)
                    .expect("a component is a closed term of the library it was loaded into");
                let spliced = TermSize::of(library.store(), listed.term);
                let definition =
                    library.definition(&listed.name).filter(|found| found.term == listed.term);
                let (origin, mentions, own_nodes) = match definition {
                    Some(definition) => {
                        let mentioned: HashSet<TermId> =
                            definition.mentions.iter().map(|mention| mention.term).collect();
                        (
                            Some(definition.origin.clone()),
                            definition
                                .mentions
                                .iter()
                                .map(|mention| mention.name.clone())
                                .collect(),
                            own_nodes(library.store(), &mentioned, listed.term),
                        )
                    }
                    None => (None, Vec::new(), spliced.tree_nodes),
                };
                entries.push(CatalogueEntry {
                    family: group.family,
                    group: group.group,
                    name: listed.name.to_string(),
                    signature: listed.signature.clone(),
                    origin,
                    mentions,
                    own_nodes,
                    term: listed.term,
                    spliced,
                    linked: linked.term,
                    bindings: linked.bindings,
                    linked_size: TermSize::of(library.store(), linked.term),
                });
            }
        }
        Self { entries, sources }
    }

    /// The entries, in the order of the groups and of their definitions.
    #[must_use]
    pub fn entries(&self) -> &[CatalogueEntry] {
        &self.entries
    }

    /// The entry of the component defined under `name`.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&CatalogueEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// The text of the definitions of a group, whether it stands in a file
    /// or was generated.
    #[must_use]
    pub fn source(&self, family: &str, group: &str) -> Option<&GroupSource> {
        self.sources
            .iter()
            .find(|(listed_family, listed_group, _)| {
                *listed_family == family && *listed_group == group
            })
            .map(|(_, _, source)| source)
    }
}

impl fmt::Display for Catalogue {
    /// Writes the catalogue as a table of plain text, one line per
    /// component.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        const COLUMNS: usize = 11;
        const HEADINGS: [&str; COLUMNS] = [
            "family",
            "group",
            "name",
            "type",
            "own nodes",
            "tree nodes",
            "graph nodes",
            "BLC bits",
            "bindings",
            "linked nodes",
            "linked bits",
        ];
        let rows: Vec<[String; COLUMNS]> = self
            .entries
            .iter()
            .map(|entry| {
                [
                    entry.family.to_owned(),
                    entry.group.to_owned(),
                    entry.name.clone(),
                    entry.signature.to_string(),
                    entry.own_nodes.to_string(),
                    entry.spliced.tree_nodes.to_string(),
                    entry.spliced.graph_nodes.to_string(),
                    entry.spliced.blc_bits.to_string(),
                    entry.bindings.to_string(),
                    entry.linked_size.tree_nodes.to_string(),
                    entry.linked_size.blc_bits.to_string(),
                ]
            })
            .collect();
        let widths: [usize; COLUMNS] = std::array::from_fn(|column| {
            rows.iter()
                .map(|row| row[column].chars().count())
                .chain([HEADINGS[column].chars().count()])
                .max()
                .unwrap_or(0)
        });
        let mut write_row = |row: [&str; COLUMNS]| {
            let mut line = String::new();
            for (column, cell) in row.into_iter().enumerate() {
                let padding = " ".repeat(widths[column] - cell.chars().count());
                // Text flush left, numbers flush right.
                if column < 4 {
                    line.push_str(cell);
                    line.push_str(&padding);
                } else {
                    line.push_str(&padding);
                    line.push_str(cell);
                }
                if column + 1 < row.len() {
                    line.push_str("  ");
                }
            }
            writeln!(formatter, "{}", line.trim_end())
        };
        write_row(HEADINGS)?;
        for row in &rows {
            write_row(std::array::from_fn(|column| row[column].as_str()))?;
        }
        Ok(())
    }
}
