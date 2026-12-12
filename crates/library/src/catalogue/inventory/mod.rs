//! The inventory: any set of groups, with every component in both forms.

use std::collections::HashSet;
use std::fmt;

use lambda_syntax::blc;
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};

use crate::components::{GroupSource, ListedGroup};
use crate::library::{Library, Origin, own_nodes};
use crate::typed::Signature;

#[cfg(test)]
mod tests;

/// The size of a term, in the three ways the catalogue counts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TermSize {
    /// The size of the term written out as a tree. Saturates at `u64::MAX`.
    pub tree_nodes: u64,
    /// The number of distinct subterms of the term: what it occupies in the
    /// store.
    pub graph_nodes: usize,
    /// The length of the term in binary lambda calculus, in bits. Saturates
    /// at `u64::MAX`.
    pub blc_bits: u64,
}

impl TermSize {
    /// Measures `term`.
    #[must_use]
    pub fn of(store: &TermStore, term: TermId) -> Self {
        let measurements = measure(store, term);
        Self {
            tree_nodes: measurements.tree_nodes,
            graph_nodes: measurements.distinct_nodes,
            blc_bits: blc::encoded_length(store, term),
        }
    }
}

/// One component, as the inventory lists it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InventoryEntry {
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
/// use lambda_library::StandardLibrary;
/// use lambda_library::catalogue::Inventory;
/// use lambda_library::components::{ComponentGroup, Tuples};
///
/// let StandardLibrary { mut library, components } = StandardLibrary::new();
/// // A generated group is listed like any other.
/// let triples = Tuples::<3>::load(&mut library)?;
/// let mut groups = components.listing();
/// groups.push(triples.listed());
/// let inventory = Inventory::new(&mut library, &groups);
///
/// let product = inventory.entry("binary_dot_product").unwrap();
/// assert_eq!((product.family, product.group), ("composite", "numeric"));
/// // Written out, the linked form is less than half the spliced one.
/// assert!(product.bindings >= 5);
/// assert!(product.linked_size.tree_nodes * 2 < product.spliced.tree_nodes);
///
/// let getter = inventory.entry("tuple3_get_1").unwrap();
/// assert_eq!(getter.signature.to_string(), "Tuple A 3 → A");
/// assert_eq!(getter.origin.as_ref().unwrap().to_string(), "data/tuple/definitions(3).lam:6");
/// let text = &inventory.source("data", "tuple").unwrap().text;
/// assert_eq!(text.lines().nth(5), Some("tuple3_get_1 = λt. t (λx0 x1 x2. x1)"));
/// # Ok::<(), lambda_library::Error>(())
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Inventory {
    entries: Vec<InventoryEntry>,
    sources: Vec<(&'static str, &'static str, GroupSource)>,
}

impl Inventory {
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
                entries.push(InventoryEntry {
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
    pub fn entries(&self) -> &[InventoryEntry] {
        &self.entries
    }

    /// The entry of the component defined under `name`.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&InventoryEntry> {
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

impl fmt::Display for Inventory {
    /// Writes the inventory as a table of plain text, one line per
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
