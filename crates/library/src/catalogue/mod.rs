//! The catalogue: every component with its name, type and size.
//!
//! ```
//! use lambda_library::{Catalogue, StandardLibrary};
//!
//! let StandardLibrary { library, components } = StandardLibrary::new();
//! let catalogue = Catalogue::new(&library, &components);
//! let multiply = catalogue.entry("binary_multiply").unwrap();
//! assert_eq!(multiply.group, "binary");
//! assert_eq!(multiply.signature.to_string(), "Binary → Binary → Binary");
//! println!("{catalogue}");
//! ```
//!
//! # Sizes
//!
//! A component is a closed term that contains everything it mentions:
//! `binary_multiply` contains `binary_add`, which contains `fix`. The
//! catalogue reports its size in three ways:
//!
//! * **nodes**: the size of the term written out in full, as a tree. This
//!   is the size of the component as a self-contained program.
//! * **shared nodes**: the number of distinct subterms, which is what the
//!   term occupies in the store, where equal subterms exist once.
//! * **BLC bits**: the length of the term in binary lambda calculus
//!   ([`lambda_syntax::blc`]), the customary measure of program size.
//!
//! The sizes are those of the *definitions*. A component built with a
//! fixed-point combinator has no normal form, so there is no smaller
//! "reduced" size to report for it.
//!
//! # The inventory
//!
//! [`Inventory`] lists any set of groups, generated ones and those of other
//! crates included, and reports every component in two forms: *spliced*, as
//! above, and [*linked*](Library::link), with each definition it uses bound
//! once. Next to them it gives the size of the definition's own text, in
//! which each definition it mentions is one word, and the names it
//! mentions. It also keeps the text of every group. [`Catalogue`] is the
//! earlier, shorter view of the groups of this crate, which the inventory
//! will replace under its name.

mod inventory;

use std::borrow::Cow;
use std::fmt;

use lambda_syntax::blc;
use lambda_term::TermId;
use lambda_term::analysis::measure;

pub use self::inventory::{Inventory, InventoryEntry, TermSize};
use crate::components::Components;
use crate::library::Library;
use crate::typed::Signature;

/// One component, as the catalogue lists it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CatalogueEntry {
    /// The group the component belongs to.
    pub group: &'static str,
    /// The name of its definition.
    pub name: &'static str,
    /// Its type.
    pub signature: Signature,
    /// Its term.
    pub term: TermId,
    /// The size of the term written out as a tree. Saturates at `u64::MAX`.
    pub nodes: u64,
    /// The number of distinct subterms of the term.
    pub shared_nodes: usize,
    /// The length of the term in binary lambda calculus, in bits. Saturates
    /// at `u64::MAX`.
    pub blc_bits: u64,
}

/// Every component of a library, group by group as the families list them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Catalogue {
    entries: Vec<CatalogueEntry>,
}

impl Catalogue {
    /// Lists `components`, whose terms live in `library`.
    ///
    /// # Panics
    ///
    /// Panics if the components were loaded into another library.
    #[must_use]
    pub fn new(library: &Library, components: &Components) -> Self {
        components.assert_loaded_into(library);
        let store = library.store();
        let mut entries = Vec::new();
        for group in components.listing() {
            // This listing keeps the labels it had before the groups were
            // sorted into families; the inventory has both names.
            let label = match (group.family, group.group) {
                ("recursion", "fix") => "recursion",
                ("composite", "numeric") => "composite",
                (_, group) => group,
            };
            for listed in group.components {
                // The entries hold their names without owning them, as the
                // tables of the groups do.
                let Cow::Borrowed(name) = listed.name else {
                    unreachable!("the standard groups are tables, and a table's names are static")
                };
                let measurements = measure(store, listed.term);
                entries.push(CatalogueEntry {
                    group: label,
                    name,
                    signature: listed.signature,
                    term: listed.term,
                    nodes: measurements.tree_nodes,
                    shared_nodes: measurements.distinct_nodes,
                    blc_bits: blc::encoded_length(store, listed.term),
                });
            }
        }
        Self { entries }
    }

    /// The entries, group by group.
    #[must_use]
    pub fn entries(&self) -> &[CatalogueEntry] {
        &self.entries
    }

    /// The entry of the component defined under `name`.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&CatalogueEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }
}

impl fmt::Display for Catalogue {
    /// Writes the catalogue as a table of plain text, one line per
    /// component.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        const HEADINGS: [&str; 6] = ["group", "name", "type", "nodes", "shared", "BLC bits"];
        let rows: Vec<[String; 6]> = self
            .entries
            .iter()
            .map(|entry| {
                [
                    entry.group.to_owned(),
                    entry.name.to_owned(),
                    entry.signature.to_string(),
                    entry.nodes.to_string(),
                    entry.shared_nodes.to_string(),
                    entry.blc_bits.to_string(),
                ]
            })
            .collect();
        let widths: [usize; 6] = std::array::from_fn(|column| {
            rows.iter()
                .map(|row| row[column].chars().count())
                .chain([HEADINGS[column].chars().count()])
                .max()
                .unwrap_or(0)
        });
        let mut write_row = |row: [&str; 6]| {
            let [group, name, signature, nodes, shared, bits] = row;
            let [group_width, name_width, signature_width, nodes_width, shared_width, bits_width] =
                widths;
            writeln!(
                formatter,
                "{group:<group_width$}  {name:<name_width$}  {signature:<signature_width$}  \
                 {nodes:>nodes_width$}  {shared:>shared_width$}  {bits:>bits_width$}"
            )
        };
        write_row(HEADINGS)?;
        for row in &rows {
            write_row(std::array::from_fn(|column| row[column].as_str()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use lambda_syntax::blc;

    use super::*;
    use crate::StandardLibrary;

    fn catalogue() -> (Library, Catalogue) {
        let StandardLibrary { library, components } = StandardLibrary::new();
        let catalogue = Catalogue::new(&library, &components);
        (library, catalogue)
    }

    #[test]
    fn every_definition_of_the_standard_library_is_listed_exactly_once() {
        let (library, catalogue) = catalogue();
        let defined: Vec<&str> =
            library.definitions().iter().map(|definition| definition.name.as_str()).collect();
        let listed: Vec<&str> = catalogue.entries().iter().map(|entry| entry.name).collect();
        // Group by group, where the definitions came in the order in which
        // they build on each other.
        let distinct: HashSet<&str> = listed.iter().copied().collect();
        assert_eq!(distinct.len(), listed.len());
        assert_eq!(distinct, defined.iter().copied().collect());
        for entry in catalogue.entries() {
            assert_eq!(library.lookup(entry.name), Some(entry.term), "{}", entry.name);
        }
    }

    #[test]
    fn the_groups_keep_the_labels_they_had_before_there_were_families() {
        let StandardLibrary { library, components } = StandardLibrary::new();
        let catalogue = Catalogue::new(&library, &components);
        let mut labels: Vec<&str> = catalogue.entries().iter().map(|entry| entry.group).collect();
        labels.dedup();
        // Every group is labelled with its own name, but for the two that
        // were named after what is now their family.
        let expected: Vec<&str> = components
            .listing()
            .iter()
            .map(|group| match (group.family, group.group) {
                ("recursion", "fix") => "recursion",
                ("composite", "numeric") => "composite",
                (_, group) => group,
            })
            .collect();
        assert_eq!(labels, expected);
        assert!(labels.contains(&"recursion") && labels.contains(&"composite"));
    }

    #[test]
    fn sizes_are_those_of_the_terms() {
        let (library, catalogue) = catalogue();
        // true = λa b. a: three nodes, and 0000110 in binary lambda calculus.
        let truth = catalogue.entry("true").unwrap();
        assert_eq!((truth.nodes, truth.shared_nodes, truth.blc_bits), (3, 3, 7));
        // fix = λf. (λx. f (x x)) (λx. f (x x)): the two halves are one subterm.
        let fix = catalogue.entry("fix").unwrap();
        assert_eq!((fix.nodes, fix.shared_nodes), (14, 7));
        for entry in catalogue.entries() {
            let bits = blc::encode(library.store(), entry.term);
            assert_eq!(entry.blc_bits, bits.len() as u64, "{}", entry.name);
            assert!(entry.shared_nodes as u64 <= entry.nodes, "{}", entry.name);
        }
    }

    #[test]
    fn a_component_contains_what_it_mentions() {
        let (_, catalogue) = catalogue();
        let size = |name: &str| catalogue.entry(name).unwrap().nodes;
        assert!(size("binary_add") > size("binary_add_with_carry"));
        assert!(size("binary_multiply") > size("binary_add") + size("fix"));
        assert!(size("binary_dot_product") > size("binary_multiply") + size("zip_with"));
        // Sharing keeps the store far smaller than the trees.
        let dot_product = catalogue.entry("binary_dot_product").unwrap();
        assert!(dot_product.shared_nodes as u64 * 2 < dot_product.nodes);
    }

    #[test]
    fn signatures_are_listed_with_their_type_parameters() {
        let (_, catalogue) = catalogue();
        let signature = |name: &str| catalogue.entry(name).unwrap().signature.to_string();
        assert_eq!(signature("and"), "Boolean → Boolean → Boolean");
        assert_eq!(signature("if"), "Boolean → A → A → A");
        assert_eq!(signature("fix"), "((A → B) → A → B) → A → B");
        assert_eq!(signature("swap"), "Pair A B → Pair B A");
        assert_eq!(signature("map"), "(A → B) → List A → List B");
        assert_eq!(signature("fold"), "(A → B → B) → B → List A → B");
        assert_eq!(signature("zip_with"), "(A → B → C) → List A → List B → List C");
        assert_eq!(signature("head"), "List A → Optional A");
        assert_eq!(signature("binary_add_with_carry"), "Boolean → Binary → Binary → Binary");
        assert_eq!(signature("binary_dot_product"), "List Binary → List Binary → Binary");
        assert_eq!(signature("church_compare"), "Church → Church → Comparison");
        assert_eq!(catalogue.entry("no_such_component"), None);
    }

    #[test]
    fn the_catalogue_prints_one_aligned_line_per_component() {
        let (_, catalogue) = catalogue();
        let printed = catalogue.to_string();
        let lines: Vec<&str> = printed.lines().collect();
        assert_eq!(lines.len(), catalogue.entries().len() + 1);
        assert!(lines[0].starts_with("group"));
        assert!(lines[0].ends_with("BLC bits"));
        let width = lines[0].chars().count();
        for line in &lines {
            assert_eq!(line.chars().count(), width, "{line}");
        }
        let not = lines.iter().find(|line| line.contains(" not ")).unwrap();
        let fields: Vec<&str> = not.split_whitespace().collect();
        assert_eq!(fields[..5], ["boolean", "not", "Boolean", "→", "Boolean"]);
    }
}
