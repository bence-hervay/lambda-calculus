//! The components of the standard library as the command line writes
//! them, for tests that run real programs.
//!
//! [`LINKED_COMPONENTS`] is `corpus/library/linked-components.tsv`: a line
//! for every component of `lambda_library` whose linked term is at most
//! [`LARGEST_TERM`] bytes long, in the order `lambda library list` gives
//! them, of three fields separated by tabs, the name, the type and the
//! linked term in named text, as `lambda library show --linked` writes it.
//! The reduction campaign applies them to arguments of their types; a test
//! of the command line fails when the file is no longer what the command
//! writes, and says how to write it again.

/// The longest linked term the file holds, in bytes of named text. The
/// components above it are whole models and the float formats they compute
/// in, a few hundred kilobytes each: together most of the bytes, and
/// programs that no campaign runs to the end.
pub const LARGEST_TERM: usize = 16_384;

/// Every component whose linked term is at most [`LARGEST_TERM`] bytes:
/// name, type and linked term, separated by tabs, a component a line.
pub const LINKED_COMPONENTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/library/linked-components.tsv"
));

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn every_line_is_a_component_named_once_with_a_type_and_a_term() {
        let mut names = HashSet::new();
        for line in LINKED_COMPONENTS.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 3, "{line}");
            assert!(fields.iter().all(|field| !field.is_empty()), "{line}");
            assert!(names.insert(fields[0]), "{} appears twice", fields[0]);
            assert!(fields[2].len() <= LARGEST_TERM, "{} is too long", fields[0]);
        }
        assert!(names.contains("church_add"));
    }
}
