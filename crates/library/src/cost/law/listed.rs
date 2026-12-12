//! The laws of a group, as the library lists them.

use std::collections::HashMap;

use super::Law;

/// A law with the group that states it and a key that tells it from the
/// other laws of that group, as
/// [`Components::laws`](crate::Components::laws) lists it.
#[derive(Clone, Debug)]
pub struct ListedLaw {
    /// The family of the group.
    pub family: &'static str,
    /// The name of the group.
    pub group: &'static str,
    /// What tells the law from the other laws of its group: see
    /// [`list`](Self::list).
    pub key: String,
    /// The law.
    pub law: Law,
}

impl ListedLaw {
    /// The laws of one group, in their order, each with its key.
    ///
    /// The key of a law is its [name](Law::name). A group that splits a
    /// law by pattern states it under one name several times; each of
    /// those is keyed by the first pattern it is measured on as well, and
    /// should that not tell two of them apart either, by a count from 1
    /// among the laws that share the key.
    ///
    /// ```
    /// use lambda_library::StandardLibrary;
    ///
    /// let StandardLibrary { components, .. } = StandardLibrary::new();
    /// let laws = components.laws();
    /// let keys: Vec<&str> = laws
    ///     .iter()
    ///     .filter(|listed| listed.law.name() == "binary_multiply x x")
    ///     .map(|listed| listed.key.as_str())
    ///     .collect();
    /// assert_eq!(
    ///     keys,
    ///     [
    ///         "binary_multiply x x on ones(k)",
    ///         "binary_multiply x x on power(k)",
    ///         "binary_multiply x x on alternating(k)",
    ///     ]
    /// );
    /// let add = laws.iter().find(|listed| listed.law.name() == "binary_add x x (2k bits)").unwrap();
    /// assert_eq!(
    ///     (add.family, add.group, add.key.as_str()),
    ///     ("natural", "binary", "binary_add x x (2k bits)")
    /// );
    /// ```
    #[must_use]
    pub fn list(family: &'static str, group: &'static str, laws: Vec<Law>) -> Vec<Self> {
        let named = occurrences(laws.iter().map(|law| law.name().to_owned()));
        let keys: Vec<String> = laws
            .iter()
            .map(|law| match (named[law.name()], law.patterns().first()) {
                (2.., Some(pattern)) => format!("{} on {pattern}", law.name()),
                _ => law.name().to_owned(),
            })
            .collect();
        let keyed = occurrences(keys.iter().cloned());
        let mut counted: HashMap<String, usize> = HashMap::new();
        laws.into_iter()
            .zip(keys)
            .map(|(law, key)| {
                let key = if keyed[&key] > 1 {
                    let count = counted.entry(key.clone()).or_default();
                    *count += 1;
                    format!("{key} #{count}")
                } else {
                    key
                };
                Self { family, group, key, law }
            })
            .collect()
    }
}

/// How often each string occurs.
fn occurrences(strings: impl Iterator<Item = String>) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for string in strings {
        *counts.entry(string).or_default() += 1;
    }
    counts
}
