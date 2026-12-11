//! Names for binders that have none.

/// The `rank`-th generated variable name: `a`, `b`, …, `z`, `a1`, `b1`, …
///
/// Printers name binders by how deeply they are nested, so alpha-equivalent
/// terms print identically.
#[must_use]
pub fn default_name(rank: usize) -> String {
    const ALPHABET: &[u8; 26] = b"abcdefghijklmnopqrstuvwxyz";
    let letter = char::from(ALPHABET[rank % ALPHABET.len()]);
    match rank / ALPHABET.len() {
        0 => letter.to_string(),
        round => format!("{letter}{round}"),
    }
}

/// An endless supply of generated names that avoids a set of reserved ones.
pub(super) struct NameSupply<'names> {
    reserved: &'names [&'names str],
    generated: Vec<String>,
    next_rank: usize,
}

impl<'names> NameSupply<'names> {
    pub(super) fn new(reserved: &'names [&'names str]) -> Self {
        Self { reserved, generated: Vec::new(), next_rank: 0 }
    }

    /// The `position`-th generated name that is not reserved.
    pub(super) fn name(&mut self, position: usize) -> &str {
        while self.generated.len() <= position {
            let candidate = default_name(self.next_rank);
            self.next_rank += 1;
            if !self.reserved.contains(&candidate.as_str()) {
                self.generated.push(candidate);
            }
        }
        &self.generated[position]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_names_run_through_the_alphabet_then_add_a_round() {
        assert_eq!(default_name(0), "a");
        assert_eq!(default_name(25), "z");
        assert_eq!(default_name(26), "a1");
        assert_eq!(default_name(27), "b1");
        assert_eq!(default_name(26 * 3 + 2), "c3");
    }

    #[test]
    fn the_supply_skips_reserved_names() {
        let reserved = ["b", "a1", "zero"];
        let mut supply = NameSupply::new(&reserved);
        assert_eq!(supply.name(0), "a");
        assert_eq!(supply.name(1), "c");
        assert_eq!(supply.name(24), "z");
        assert_eq!(supply.name(25), "b1");
        assert_eq!(supply.name(1), "c");
    }
}
