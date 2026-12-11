//! Names for binders that have none.

/// The number of letters a generated name can start with.
const LETTERS: u64 = 26;

/// The `rank`-th generated variable name: `a`, `b`, …, `z`, `a1`, `b1`, …
///
/// Printers name binders by how deeply they are nested, so alpha-equivalent
/// terms print identically.
#[must_use]
pub fn default_name(rank: usize) -> String {
    const ALPHABET: &[u8; LETTERS as usize] = b"abcdefghijklmnopqrstuvwxyz";
    let letter = char::from(ALPHABET[rank % ALPHABET.len()]);
    match rank / ALPHABET.len() {
        0 => letter.to_string(),
        round => format!("{letter}{round}"),
    }
}

/// The rank of a generated name: the inverse of [`default_name`], and `None`
/// for every text that is no generated name.
fn rank_of(name: &str) -> Option<u64> {
    let letter = name.bytes().next().filter(u8::is_ascii_lowercase)?;
    let digits = &name[1..];
    let round: u64 = if digits.is_empty() {
        0
    } else {
        // A round is written without leading zeros and round zero is not
        // written at all, so neither `a0` nor `a01` is a generated name.
        let well_formed =
            !digits.starts_with('0') && digits.bytes().all(|digit| digit.is_ascii_digit());
        if !well_formed {
            return None;
        }
        digits.parse().ok()?
    };
    round.checked_mul(LETTERS)?.checked_add(u64::from(letter - b'a'))
}

/// The ranks whose generated names are taken, because the caller gave those
/// names to free variables.
#[derive(Clone, Debug, Default)]
struct ReservedRanks {
    /// In ascending order, each once.
    ranks: Vec<u64>,
}

impl ReservedRanks {
    /// The ranks of those of `names` that are generated names.
    fn of(names: &[&str]) -> Self {
        let mut ranks: Vec<u64> = names.iter().filter_map(|name| rank_of(name)).collect();
        ranks.sort_unstable();
        ranks.dedup();
        Self { ranks }
    }

    fn contains(&self, rank: u64) -> bool {
        self.ranks.binary_search(&rank).is_ok()
    }

    /// How many reserved ranks lie below `rank`.
    fn below(&self, rank: u64) -> u64 {
        self.ranks.partition_point(|&reserved| reserved < rank) as u64
    }

    /// The positions in a supply at which names grow longer.
    ///
    /// Generated names grow by one digit at the ranks 26, 260, 2600 and so
    /// on, and the name of a rank stands that many places into the supply
    /// less the reserved ranks below it.
    fn length_steps(&self) -> Vec<u64> {
        let mut steps = Vec::new();
        let mut rank = LETTERS;
        loop {
            steps.push(rank - self.below(rank));
            match rank.checked_mul(10) {
                Some(next) => rank = next,
                None => return steps,
            }
        }
    }
}

/// An endless supply of generated names that avoids a set of reserved ones.
pub(super) struct NameSupply {
    reserved: ReservedRanks,
    generated: Vec<String>,
    next_rank: u64,
}

impl NameSupply {
    pub(super) fn new(reserved: &[&str]) -> Self {
        Self { reserved: ReservedRanks::of(reserved), generated: Vec::new(), next_rank: 0 }
    }

    /// The positions at which the names of this supply grow longer, in
    /// ascending order: the name at position `p` is one byte long plus one
    /// byte for every entry that is at most `p`.
    pub(super) fn length_steps(&self) -> Vec<u64> {
        self.reserved.length_steps()
    }

    /// The `position`-th generated name that is not reserved.
    pub(super) fn name(&mut self, position: usize) -> &str {
        while self.generated.len() <= position {
            let rank = self.next_rank;
            self.next_rank += 1;
            if !self.reserved.contains(rank) {
                let rank = usize::try_from(rank).expect("more names than memory could hold");
                self.generated.push(default_name(rank));
            }
        }
        &self.generated[position]
    }
}

#[cfg(test)]
pub(super) mod testing {
    use super::default_name;

    /// The `position`-th generated name that is not among `reserved`, found
    /// by trying every name in turn: what a supply has to hand out.
    pub(in crate::named) fn nth_unreserved_name(reserved: &[&str], position: usize) -> String {
        (0..)
            .map(default_name)
            .filter(|candidate| !reserved.contains(&candidate.as_str()))
            .nth(position)
            .expect("the names never run out")
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::testing::nth_unreserved_name;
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

    #[test]
    fn every_generated_name_has_its_rank_back() {
        for rank in (0..3_000).chain([26_000, 259_999, 260_000, 1 << 40]) {
            assert_eq!(rank_of(&default_name(rank)), Some(rank as u64), "rank {rank}");
        }
    }

    #[test]
    fn only_generated_names_have_a_rank() {
        let others = [
            "",
            "A",
            "a0",
            "a01",
            "a00",
            "aa",
            "a1b",
            "a-1",
            "a+1",
            "a 1",
            "1",
            "1a",
            "_",
            "a'",
            "ä",
            "λ",
            "a1 ",
            " a",
            "a99999999999999999999999999",
            "z709490156681136601",
        ];
        for other in others {
            assert_eq!(rank_of(other), None, "{other:?}");
        }
        // The largest rank there is, and the name after it.
        assert_eq!(rank_of("p709490156681136600"), Some(u64::MAX));
        assert_eq!(rank_of("q709490156681136600"), None);
    }

    #[test]
    fn names_grow_where_the_rounds_gain_a_digit() {
        let steps = ReservedRanks::default().length_steps();
        assert_eq!(steps[..4], [26, 260, 2_600, 26_000]);
        assert_eq!(steps.len(), 18);
        assert!(steps.is_sorted());
        for (digits, &step) in steps.iter().enumerate().take(5) {
            let step = usize::try_from(step).unwrap();
            assert_eq!(default_name(step - 1).len(), digits + 1);
            assert_eq!(default_name(step).len(), digits + 2);
        }
        // Reserved names move the steps towards the front, once each.
        let reserved = ReservedRanks::of(&["c", "a", "c", "b1", "x", "z9", "a10", "not_generated"]);
        assert_eq!(reserved.length_steps()[..3], [26 - 3, 260 - 5, 2_600 - 6]);
    }

    proptest! {
        #[test]
        fn a_text_with_a_rank_is_the_generated_name_of_that_rank(name in "[a-c][0-9]{0,3}|[a-zA-Z0-9_']{0,3}") {
            if let Some(rank) = rank_of(&name) {
                prop_assert_eq!(default_name(usize::try_from(rank).unwrap()), name);
            }
        }

        #[test]
        fn the_supply_hands_out_the_names_that_are_not_reserved(
            reserved in proptest::collection::vec("[a-z]|[a-e][1-3]|[a-z]{2}|a0|b01", 0..40),
            position in 0_usize..120,
        ) {
            let reserved: Vec<&str> = reserved.iter().map(String::as_str).collect();
            let mut supply = NameSupply::new(&reserved);
            prop_assert_eq!(supply.name(position), nth_unreserved_name(&reserved, position));
        }
    }
}
