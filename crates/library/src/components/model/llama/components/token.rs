//! The next token drawn at random, by the control family's sampler.

use lambda_term::TermStore;

use crate::components::control::sample::{SamplingTable, TableTooLarge};
use crate::cost::NodeLimit;
use crate::evaluation::{Built, Component, Evaluator, Held, HeldName, HeldTerm, Passed};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{List, Pair, Signed, Trie};

/// The term of a [`SamplingTable`]: its length and a trie from a distance
/// below the greatest logit to a weight.
pub type SamplingTerm = Pair<Binary, Trie<Binary>>;

/// A sampling table held under its name, with its term built once.
pub type HeldSamplingTable = HeldTerm<SamplingTable, SamplingTerm>;

/// `sample_logits table logits state`: the token drawn from `logits` by
/// the weights of `table`, and the state of the generator after, as
/// [`SamplingTable::draw`] draws them. The table's term is built once, by
/// [`Sample::hold`].
pub struct Sample;

impl Sample {
    /// `table` held as `name`, its term built in `store`.
    ///
    /// # Errors
    ///
    /// Fails with [`TableTooLarge`], having built nothing, if the term
    /// would add more than `limit` nodes.
    pub fn hold(
        name: HeldName,
        table: SamplingTable,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<HeldSamplingTable, TableTooLarge> {
        let term = table.term(store, limit)?.term();
        Ok(HeldTerm::new(Held::new(name, table), term, store))
    }
}

impl Component for Sample {
    const NAME: &'static str = "sample_logits";
    type Arguments = (Built<SamplingTable, SamplingTerm>, List<Signed>, Binary);
    type Result = Pair<Binary, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, logits, state): Passed<'_, Self>,
    ) -> Result<(Natural, Natural), E::Error> {
        let drawn = table.value().draw(logits, state.clone());
        Ok((drawn.index, drawn.state))
    }
}
