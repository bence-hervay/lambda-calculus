//! The library's transformers staged: the embedding, every block, the
//! unembedding, each a step.

use lambda_library::components::model::transformer::Weights;
use lambda_library::{Components, Library, Natural, SelectionRule};

use super::error::StagedError;
use super::runner::Runner;
use super::step::Step;

/// The tokens a library transformer of scale `S` chooses at every
/// position, staged: [`Step::Embed`] applied to the tokens, a
/// [`Step::Block`] for every block, then [`Step::Unembed`], each step the
/// library's component applied to its weights and to what the step before
/// made. With every step reduced, this is the normal form of
/// `model_forward_hard` (or `_normalised`) applied to the same arguments,
/// reached one component at a time.
///
/// # Errors
///
/// Fails where a step of `runner` fails.
pub fn forward<
    const S: usize,
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
>(
    runner: &mut Runner,
    library: &mut Library,
    components: &Components,
    rule: SelectionRule,
    weights: &Weights<V, T, D, K, H>,
    tokens: [Natural; T],
) -> Result<[Natural; T], StagedError> {
    let store = library.store_mut();
    let layer = &components.model.layer;
    let embed = layer
        .embed::<S, V, T, D>()
        .apply_to(weights.embedding.clone(), store)
        .apply_to(weights.positions.clone(), store);
    let attention = &components.model.attention;
    let select = match rule {
        SelectionRule::Hard => attention.select_hard::<S, T, K>(),
        SelectionRule::Normalised => attention.select_normalised::<S, T, K>(),
    };
    let block_with =
        components.model.transformer.block_with::<S, T, D, K, H>().apply(&select, store);
    let scale = block_with.apply_to(S as u64, store);
    let blocks: Vec<_> =
        weights.blocks.iter().map(|block| scale.apply_to(block.clone(), store)).collect();
    let unembed = layer.unembed::<S, V, T, D>().apply_to(weights.unembedding.clone(), store);
    let store = library.store();
    let mut sequence = runner.apply(store, Step::Embed, &embed, &tokens)?;
    for block in &blocks {
        sequence = runner.apply(store, Step::Block, block, &sequence)?;
    }
    runner.apply(store, Step::Unembed, &unembed, &sequence)
}
