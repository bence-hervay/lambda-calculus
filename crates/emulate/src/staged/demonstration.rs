//! The library's transformers staged: the embedding, every block, the
//! unembedding, each a step.

use lambda_library::components::model::transformer::Weights;
use lambda_library::{Components, Library, Natural, SelectionRule};

use super::error::StagedError;
use super::recipe::Recipe;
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
    let (embed_component, unembed_component) =
        (layer.embed::<S, V, T, D>(), layer.unembed::<S, V, T, D>());
    let embed = embed_component
        .apply_to(weights.embedding.clone(), store)
        .apply_to(weights.positions.clone(), store);
    let attention = &components.model.attention;
    let (select_name, select) = match rule {
        SelectionRule::Hard => ("model_select_hard", attention.select_hard::<S, T, K>()),
        SelectionRule::Normalised => {
            ("model_select_normalised", attention.select_normalised::<S, T, K>())
        }
    };
    let block_component = components.model.transformer.block_with::<S, T, D, K, H>();
    let scale = block_component.apply(&select, store).apply_to(S as u64, store);
    let blocks: Vec<_> =
        weights.blocks.iter().map(|block| scale.apply_to(block.clone(), store)).collect();
    let unembed = unembed_component.apply_to(weights.unembedding.clone(), store);
    let library = &*library;
    // The weights of a library model are values of its own, with no file:
    // they enter the journal as values, each kept once.
    let embed_function = |recipe: &mut Recipe<'_>| {
        let component = recipe.component("model_embed", embed_component.term())?;
        let table = recipe.argument(&component, &weights.embedding)?;
        let partial = recipe.apply(component, table);
        let positions = recipe.argument(&partial, &weights.positions)?;
        Ok(recipe.apply(partial, positions))
    };
    let mut sequence = runner.apply(library, Step::Embed, embed_function, &embed, &tokens)?;
    for (block, function) in weights.blocks.iter().zip(&blocks) {
        let block_function = |recipe: &mut Recipe<'_>| {
            let component = recipe.component("model_block_with", block_component.term())?;
            let selection = recipe.component(select_name, select.term())?;
            let partial = recipe.apply(component, selection);
            let size = recipe.argument(&partial, &(S as u64))?;
            let partial = recipe.apply(partial, size);
            let weights = recipe.argument(&partial, block)?;
            Ok(recipe.apply(partial, weights))
        };
        sequence = runner.apply(library, Step::Block, block_function, function, &sequence)?;
    }
    let unembed_function = |recipe: &mut Recipe<'_>| {
        let component = recipe.component("model_unembed", unembed_component.term())?;
        let weights = recipe.argument(&component, &weights.unembedding)?;
        Ok(recipe.apply(component, weights))
    };
    runner.apply(library, Step::Unembed, unembed_function, &unembed, &sequence)
}
