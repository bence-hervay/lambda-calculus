//! The forward pass, one position at a time, with the cache of keys and values.

use super::*;

#[test]
fn a_token_past_the_vocabulary_or_past_the_context_changes_nothing() {
    let weights = model(small(1), 3);
    let mut forward = ModelForward::new(&weights);
    let first = forward.step(TokenId::new(2)).expect("a step");
    let past = forward.step(TokenId::new(5));
    assert_eq!(past, Err(ForwardError::TokenOutOfRange { token: TokenId::new(5), vocabulary: 5 }));
    assert_eq!(forward.position(), 1);
    for token in [0, 1, 4] {
        forward.step(TokenId::new(token)).expect("a step");
    }
    assert_eq!(forward.step(TokenId::new(0)), Err(ForwardError::ContextFull { context: 4 }));
    forward.reset();
    assert_eq!(forward.step(TokenId::new(2)), Ok(first));
}

#[test]
fn a_later_position_reads_the_earlier_ones() {
    let weights = model(small(1), 5);
    let [_, after_zero] = <[_; 2]>::try_from(run(&weights, &[0, 3])).unwrap();
    let [_, after_one] = <[_; 2]>::try_from(run(&weights, &[1, 3])).unwrap();
    assert_ne!(after_zero, after_one);
}

#[test]
fn a_key_value_head_shared_by_a_group_is_a_copy_of_it_for_every_head() {
    // The same model with one key-value head for both query heads, and
    // with a copy of its key and value rows for each.
    for seed in [7, 8, 9] {
        let shared = model(small(1), seed);
        let copies = |matrix: &WeightMatrix| {
            let (rows, multipliers): (Vec<_>, Vec<_>) = matrix
                .rows_with_multipliers()
                .map(|(row, multiplier)| (row.integers(), multiplier.clone()))
                .unzip();
            WeightMatrix::new(twice(rows), twice(multipliers)).expect("a matrix")
        };
        let layers = shared
            .layers()
            .iter()
            .map(|layer| LayerWeights {
                key: copies(layer.key.value()),
                value: copies(layer.value.value()),
                ..unheld(layer)
            })
            .collect();
        let embedding: Vec<Vec<Integer>> =
            (0..5).map(|token| shared.embedding(TokenId::new(token))).collect();
        let embedding = EmbeddingTable::new(&embedding);
        let apart = ModelWeights::new(
            small(2),
            Widths::DEFAULT,
            embedding,
            layers,
            shared.classifier().value().clone(),
            shared.epsilon().clone(),
            10_000.0,
        )
        .expect("weights that fit");
        let tokens = [4, 0, 2, 2];
        assert_eq!(run(&shared, &tokens), run(&apart, &tokens), "seed {seed}");
    }
}

#[test]
fn the_components_applied_one_at_a_time_compute_the_model() {
    // Every quantity of three positions of a drawn model with grouped
    // heads, each computed by one application of a component's term to
    // the values the ones before computed, as the emulator runs them.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let llama = components.model.llama;
    let weights = model(small(1), 11);
    let (shape, widths) = (*weights.shape(), *weights.widths());
    let head_width = shape.head_width();
    let mut forward = ModelForward::new(&weights);
    let mut kept: Vec<(Rows, Rows)> = vec![(Vec::new(), Vec::new()); shape.layers()];
    for (position, token) in [4, 0, 2].into_iter().enumerate() {
        let store = library.store_mut();
        let normalise = llama
            .normalise()
            .apply_to(weights.epsilon().clone(), store)
            .apply_to(widths.norm_reciprocal, store)
            .apply_to(widths.normalisation_places(), store);
        let attend = llama
            .attend()
            .apply_to(widths.exponent_places(), store)
            .apply_to(weights.powers().value().clone(), store)
            .apply_to(widths.attention_reciprocal_fraction(), store)
            .apply_to(widths.attended_places(), store);
        let rotate = llama
            .rotate()
            .apply_to(widths.rotary, store)
            .apply_to(weights.rotary_row(position).value().clone(), store);
        let gated = llama
            .gated()
            .apply_to(weights.gates().value().clone(), store)
            .apply_to(widths.hidden_places(), store);
        let mut stream = weights.embedding(TokenId::new(token));
        let run = |library: &mut Library,
                   function: &Specified<_>,
                   argument: Vec<Integer>|
         -> Vec<Integer> {
            let applied = function.apply_to(argument, library.store_mut());
            reduced(library, &applied)
        };
        for (layer, (keys, values)) in weights.layers().iter().zip(&mut kept) {
            let normalised = run(&mut library, &normalise, stream.clone());
            let product = |library: &mut Library, matrix: &WeightMatrix, x: &[Integer]| {
                let applied = llama
                    .apply()
                    .apply_to(matrix.clone(), library.store_mut())
                    .apply_to(x.to_vec(), library.store_mut());
                reduced(library, &applied)
            };
            let query = product(&mut library, layer.query.value(), &normalised);
            let query = run(&mut library, &rotate, query);
            let key = product(&mut library, layer.key.value(), &normalised);
            keys.push(run(&mut library, &rotate, key));
            values.push(product(&mut library, layer.value.value(), &normalised));
            let mut received = Vec::new();
            for head in 0..shape.heads() {
                let offset = (head / shape.group()) * head_width;
                let part = |rows: &[Vec<Integer>]| -> Vec<Vec<Integer>> {
                    rows.iter().map(|row| row[offset..][..head_width].to_vec()).collect()
                };
                let store = library.store_mut();
                let applied = attend
                    .apply_to(query[head * head_width..][..head_width].to_vec(), store)
                    .apply_to(part(keys), store)
                    .apply_to(part(values), store);
                received.extend(reduced(&mut library, &applied));
            }
            let added = product(&mut library, layer.output.value(), &received);
            let residual = |library: &mut Library, stream: Vec<Integer>, added: Vec<Integer>| {
                let store = library.store_mut();
                let applied = llama.residual().apply_to(stream, store).apply_to(added, store);
                reduced(library, &applied)
            };
            stream = residual(&mut library, stream, added);
            let normalised = run(&mut library, &normalise, stream.clone());
            let gate = product(&mut library, layer.gate.value(), &normalised);
            let up = product(&mut library, layer.up.value(), &normalised);
            let store = library.store_mut();
            let hidden = gated.apply_to(gate, store).apply_to(up, store);
            let hidden = reduced(&mut library, &hidden);
            let added = product(&mut library, layer.down.value(), &hidden);
            stream = residual(&mut library, stream, added);
        }
        let normalised = run(&mut library, &normalise, stream);
        let store = library.store_mut();
        let classifier = weights.classifier().value().clone();
        let logits = llama.apply().apply_to(classifier, store).apply_to(normalised, store);
        let logits = reduced(&mut library, &logits);
        assert_eq!(Ok(logits.clone()), forward.step(TokenId::new(token)), "position {position}");
        let choice = llama.choose().apply_to(logits.clone(), library.store_mut());
        assert_eq!(reduced(&mut library, &choice), choose(&logits));
    }
}
