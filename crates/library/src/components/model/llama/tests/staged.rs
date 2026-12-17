//! A step staged: every component against its term and its parts, at every level and position.

use super::*;

#[test]
fn at_every_level_a_step_agrees_with_the_terms_and_with_the_level_below() {
    // Three positions of a drawn model with grouped heads: every vector
    // component reduced and compared; then every one computed by its
    // parts, each part reduced and compared; then the rows computed by
    // theirs, every scalar operation reduced and compared. Each run gives
    // the logits of the native step.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(small(1), 13);
    let tokens = [4, 0, 2];
    let expected = run(&weights, &tokens);
    for compared in 0..3 {
        let policy = move |component: &ComponentIdentity| {
            if level(component.name) < compared { Stage::Descend } else { Stage::Compare }
        };
        let mut staged = Staged::with_observer(&mut library, policy, Compared::default(), FUEL);
        let mut forward = ModelForward::new(&weights);
        for (position, (&token, expected)) in tokens.iter().zip(&expected).enumerate() {
            let logits = forward.step_with(&mut staged, TokenId::new(token));
            assert_eq!(
                logits.as_ref(),
                Ok(expected),
                "compared at {compared}, position {position}"
            );
        }
        let names: Vec<&str> = staged.into_observer().0.into_keys().collect();
        let mut level_names: Vec<&str> = match compared {
            0 => VECTORS.to_vec(),
            1 => [&ROWS[..], &SCALARS[..]].concat(),
            _ => SCALARS.to_vec(),
        };
        if compared == 1 {
            level_names.retain(|name| name != &"model_llama_multiply_add");
        }
        level_names.sort_unstable();
        assert_eq!(names, level_names, "the components compared at {compared}");
    }
}

#[test]
fn every_component_agrees_at_every_position_with_three_heads_reading_one_cache() {
    // Five positions, every component compared at every level: the keys
    // and the values a head reads at the second position and after are
    // the ones the cache kept, read by the term, not only written.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let shape = three_heads_on_one_cache();
    let (layers, heads) = (shape.layers(), shape.heads());
    let weights = model(shape, 17);
    let tokens = [1, 4, 4, 0, 2];
    let expected = run(&weights, &tokens);
    for compared in 0..3 {
        let policy = move |component: &ComponentIdentity| {
            if level(component.name) < compared { Stage::Descend } else { Stage::Compare }
        };
        let mut staged = Staged::with_observer(&mut library, policy, Compared::default(), FUEL);
        let mut forward = ModelForward::new(&weights);
        for (position, (&token, expected)) in tokens.iter().zip(&expected).enumerate() {
            let logits = forward.step_with(&mut staged, TokenId::new(token));
            assert_eq!(
                logits.as_ref(),
                Ok(expected),
                "compared at {compared}, position {position}"
            );
        }
        let counts = staged.into_observer().0;
        if compared == 0 {
            let attended = counts.get("model_llama_attend").copied();
            assert_eq!(
                attended,
                Some(layers * heads * tokens.len()),
                "every head at every position"
            );
        } else {
            assert!(counts.contains_key("model_llama_power"), "the scores' powers compared");
        }
    }
}

#[test]
fn at_the_sizes_of_stories260k_every_component_of_a_block_agrees_with_its_term_and_its_parts() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let shape = Shape::new(STORIES).expect("a shape");
    let widths = Widths::DEFAULT;
    let weights = (shape.width() * (shape.width() + 1)) as u64;
    let mut draws = Draws::new(Pattern::Random(Seed(21)), weights, 4);
    let query = held(drawn(&mut draws, shape.width(), shape.width()));
    let stream = activations(22, shape.width());
    let product = agrees::<Apply>(&mut library, (&query, &stream));
    assert_eq!(product.len(), shape.width());
    let (epsilon, fraction) = (Natural::from(10_u64), widths.norm_reciprocal);
    let places = widths.normalisation_places();
    agrees::<Normalise>(&mut library, (&epsilon, &fraction, &places, &stream));
    let rotary = RotaryTable::new(shape.context(), shape.pairs(), 10_000.0, widths.rotary);
    let row = held(rotary.row(5).to_vec());
    agrees::<Rotate>(&mut library, (&widths.rotary, &row, &product));
    let powers = held(PowerTable::new(widths.exponent, widths.power));
    let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
    let reciprocal = widths.attention_reciprocal_fraction();
    let head = activations(23, shape.head_width());
    let (keys, values) =
        (kept_rows(100, 16, shape.head_width()), kept_rows(200, 16, shape.head_width()));
    let arguments = (&exponent, &powers, &reciprocal, &attended, &head, &keys, &values);
    agrees::<Attend>(&mut library, arguments);
    let gates = held(GateTable::new(widths.gate));
    let (gate, up) = (activations(24, shape.hidden()), activations(25, shape.hidden()));
    agrees::<Gated>(&mut library, (&gates, &widths.hidden_places(), &gate, &up));
    agrees::<Residual>(&mut library, (&stream, &product));
    let logits = activations(26, shape.vocabulary());
    agrees::<Choose>(&mut library, (&logits,));
}

#[test]
fn at_the_sizes_of_smollm2_a_head_and_its_normalisation_agree_with_their_terms_and_parts() {
    // SmolLM2-135M: a width of 576, nine heads of 64.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let widths = Widths::DEFAULT;
    let (width, head_width) = (576, 64);
    let stream = activations(31, width);
    let (epsilon, fraction) = (Natural::from(10_u64), widths.norm_reciprocal);
    let places = widths.normalisation_places();
    agrees::<Normalise>(&mut library, (&epsilon, &fraction, &places, &stream));
    let rotary = RotaryTable::new(16, head_width / 2, 100_000.0, widths.rotary);
    let row = held(rotary.row(15).to_vec());
    agrees::<Rotate>(&mut library, (&widths.rotary, &row, &stream));
    let powers = held(PowerTable::new(widths.exponent, widths.power));
    let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
    let reciprocal = widths.attention_reciprocal_fraction();
    let head = activations(32, head_width);
    let (keys, values) = (kept_rows(300, 16, head_width), kept_rows(400, 16, head_width));
    let arguments = (&exponent, &powers, &reciprocal, &attended, &head, &keys, &values);
    agrees::<Attend>(&mut library, arguments);
}

#[test]
fn a_step_whose_evaluator_fails_changes_nothing() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(small(1), 17);
    let expected = run(&weights, &[3, 1]);
    let mut forward = ModelForward::new(&weights);
    assert_eq!(forward.step(TokenId::new(3)).as_ref(), Ok(&expected[0]));
    // Attention is reduced on too little fuel, after the keys and values
    // of the first block are kept.
    let starved = |component: &ComponentIdentity| {
        if component.name == "model_llama_attend" { Stage::Reduce } else { Stage::Native }
    };
    let mut staged = Staged::new(&mut library, starved, lambda_reduce::Fuel::steps(10));
    let failed = forward.step_with(&mut staged, TokenId::new(1));
    assert!(
        matches!(&failed, Err(StepError::Evaluation(StagedError::Reduction { component, .. })) if component.name == "model_llama_attend"),
        "{failed:?}"
    );
    assert_eq!(forward.position(), 1);
    assert_eq!(forward.cache(0, 0).keys.len(), 1);
    assert_eq!(forward.step(TokenId::new(1)).as_ref(), Ok(&expected[1]));
}

#[test]
fn a_slice_past_the_end_of_a_vector_is_shorter() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (x, cell) = (integers(&[4, -5, 6, -7, 8]), TermCell::new());
    let x = SharedValue::new(&x, &cell);
    assert_eq!(agrees::<Slice>(&mut library, (&1, &2, x)), integers(&[-5, 6]));
    assert_eq!(agrees::<Slice>(&mut library, (&3, &4, x)), integers(&[-7, 8]));
    assert_eq!(agrees::<Slice>(&mut library, (&6, &1, x)), integers(&[]));
}

#[test]
fn a_token_past_the_embedding_looks_up_the_empty_row() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let table = held(EmbeddingTable::new(&[integers(&[1, 2]), integers(&[-3, 4])]));
    assert_eq!(agrees::<Embed>(&mut library, (&table, &1)), integers(&[-3, 4]));
    assert_eq!(agrees::<Embed>(&mut library, (&table, &2)), integers(&[]));
}

#[test]
fn a_session_after_a_step_holds_no_more_for_a_larger_vocabulary() {
    // One step of a model of a small and of a large vocabulary, every
    // application reduced and compared, in a session that compacts at
    // every run: once a last sum has run, the session holds what is live,
    // and the embedding and the classifier, held for one application, are
    // not.
    let mut live = Vec::new();
    for vocabulary in [16, 512] {
        let shape = Shape::new(Sizes {
            width: 16,
            hidden: 24,
            layers: 2,
            heads: 2,
            key_value_heads: 1,
            vocabulary,
            context: 2,
        })
        .expect("a shape");
        let mut draws = Draws::new(Pattern::Random(Seed(29)), 1 << 15, 4);
        let blocks = (0..shape.layers()).map(|_| block(&mut draws, &shape)).collect();
        let classifier = drawn(&mut draws, vocabulary, shape.width());
        let embedding = EmbeddingTable::new(&draws.matrix(vocabulary as u64, shape.width() as u64));
        let epsilon = Natural::from(10_u64);
        let weights =
            ModelWeights::new(shape, Widths::DEFAULT, embedding, blocks, classifier, epsilon, 1e4)
                .expect("weights that fit");
        let expected = run(&weights, &[3]);
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let compare = |_: &ComponentIdentity| Stage::Compare;
        let mut staged = Staged::new(&mut library, compare, FUEL)
            .compacting(lambda_reduce::CompactionPolicy::STRESS);
        let mut forward = ModelForward::new(&weights);
        assert_eq!(forward.step_with(&mut staged, TokenId::new(3)).as_ref(), Ok(&expected[0]));
        let x = vec![Integer::from(1); 2];
        let _ = staged.apply::<Residual>((&x, &x)).expect("a sum");
        live.push(staged.session_size().nodes);
    }
    // The large vocabulary's table alone is more than eight thousand
    // entries.
    assert!(live[1] < live[0] + 2_000, "{live:?}");
}
