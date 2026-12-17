//! Tokens drawn from the logits by the sampler, natively and as terms.

use super::*;

/// The sampler's table at `temperature`, held with its term built in
/// `library`.
fn sampling_table(library: &mut Library, temperature: f64) -> HeldSamplingTable {
    let options = TableOptions { temperature, ..TableOptions::DEFAULT };
    let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
    let name = HeldName::new("sampling table");
    Sample::hold(name, table, library.store_mut(), DEFAULT_NODE_LIMIT).expect("a small table")
}

/// `count` tokens after `first`, every step's token drawn from its logits
/// by the sampler, through `evaluator`, the generator's state carried
/// from draw to draw.
fn generated<E: Evaluator>(
    evaluator: &mut E,
    weights: &ModelWeights,
    table: &HeldSamplingTable,
    first: u32,
    count: usize,
) -> Result<Vec<u32>, StepError<E::Error>> {
    let mut forward = ModelForward::new(weights);
    let (mut token, mut state) = (first, Natural::from(2_026_u64));
    let mut tokens = Vec::with_capacity(count);
    for _ in 0..count {
        let logits = forward.step_with(evaluator, TokenId::new(token))?;
        let (drawn, after) =
            evaluator.apply::<Sample>((table, &logits, &state)).map_err(StepError::Evaluation)?;
        token = u32::try_from(&drawn).expect("a token of the vocabulary");
        state = after;
        tokens.push(token);
    }
    Ok(tokens)
}

#[test]
fn a_generation_drawn_by_the_sampler_agrees_with_the_terms_at_every_position() {
    // Every component the step applies, and every draw, reduced and
    // compared, the cache read at every position after the first.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(small(1), 21);
    let table = sampling_table(&mut library, 4.0);
    let natively = generated(&mut crate::evaluation::Native, &weights, &table, 3, 4);
    let natively = natively.expect("a native generation");
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let mut staged = Staged::with_observer(&mut library, compare, Compared::default(), FUEL);
    let compared = generated(&mut staged, &weights, &table, 3, 4);
    assert_eq!(compared.as_ref(), Ok(&natively));
    let draws = staged.into_observer().0.get("sample_logits").copied();
    assert_eq!(draws, Some(4), "every draw compared");
}

#[test]
fn a_token_is_drawn_from_logits_of_the_size_of_stories260k_as_the_sampler_draws_it() {
    // 512 logits spread over sixteen nats, at eight bits after the point,
    // drawn at two temperatures from two states.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut draws = Draws::new(Pattern::Random(Seed(260)), 1_000, 13);
    let logits = draws.vector(512);
    for temperature in [0.5, 1.0] {
        let table = sampling_table(&mut library, temperature);
        for state in [Natural::from(1_u64), Natural::from(987_654_321_u64)] {
            let expected = native::<Sample>((&table, &logits, &state));
            let mut compared =
                Staged::new(&mut library, |_: &ComponentIdentity| Stage::Compare, FUEL);
            let drawn = compared.apply::<Sample>((&table, &logits, &state));
            assert_eq!(drawn, Ok(expected), "at the temperature {temperature}");
        }
    }
}

#[test]
fn a_sampling_table_too_large_for_its_limit_builds_nothing() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let table = SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).unwrap();
    let nodes = library.store().len();
    let name = HeldName::new("sampling table");
    let refused = Sample::hold(name, table, library.store_mut(), NodeLimit::nodes(10));
    assert!(matches!(refused, Err(TableTooLarge { .. })));
    assert_eq!(library.store().len(), nodes, "nothing built");
}
