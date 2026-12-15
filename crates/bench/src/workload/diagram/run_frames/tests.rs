use super::*;

/// A llama of the smallest sizes that still has every part.
const SMALL: Sizes = Sizes {
    width: 8,
    hidden: 12,
    layers: 1,
    heads: 2,
    key_value_heads: 1,
    vocabulary: 512,
    context: 64,
};

#[test]
fn two_passes_draw_the_same_frames_and_count_what_they_drew() {
    let frames = RunFrames::of_model(SMALL, Size::new(2)).unwrap();
    let first = frames.draw().unwrap();
    let second = frames.draw().unwrap();
    assert_eq!(first.digest, second.digest);
    assert_eq!(first.counts, second.counts);
    assert_eq!(first.counts.get(Counter::Frames), Some(2));
    let pixels = 2 * u64::from(FRAME_WIDTH) * u64::from(FRAME_HEIGHT);
    assert_eq!(first.counts.get(Counter::Pixels), Some(pixels));
    assert!(first.counts.get(Counter::Segments).is_some_and(|segments| segments > 0));
    assert!(first.counts.get(Counter::FormNodes).is_some_and(|nodes| nodes > 0));
}

#[test]
fn a_size_past_the_most_frames_is_refused() {
    let past = Size::new(MAXIMUM_FRAMES.get() + 1);
    assert!(matches!(problems(past), Err(WorkloadError::SizeTooLarge { .. })));
}

#[test]
fn a_pass_that_draws_other_frames_than_the_first_fails() {
    let frames = RunFrames::of_model(SMALL, Size::new(1)).unwrap();
    frames.digest.set(Some(FramesDigest(0)));
    let FramesFailed(message) = frames.draw().unwrap_err();
    assert!(message.starts_with("the frames came to 0x"), "{message}");
    assert!(message.ends_with("those of the first pass to 0x0"), "{message}");
}

#[test]
fn a_value_is_marked_only_with_as_many_distinct_nodes_as_a_film_marks() {
    let mut store = TermStore::new();
    // `λf x. fⁿ x` has n + 4 distinct nodes: the two variables, the n
    // applications and the two abstractions.
    let numeral = |store: &mut TermStore, n: usize| {
        let (f, x) = (store.var(lambda_term::Index::new(1)), store.var(lambda_term::Index::ZERO));
        let mut body = x;
        for _ in 0..n {
            body = store.app(f, body);
        }
        let inner = store.abs(body);
        store.abs(inner)
    };
    let small = numeral(&mut store, MARKED_NODES - 5);
    let large = numeral(&mut store, MARKED_NODES - 4);
    assert!(!is_marked(&store, small));
    assert!(is_marked(&store, large));
}
