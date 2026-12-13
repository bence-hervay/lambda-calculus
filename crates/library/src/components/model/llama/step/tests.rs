//! The step against the forward pass, the loop in a staged run, and the
//! model as a program against the loop run natively.

use std::rc::Rc;

use lambda_reduce::Fuel;

use super::super::{ModelForward, ModelWeights};
use super::checks::{GROUPED, SINGLE, model};
use super::{
    LlamaGeneration, LlamaModel, ProgramError, ProgramOptions, empty_state, natively, program,
    windowed,
};
use crate::components::control::generate::GenerateWindow;
use crate::components::text::blc::BlcStream;
use crate::components::text::token::{
    self, Entry, Rank, Shortcut, Start, Vocabulary, specification,
};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::Encoding;
use crate::evaluation::{ComponentIdentity, Evaluator, HeldName, Stage, Staged};
use crate::number::Natural;
use crate::typed::Typed;
use crate::{StandardLibrary, TokenId};

/// Enough for every run here, reduced whole.
const FUEL: Fuel = Fuel::steps(4_000_000_000);

#[test]
fn the_native_step_is_the_forward_pass_with_its_cache_held_as_a_value() {
    let weights = model(GROUPED, 11);
    let mut forward = ModelForward::new(&weights);
    let mut state = empty_state(&weights);
    for token in [3, 7, 0, 11, 2] {
        let token = TokenId::new(token);
        let scores = forward.step(token).expect("a position inside the context");
        let (next, stepped) = natively(&weights, &state, token);
        assert_eq!(stepped, scores, "{token:?}");
        state = next;
        assert_eq!(state.0, Natural::from(forward.position() as u64));
        for (layer, heads) in state.1.iter().enumerate() {
            for (head, (keys, values)) in heads.iter().enumerate() {
                let cache = forward.cache(layer, head);
                assert_eq!(keys.as_slice(), cache.keys.entries(), "{layer} {head}");
                assert_eq!(values.as_slice(), cache.values.entries(), "{layer} {head}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "a position inside the context of 16")]
fn a_step_past_the_context_is_refused() {
    let weights = model(SINGLE, 7);
    let (_, caches) = empty_state(&weights);
    let _ = natively(&weights, &(Natural::from(16_u64), caches), TokenId::new(0));
}

#[test]
fn a_staged_loop_steps_natively_and_reduces_its_window_as_terms() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), library.store_mut());
    let empty = empty_state(&weights);
    let (count, end) = (Natural::from(9_u64), None);
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 5, 9].map(TokenId::new).into();
    let expected = windowed(
        Rc::clone(&weights),
        empty.clone(),
        count.clone(),
        end,
        size.clone(),
        prompt.clone(),
    )
    .expect("no overflow");
    assert_eq!(expected.len(), 9);
    let stages = [
        (Stage::Descend, Stage::Native),
        (Stage::Descend, Stage::Compare),
        (Stage::Reduce, Stage::Native),
    ];
    for (whole, step) in stages {
        let policy = move |component: &ComponentIdentity| match component.name {
            "model_llama_window" => whole,
            "model_llama_step" => step,
            "generate_window_place" | "generate_window_next" => Stage::Reduce,
            _ => Stage::Native,
        };
        let mut staged = Staged::new(&mut library, policy, FUEL);
        let tokens = staged
            .apply::<GenerateWindow<LlamaGeneration>>((&held, &empty, &count, &end, &size, &prompt))
            .unwrap_or_else(|error| panic!("{whole:?} {step:?}: {error}"));
        assert_eq!(tokens, expected, "{whole:?} {step:?}");
    }
}

/// Twelve tokens, as many as the small models have: two special ones and
/// texts of the bytes ` `, `a`, `b` and `c` and of some pairs of them.
fn vocabulary() -> Vocabulary {
    let text = |bytes: &[u8], rank| Entry::Text { bytes: bytes.to_vec(), rank: Rank::new(rank) };
    let entries = vec![
        Entry::Special(b"<unk>".to_vec()),
        Entry::Special(b"<s>".to_vec()),
        text(b" ", 0),
        text(b"a", 1),
        text(b"b", 2),
        text(b"c", 3),
        text(b" a", 4),
        text(b"ab", 5),
        text(b"ba", 6),
        text(b"c ", 7),
        text(b"abc", 8),
        text(b" b", 9),
    ];
    Vocabulary::new(entries, Start::KnownBytes, Shortcut::Never).expect("a vocabulary")
}

/// The tokens the loop makes natively after `input`, framed as the
/// program frames it.
fn generated_after(
    weights: &Rc<ModelWeights>,
    vocabulary: &Vocabulary,
    options: ProgramOptions,
    input: &[u8],
) -> Vec<TokenId> {
    let mut prompt = vec![options.begin];
    if !input.is_empty() {
        let text: Vec<u8> = b" ".iter().chain(input).copied().collect();
        prompt.extend(specification::encode(vocabulary, &text));
    }
    let size = (Natural::from(options.width), Natural::from(options.keep));
    let count = Natural::from(options.count);
    windowed(Rc::clone(weights), empty_state(weights), count, options.end, size, prompt)
        .expect("no overflow")
}

/// The bytes of those tokens, an empty input's without a leading space.
fn continued(
    weights: &Rc<ModelWeights>,
    vocabulary: &Vocabulary,
    options: ProgramOptions,
    input: &[u8],
) -> Vec<u8> {
    let tokens = generated_after(weights, vocabulary, options, input);
    let bytes = specification::decode_total(vocabulary, &tokens);
    match bytes.strip_prefix(b" ") {
        Some(rest) if input.is_empty() => rest.to_vec(),
        _ => bytes,
    }
}

#[test]
fn a_model_made_a_program_writes_the_continuation_of_its_input() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), library.store_mut());
    let vocabulary = Rc::new(vocabulary());
    let name = HeldName::new("vocabulary");
    let held_vocabulary =
        token::hold(name, Rc::clone(&vocabulary), library.store_mut(), DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let begin = TokenId::new(1);
    let rolling = ProgramOptions { count: 6, end: None, width: 4, keep: 2, begin };
    let third = generated_after(&weights, &vocabulary, rolling, b"ab")[2];
    let ending = ProgramOptions { end: Some(third), ..rolling };
    for options in [rolling, ending] {
        let made = program(&mut library, &held, &held_vocabulary, options).expect("a program");
        let linked = library.link(made.term());
        for input in [b"ab".as_slice(), b"", b"cab a\xFF"] {
            let expected = continued(&weights, &vocabulary, options, input);
            for program in [made.term(), linked.term] {
                let store = library.store_mut();
                let input = BlcStream::encode(&input.to_vec(), store).term();
                let applied = store.app(program, input);
                let output = library.evaluate(Typed::<BlcStream>::assume(applied), FUEL);
                assert_eq!(output, Ok(expected.clone()), "{options:?} {input:?}");
            }
        }
    }
}

#[test]
fn a_window_that_cannot_roll_or_is_wider_than_the_context_makes_no_program() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), weights, library.store_mut());
    let name = HeldName::new("vocabulary");
    let held_vocabulary =
        token::hold(name, Rc::new(vocabulary()), library.store_mut(), DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let options = ProgramOptions { count: 1, end: None, width: 4, keep: 4, begin: TokenId::new(1) };
    let error = program(&mut library, &held, &held_vocabulary, options).unwrap_err();
    assert_eq!(error, ProgramError::KeepNotBelowWidth { keep: 4, width: 4 });
    assert_eq!(
        error.to_string(),
        "a roll keeps 4 tokens of a window of 4, where it must keep fewer"
    );
    let wide = ProgramOptions { width: 17, keep: 0, ..options };
    let error = program(&mut library, &held, &held_vocabulary, wide).unwrap_err();
    assert_eq!(error, ProgramError::WiderThanContext { width: 17, context: 16 });
    assert_eq!(error.to_string(), "a window of 17 positions is wider than the context of 16");
    // The widest window and the most a roll can keep make one.
    let widest = ProgramOptions { width: 16, keep: 15, ..options };
    assert!(program(&mut library, &held, &held_vocabulary, widest).is_ok());
}
