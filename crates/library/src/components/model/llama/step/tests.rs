//! The step against the forward pass, the loops in a staged run, a seed
//! that draws the same tokens natively and as terms across rolls, the
//! loops that show their text, and the model as a program against the
//! loop run natively.

use std::rc::Rc;

use lambda_reduce::Fuel;

use super::super::components::Sample;
use super::super::{ModelForward, ModelWeights};
use super::checks::{GROUPED, SINGLE, model, table};
use super::{
    EntryValue, LlamaGeneration, LlamaModel, ProgramError, ProgramOptions, drawn, natively,
    program, shown_program, windowed,
};
use crate::components::control::generate::window_tests::{Bytes, separated};
use crate::components::control::generate::{
    GenerateWindow, GenerateWindowDrawn, GenerateWindowDrawnShown, GenerateWindowShown, HeldShow,
};
use crate::components::text::blc::BlcStream;
use crate::components::text::token::{
    self, Entry, Rank, Shortcut, Start, Vocabulary, specification,
};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::Encoding;
use crate::evaluation::{ComponentIdentity, Evaluator, HeldName, Stage, Staged};
use crate::number::Natural;
use crate::typed::{Byte, List, Typed};
use crate::{StandardLibrary, TokenId};

/// Enough for every run here, reduced whole.
const FUEL: Fuel = Fuel::steps(4_000_000_000);

#[test]
fn the_native_step_is_the_forward_pass_with_its_cache_held_as_a_log() {
    let weights = model(GROUPED, 11);
    let mut forward = ModelForward::new(&weights);
    let mut log: Vec<EntryValue> = Vec::new();
    for token in [3, 7, 0, 11, 2] {
        let token = TokenId::new(token);
        let scores = forward.step(token).expect("a position inside the context");
        let (entry, stepped) = natively(&weights, &log, token);
        assert_eq!(stepped, scores, "{token:?}");
        log.push(entry);
        assert_eq!(log.len(), forward.position());
        for (layer, heads) in log[0].iter().enumerate() {
            for head in 0..heads.len() {
                let cache = forward.cache(layer, head);
                let keys: Vec<_> = log.iter().map(|entry| entry[layer][head].0.clone()).collect();
                let values: Vec<_> = log.iter().map(|entry| entry[layer][head].1.clone()).collect();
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
    let (entry, _) = natively(&weights, &[], TokenId::new(0));
    let _ = natively(&weights, &vec![entry; 16], TokenId::new(0));
}

#[test]
fn a_staged_loop_steps_natively_and_reduces_its_window_as_terms() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), library.store_mut());
    let (count, end) = (Natural::from(9_u64), None);
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 5, 9].map(TokenId::new).into();
    let expected = windowed(Rc::clone(&weights), count.clone(), end, size.clone(), prompt.clone())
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
            .apply::<GenerateWindow<LlamaGeneration>>((&held, &count, &end, &size, &prompt))
            .unwrap_or_else(|error| panic!("{whole:?} {step:?}: {error}"));
        assert_eq!(tokens, expected, "{whole:?} {step:?}");
    }
}

#[test]
fn a_seed_draws_the_same_tokens_natively_and_as_terms_across_rolls() {
    // Three tokens of prompt and nine put out in four positions that keep
    // two: the window rolls four times, and the generator goes on.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), library.store_mut());
    let sampling = table();
    let specified = sampling.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("a table");
    let meaning = specified.reference().expect("a table's meaning").clone();
    let name = HeldName::new("sampling");
    let held_table = Sample::hold(name, sampling, library.store_mut(), DEFAULT_NODE_LIMIT)
        .expect("a table within the limit");
    let (count, end) = (Natural::from(9_u64), None);
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 5, 9].map(TokenId::new).into();
    let from = |seed: u64| {
        let (count, size, prompt) = (count.clone(), size.clone(), prompt.clone());
        drawn(Rc::clone(&weights), meaning.clone(), Natural::from(seed), count, end, size, prompt)
            .expect("no overflow")
    };
    let expected = from(2_026);
    assert_eq!(expected.len(), 9);
    let chosen = windowed(Rc::clone(&weights), count.clone(), end, size.clone(), prompt.clone())
        .expect("no overflow");
    assert_ne!(expected, chosen, "the draws are spread");
    assert_ne!(expected, from(7), "another seed draws other tokens");
    let seed = Natural::from(2_026_u64);
    let stages = [
        (Stage::Native, Stage::Native, Stage::Native),
        (Stage::Descend, Stage::Native, Stage::Compare),
        (Stage::Descend, Stage::Compare, Stage::Native),
        (Stage::Reduce, Stage::Native, Stage::Native),
    ];
    for (whole, step, draw) in stages {
        let policy = move |component: &ComponentIdentity| match component.name {
            "model_llama_drawn" => whole,
            "model_llama_step" => step,
            "sample_logits" => draw,
            "generate_window_place" | "generate_window_next" => Stage::Reduce,
            _ => Stage::Native,
        };
        let mut staged = Staged::new(&mut library, policy, FUEL);
        let tokens = staged
            .apply::<GenerateWindowDrawn<LlamaGeneration>>((
                &held,
                &held_table,
                &seed,
                &count,
                &end,
                &size,
                &prompt,
            ))
            .unwrap_or_else(|error| panic!("{whole:?} {step:?} {draw:?}: {error}"));
        assert_eq!(tokens, expected, "{whole:?} {step:?} {draw:?}");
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
    windowed(Rc::clone(weights), count, options.end, size, prompt).expect("no overflow")
}

/// The input and the bytes of those tokens: what the loop shows.
fn shown_text(
    weights: &Rc<ModelWeights>,
    vocabulary: &Vocabulary,
    options: ProgramOptions,
    input: &[u8],
) -> Vec<u8> {
    let tokens = generated_after(weights, vocabulary, options, input);
    [input.to_vec(), specification::decode_total(vocabulary, &tokens)].concat()
}

/// What the program writes: what the loop shows, an empty input's without
/// a leading space.
fn continued(
    weights: &Rc<ModelWeights>,
    vocabulary: &Vocabulary,
    options: ProgramOptions,
    input: &[u8],
) -> Vec<u8> {
    let bytes = shown_text(weights, vocabulary, options, input);
    match bytes.strip_prefix(b" ") {
        Some(rest) if input.is_empty() => rest.to_vec(),
        _ => bytes,
    }
}

#[test]
fn a_model_made_a_program_writes_its_input_and_its_continuation() {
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

#[test]
fn a_program_shown_on_a_list_of_bytes_ends_in_what_the_program_writes() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), library.store_mut());
    let vocabulary = Rc::new(vocabulary());
    let name = HeldName::new("vocabulary");
    let held_vocabulary =
        token::hold(name, Rc::clone(&vocabulary), library.store_mut(), DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let sink = separated(&mut library, b"");
    let options = ProgramOptions { count: 6, end: None, width: 4, keep: 2, begin: TokenId::new(1) };
    let written = program(&mut library, &held, &held_vocabulary, options).expect("a program");
    let shown =
        shown_program::<Bytes>(&mut library, &held, &held_vocabulary, &sink, &Vec::new(), options)
            .expect("a program");
    for input in [b"ab".as_slice(), b"", b"cab a\xFF"] {
        let expected = shown_text(&weights, &vocabulary, options, input);
        let store = library.store_mut();
        let encoded = BlcStream::encode(&input.to_vec(), store).term();
        let applied = store.app(shown.term(), encoded);
        let last = library.evaluate(Typed::<List<Byte>>::assume(applied), FUEL);
        assert_eq!(last.as_ref(), Ok(&expected), "{input:?}");
        let store = library.store_mut();
        let applied = store.app(written.term(), encoded);
        let output = library.evaluate(Typed::<BlcStream>::assume(applied), FUEL);
        // The bytes written are those shown, but for a leading space an
        // empty input's continuation loses.
        let written = continued(&weights, &vocabulary, options, input);
        let lost = if input.is_empty() { expected.strip_prefix(b" ") } else { None };
        assert_eq!(written, lost.unwrap_or(&expected), "{input:?}");
        assert_eq!(output, Ok(written), "{input:?}");
    }
}

#[test]
fn a_loop_shows_the_tokens_it_puts_out_natively_and_as_terms() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Rc::new(model(SINGLE, 7));
    let held = LlamaModel::hold(HeldName::new("model"), Rc::clone(&weights), library.store_mut());
    let vocabulary = Rc::new(vocabulary());
    let name = HeldName::new("vocabulary");
    let held_vocabulary =
        token::hold(name, Rc::clone(&vocabulary), library.store_mut(), DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let sink = separated(&mut library, b"/");
    let show = HeldShow::<Bytes>::new(HeldName::new("show"), held_vocabulary, sink, &mut library);
    let sampling = table();
    let specified = sampling.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("a table");
    let meaning = specified.reference().expect("a table's meaning").clone();
    let held_table =
        Sample::hold(HeldName::new("sampling"), sampling, library.store_mut(), DEFAULT_NODE_LIMIT)
            .expect("a table within the limit");
    let (count, end) = (Natural::from(9_u64), None);
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let prompt: Vec<TokenId> = [1, 5, 9].map(TokenId::new).into();
    let first = b"Hi".to_vec();
    let text = |tokens: &[TokenId]| {
        tokens.iter().fold(first.clone(), |mut text, &token| {
            text.push(b'/');
            text.extend(specification::decode_total(&vocabulary, &[token]));
            text
        })
    };
    let chosen = windowed(Rc::clone(&weights), count.clone(), end, size.clone(), prompt.clone())
        .expect("no overflow");
    let seed = Natural::from(2_026_u64);
    let drawn = drawn(
        Rc::clone(&weights),
        meaning,
        seed.clone(),
        count.clone(),
        end,
        size.clone(),
        prompt.clone(),
    )
    .expect("no overflow");
    let stages = [
        (Stage::Native, Stage::Native),
        (Stage::Descend, Stage::Native),
        (Stage::Descend, Stage::Compare),
        (Stage::Reduce, Stage::Native),
    ];
    for (whole, parts) in stages {
        let policy = move |component: &ComponentIdentity| match component.name {
            "model_llama_shown" | "model_llama_drawn_shown" => whole,
            "token_decode" | "window_append" | "sample_logits" => parts,
            "generate_window_place" | "generate_window_next" => Stage::Reduce,
            _ => Stage::Native,
        };
        let mut staged = Staged::new(&mut library, policy, FUEL);
        let shown = staged
            .apply::<GenerateWindowShown<LlamaGeneration, Bytes>>((
                &held, &show, &first, &count, &end, &size, &prompt,
            ))
            .unwrap_or_else(|error| panic!("{whole:?} {parts:?}: {error}"));
        assert_eq!(shown, (chosen.clone(), text(&chosen)), "{whole:?} {parts:?}");
        let from = (seed.clone(), first.clone());
        let shown = staged
            .apply::<GenerateWindowDrawnShown<LlamaGeneration, Bytes>>((
                &held,
                &held_table,
                &show,
                &from,
                &count,
                &end,
                &size,
                &prompt,
            ))
            .unwrap_or_else(|error| panic!("{whole:?} {parts:?}: {error}"));
        assert_eq!(shown, (drawn.clone(), text(&drawn)), "{whole:?} {parts:?}");
    }
}
