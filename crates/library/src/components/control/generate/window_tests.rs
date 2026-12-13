//! The loop with a rolling window on a small made-up model, against a
//! plain specification, at the boundaries of the window: a window filled
//! exactly, rolls that keep nothing and all but one token, a prompt longer
//! than the window, and an end and a count that fall where the window is
//! full. Every run is made at every stage, and descended into with its
//! steps counted.

use std::collections::BTreeMap;

use lambda_reduce::Fuel;

use super::{GenerateWindow, Generation, WindowedGeneration, placed};
use crate::components::text::token::TokenId;
use crate::evaluation::{
    Application, Component, ComponentIdentity, Constant, Evaluator, Held, HeldName, Observer,
    Output, Passed, Stage, Staged,
};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{List, Pair, Token};
use crate::{Library, StandardLibrary};

/// The multiplier and the modulus of the model's hash.
const HASH: (u64, u64) = (3, 13);

/// The step of the model: the window's tokens, the latest first, are its
/// state and its cache; its scores are a hash of them that tells their
/// order and their number, which the choice takes for the next token.
const STEP: &str = "λc state token. c (λm q. (λnext. pair next (binary_remainder \
                    (fold (λt acc. binary_add t (binary_multiply acc m)) (binary_length next) next) \
                    q)) (cons token state))";

/// The hash of the tokens fed since the state was last cleared, the
/// earliest first: the next token.
fn hash(fed: &[TokenId]) -> TokenId {
    let (multiplier, modulus) = HASH;
    let mut sum = fed.len() as u64;
    for token in fed {
        sum = u64::from(token.get()) + sum * multiplier;
    }
    TokenId::new(u32::try_from(sum % modulus).expect("below the modulus"))
}

/// The model's step as a component.
struct Step;

impl Component for Step {
    const NAME: &'static str = "window_step";
    type Arguments = (Constant<Pair<Binary, Binary>>, List<Token>, Token);
    type Result = Pair<List<Token>, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (_, state, token): Passed<'_, Self>,
    ) -> Result<(Vec<TokenId>, Natural), E::Error> {
        let next: Vec<TokenId> = std::iter::once(*token).chain(state.iter().copied()).collect();
        let earliest_first: Vec<TokenId> = next.iter().rev().copied().collect();
        Ok((next, Natural::from(u64::from(hash(&earliest_first).get()))))
    }
}

/// The choice: the scores are the token.
struct Choice;

impl Component for Choice {
    const NAME: &'static str = "window_choose";
    type Arguments = (Binary,);
    type Result = Token;

    fn native<E: Evaluator>(_: &mut E, (scores,): Passed<'_, Self>) -> Result<TokenId, E::Error> {
        Ok(TokenId::new(u32::try_from(scores).expect("a small score")))
    }
}

/// The model.
struct Model;

impl Generation for Model {
    const NAME: &'static str = "window_generate_tokens";
    type Constants = Constant<Pair<Binary, Binary>>;
    type State = List<Token>;
    type Scores = Binary;
    type Step = Step;
    type Choice = Choice;
}

impl WindowedGeneration for Model {
    const WINDOWED: &'static str = "window_generate";
}

/// The standard library with the model's step, choice and loops.
fn library() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for (name, source) in [
        ("window_step", STEP),
        ("window_choose", "λscores. scores"),
        (
            "window_generate_tokens",
            "λc. generate_tokens (force_list force_binary) (window_step c) window_choose",
        ),
        (
            "window_generate",
            "λc. generate_window (force_list force_binary) (window_step c) window_choose",
        ),
    ] {
        library.define(name, source).expect("a new name");
    }
    library
}

/// What the specification says a run does.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Specified {
    /// The tokens put out.
    tokens: Vec<TokenId>,
    /// The steps of the model: every token fed, again or for the first
    /// time.
    steps: usize,
    /// The rolls of the window.
    rolls: usize,
}

/// A run of the loop.
#[derive(Clone, Debug)]
struct Run {
    prompt: Vec<TokenId>,
    count: u64,
    end: Option<TokenId>,
    width: u64,
    keep: u64,
}

/// The tokens `prompt` and the run's settings.
fn run(prompt: &[u32], count: u64, end: Option<u32>, width: u64, keep: u64) -> Run {
    Run {
        prompt: prompt.iter().copied().map(TokenId::new).collect(),
        count,
        end: end.map(TokenId::new),
        width,
        keep,
    }
}

/// The plain specification: the positions of the model, the tokens fed at
/// them, and a roll whenever a token finds every position taken.
fn specification(run: &Run) -> Specified {
    let width = usize::try_from(run.width).unwrap();
    let keep = usize::try_from(run.keep).unwrap();
    let mut fed: Vec<TokenId> = Vec::new();
    let (mut steps, mut rolls) = (0, 0);
    let mut feed = |token: TokenId| {
        if fed.len() == width {
            fed.drain(..width - keep);
            rolls += 1;
            steps += keep;
        }
        fed.push(token);
        steps += 1;
        hash(&fed)
    };
    let mut tokens = Vec::new();
    if let Some((&last, earlier)) = run.prompt.split_last() {
        if run.count > 0 {
            for &token in earlier {
                feed(token);
            }
            let mut token = last;
            while (tokens.len() as u64) < run.count {
                let chosen = feed(token);
                if run.end == Some(chosen) {
                    break;
                }
                tokens.push(chosen);
                token = chosen;
            }
        }
    }
    Specified { tokens, steps, rolls }
}

/// Counts the applications of every component, by name.
#[derive(Default)]
struct Counted(BTreeMap<&'static str, usize>);

impl Observer for Counted {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        *self.0.entry(application.component.name).or_default() += 1;
    }
}

/// Makes `run` at every stage, the step, the choice and the bookkeeping
/// compared where the loop is descended into, and checks the tokens are
/// the specification's; then descends into it with every part computed
/// natively and checks it took the specification's steps.
fn check(run: &Run) -> Specified {
    let expected = specification(run);
    let mut library = library();
    let hash = Held::new(HeldName::new("hash"), (Natural::from(HASH.0), Natural::from(HASH.1)));
    let (count, size) =
        (Natural::from(run.count), (Natural::from(run.width), Natural::from(run.keep)));
    let empty: Vec<TokenId> = Vec::new();
    let arguments = (&hash, &empty, &count, &run.end, &size, &run.prompt);
    for stage in [Stage::Native, Stage::Reduce, Stage::Compare, Stage::Descend] {
        let policy = move |component: &ComponentIdentity| {
            if component.name == Model::WINDOWED { stage } else { Stage::Compare }
        };
        let mut staged = Staged::new(&mut library, policy, Fuel::DEFAULT);
        let tokens = staged
            .apply::<GenerateWindow<Model>>(arguments)
            .unwrap_or_else(|error| panic!("{stage:?}, {run:?}: {error}"));
        assert_eq!(tokens, expected.tokens, "{stage:?}: {run:?}");
    }
    let policy = |component: &ComponentIdentity| {
        if component.name == Model::WINDOWED { Stage::Descend } else { Stage::Native }
    };
    let mut staged = Staged::with_observer(&mut library, policy, Counted::default(), Fuel::DEFAULT);
    let tokens = staged.apply::<GenerateWindow<Model>>(arguments).expect("generated");
    assert_eq!(tokens, expected.tokens, "{run:?}");
    let counted = staged.into_observer().0;
    assert_eq!(counted.get("window_step").copied().unwrap_or(0), expected.steps, "{run:?}");
    expected
}

#[test]
fn a_prompt_that_fills_the_window_exactly_rolls_at_the_first_token_after_it() {
    // Four positions, filled by the prompt: the token chosen after it is
    // the first to find them all taken.
    let rolled = check(&run(&[1, 2, 3, 4], 1, None, 4, 2));
    assert_eq!((rolled.steps, rolled.rolls), (4, 0), "the last token put out is not fed");
    let rolled = check(&run(&[1, 2, 3, 4], 2, None, 4, 2));
    assert_eq!((rolled.steps, rolled.rolls), (4 + 2 + 1, 1));
    // Three tokens of prompt, and the first token put out fills the
    // fourth position exactly; the second rolls.
    let filled = check(&run(&[1, 2, 3], 2, None, 4, 2));
    assert_eq!((filled.steps, filled.rolls), (4, 0));
    let rolled = check(&run(&[1, 2, 3], 3, None, 4, 2));
    assert_eq!((rolled.steps, rolled.rolls), (4 + 2 + 1, 1));
}

#[test]
fn a_roll_that_keeps_nothing_begins_afresh() {
    let fresh = check(&run(&[5, 6], 10, None, 3, 0));
    assert_eq!(fresh.tokens.len(), 10);
    // Every third token begins a window: the rolls feed nothing again.
    assert_eq!(fresh.rolls, (2 + 10 - 1) / 3);
    assert_eq!(fresh.steps, 2 + 10 - 1);
}

#[test]
fn a_roll_that_keeps_all_but_one_token_comes_at_every_token() {
    let every = check(&run(&[5, 6], 8, None, 3, 2));
    // After the first window, every token rolls and feeds two again.
    let fed = 2 + 8 - 1;
    assert_eq!(every.rolls, fed - 3);
    assert_eq!(every.steps, fed + 2 * every.rolls);
}

#[test]
fn a_prompt_longer_than_the_window_rolls_as_it_is_fed() {
    let long = check(&run(&[1, 2, 3, 4, 5, 6, 7], 5, None, 3, 1));
    assert!(long.rolls >= 3, "{long:?}");
    check(&run(&[1, 2, 3, 4, 5, 6, 7], 1, None, 2, 1));
}

#[test]
fn an_end_where_the_window_is_full_stops_the_run_before_it_rolls() {
    // From each prompt of three tokens in a window of five, the third
    // token chosen is the one that would find every position taken; a
    // prompt whose third token is new to its run makes it the end.
    let (width, keep) = (5, 2);
    let mut checked = 0;
    for prompt in [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [0, 3, 6]] {
        let unended = specification(&run(&prompt, 6, None, width, keep));
        let boundary = unended.tokens[2];
        if unended.tokens[..2].contains(&boundary) {
            continue;
        }
        let ended = check(&run(&prompt, 6, Some(boundary.get()), width, keep));
        assert_eq!(ended.tokens, unended.tokens[..2], "{prompt:?}");
        assert_eq!((ended.steps, ended.rolls), (5, 0), "{prompt:?}");
        checked += 1;
    }
    assert!(checked > 0, "no prompt makes the boundary's token new");
}

#[test]
fn a_count_that_runs_out_where_the_window_is_full_stops_before_it_rolls() {
    let full = check(&run(&[1, 2, 3], 3, None, 5, 2));
    assert_eq!(full.tokens.len(), 3);
    assert_eq!((full.steps, full.rolls), (5, 0));
    let past = check(&run(&[1, 2, 3], 4, None, 5, 2));
    assert_eq!((past.steps, past.rolls), (5 + 2 + 1, 1));
    assert_eq!(past.tokens[..3], full.tokens);
}

#[test]
fn nothing_is_put_out_without_a_prompt_or_a_count() {
    assert_eq!(check(&run(&[], 4, None, 3, 1)).tokens, []);
    let none = check(&run(&[1, 2], 0, None, 3, 1));
    assert_eq!((none.tokens.len(), none.steps), (0, 0));
}

#[test]
fn a_full_window_rolls_to_its_last_tokens_and_one_with_room_takes_the_token() {
    let token = TokenId::new;
    let size = (Natural::from(4_u64), Natural::from(2_u64));
    let recent = vec![token(4), token(3), token(2), token(1)];
    let full = (Natural::from(0_u64), recent.clone());
    assert_eq!(
        placed(&size, &full, token(9)),
        (
            Some(vec![token(3), token(4)]),
            (Natural::from(1_u64), vec![token(9), token(4), token(3)])
        )
    );
    let room = (Natural::from(1_u64), recent[1..].to_vec());
    assert_eq!(
        placed(&size, &room, token(9)),
        (None, (Natural::from(0_u64), vec![token(9), token(3), token(2), token(1)]))
    );
    // Keeping nothing, a roll feeds nothing again and leaves room for all
    // but the token.
    let nothing = (Natural::from(4_u64), Natural::from(0_u64));
    assert_eq!(
        placed(&nothing, &full, token(9)),
        (Some(vec![]), (Natural::from(3_u64), vec![token(9)]))
    );
}
