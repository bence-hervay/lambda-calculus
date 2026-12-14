//! The loops with a rolling window on a small made-up model, against a
//! plain specification, at the boundaries of the window: a window filled
//! exactly, rolls that keep nothing and all but one token, a prompt longer
//! than the window, an end and a count that fall where the window is
//! full, and draws whose generator goes on across the rolls. Every run is
//! made at every stage, and descended into with its steps counted.

use std::collections::BTreeMap;
use std::rc::Rc;

use lambda_reduce::{CollectionPolicy, CompactionPolicy, Fuel, MachineOptions, SessionOptions};

use super::{
    GenerateWindow, GenerateWindowDrawn, GenerateWindowDrawnShown, GenerateWindowShown, HeldShow,
    PageAppend, PageSink, SampledGeneration, ShownGeneration, ShownSampledGeneration, Sink,
    WindowedGeneration, placed,
};
use crate::components::display::grid::Shape;
use crate::components::display::pixel::{self, PixelSize};
use crate::components::display::text::{GlyphSet, Leading, PageState, TextLayout};
use crate::components::text::token::{self, Entry, Rank, Shortcut, Start, TokenId, Vocabulary};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::Encoding;
use crate::evaluation::{
    Application, Built, Carried, CarriedValue, Component, ComponentIdentity, Constant, Evaluator,
    Held, HeldName, HeldTerm, Log, Observer, Output, Passed, Policy, Stage, Staged, TermCell,
};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Byte, List, Pair, TermType, Token};
use crate::{Library, StandardLibrary};

/// The multiplier and the modulus of the model's hash.
const HASH: (u64, u64) = (3, 13);

/// What the draw adds to the generator every time, and its modulus.
const DRAW: (u64, u64) = (5, 13);

/// The step of the model: its log is the tokens fed since it was last
/// emptied, the earliest first, and its scores are a hash of them and the
/// token that tells their order and their number, which the choice takes
/// for the next token.
const STEP: &str = "λc log token. c (λm q. (λfed. pair token (binary_remainder \
                    (fold_left (λacc t. binary_add t (binary_multiply acc m)) (binary_length fed) fed) \
                    q)) (append log (cons token nil)))";

/// The draw: the scores plus the generator, and the generator after, both
/// modulo the table's modulus.
const DRAWN: &str = "λc scores generator. c (λa q. pair (binary_remainder (binary_add scores \
                     generator) q) (binary_remainder (binary_add generator a) q))";

/// The hash of the tokens fed since the log was last emptied, the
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
    type Arguments = (Constant<Pair<Binary, Binary>>, Log<Token>, Token);
    type Result = Pair<Token, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (_, log, token): Passed<'_, Self>,
    ) -> Result<(TokenId, Natural), E::Error> {
        let fed: Vec<TokenId> = log.entries().iter().copied().chain([*token]).collect();
        Ok((*token, Natural::from(u64::from(hash(&fed).get()))))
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

/// The draw as a component.
struct Draw;

/// `value` as a `u64`, which every number of these runs is.
fn small(value: &Natural) -> u64 {
    u64::try_from(value).expect("a small number")
}

impl Component for Draw {
    const NAME: &'static str = "window_draw";
    type Arguments = (Constant<Pair<Binary, Binary>>, Binary, Binary);
    type Result = Pair<Binary, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, scores, generator): Passed<'_, Self>,
    ) -> Result<(Natural, Natural), E::Error> {
        let (step, modulus) = table.value();
        let (step, modulus, generator) = (small(step), small(modulus), small(generator));
        let drawn = (small(scores) + generator) % modulus;
        Ok((Natural::from(drawn), Natural::from((generator + step) % modulus)))
    }
}

/// The model.
struct Model;

impl WindowedGeneration for Model {
    const WINDOWED: &'static str = "window_generate";
    type Constants = Constant<Pair<Binary, Binary>>;
    type Entry = Token;
    type Scores = Binary;
    type Step = Step;
    type Choice = Choice;
}

impl SampledGeneration for Model {
    const DRAWN: &'static str = "window_drawn";
    type Table = Constant<Pair<Binary, Binary>>;
    type Draw = Draw;
}

impl ShownGeneration for Model {
    const SHOWN: &'static str = "window_shown";
}

impl ShownSampledGeneration for Model {
    const SHOWN_DRAWN: &'static str = "window_drawn_shown";
}

/// The append of a sink of bytes that shows what it holds before every
/// piece, so that the pieces can be told apart.
pub(crate) struct Separated;

impl Component for Separated {
    const NAME: &'static str = "window_append";
    type Arguments = (Built<Vec<u8>, List<Byte>>, Carried<List<Byte>>, List<Byte>);
    type Result = List<Byte>;

    fn native<E: Evaluator>(
        _: &mut E,
        (separator, text, bytes): Passed<'_, Self>,
    ) -> Result<Vec<u8>, E::Error> {
        Ok([text.as_slice(), separator.value(), bytes].concat())
    }
}

/// The sink of [`Separated`].
pub(crate) struct Bytes;

impl Sink for Bytes {
    type Value = Vec<u8>;
    type Held = List<Byte>;
    type State = List<Byte>;
    type Append = Separated;
    const FORCE: &'static str = "window_bytes_force";
}

/// What the sink shows before every piece.
const SEPARATOR: &[u8] = b"|";

/// The definition of [`Separated`].
const SEPARATED: &str = "λseparator text bytes. append text (append separator bytes)";

/// The sink [`Bytes`] held, its append defined in `library` if it is not
/// yet: what it shows before every piece is `separator`.
pub(crate) fn separated(library: &mut Library, separator: &[u8]) -> HeldTerm<Vec<u8>, List<Byte>> {
    if library.lookup(Separated::NAME).is_none() {
        library.define(Separated::NAME, SEPARATED).expect("a new name");
        library.define(Bytes::FORCE, "force_list force_binary").expect("a new name");
    }
    let store = library.store_mut();
    let separator = separator.to_vec();
    let term = <List<Byte>>::encode(&separator, store);
    HeldTerm::new(Held::new(HeldName::new("separator"), separator), term, store)
}

/// The bytes of a token: a letter, `a` for 0, of the vocabulary
/// [`letters`].
fn letter(token: TokenId) -> u8 {
    b'a' + u8::try_from(token.get()).expect("a token of the hash")
}

/// A token for every value of the hash: a letter each.
fn letters() -> Vocabulary {
    let entries = (0..HASH.1)
        .map(|token| {
            let byte = letter(TokenId::new(u32::try_from(token).expect("a small token")));
            Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) }
        })
        .collect();
    Vocabulary::new(entries, Start::KnownBytes, Shortcut::Never).expect("a vocabulary")
}

/// The standard library with the model's step, choice, draw and loops.
fn library() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for (name, source) in [
        ("window_step", STEP),
        ("window_choose", "λscores. scores"),
        ("window_draw", DRAWN),
        ("window_generate", "λc. generate_window force_binary (window_step c) window_choose"),
        (
            "window_drawn",
            "λc t. generate_window_drawn force_binary (window_step c) (window_draw t)",
        ),
        (Separated::NAME, SEPARATED),
        (Bytes::FORCE, "force_list force_binary"),
        ("window_shown", "λc. generate_window_shown force_binary (window_step c) window_choose"),
        (
            "window_drawn_shown",
            "λc t. generate_window_drawn_shown force_binary (window_step c) (window_draw t)",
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
/// them, and a roll whenever a token finds every position taken; each
/// token the scores, or with a seed drawn from them and a generator that
/// begins at the seed and goes on across the rolls.
fn specification(run: &Run, seed: Option<u64>) -> Specified {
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
    let mut generator = seed.unwrap_or(0);
    let mut pick = |scores: TokenId| {
        if seed.is_none() {
            return scores;
        }
        let (step, modulus) = DRAW;
        let drawn = (u64::from(scores.get()) + generator) % modulus;
        generator = (generator + step) % modulus;
        TokenId::new(u32::try_from(drawn).expect("below the modulus"))
    };
    let mut tokens = Vec::new();
    if let Some((&last, earlier)) = run.prompt.split_last() {
        if run.count > 0 {
            for &token in earlier {
                feed(token);
            }
            let mut token = last;
            while (tokens.len() as u64) < run.count {
                let chosen = pick(feed(token));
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

/// What a loop is applied to: the run, the model's constants and the
/// draw's, and a seed if the loop draws.
struct Applied<'r> {
    run: &'r Run,
    hash: Held<(Natural, Natural)>,
    table: Held<(Natural, Natural)>,
    seed: Option<Natural>,
    count: Natural,
    size: (Natural, Natural),
}

impl<'r> Applied<'r> {
    /// `run`, drawn from `seed` if there is one.
    fn new(run: &'r Run, seed: Option<u64>) -> Self {
        let pair = |(a, b): (u64, u64)| (Natural::from(a), Natural::from(b));
        Self {
            run,
            hash: Held::new(HeldName::new("hash"), pair(HASH)),
            table: Held::new(HeldName::new("draw"), pair(DRAW)),
            seed: seed.map(Natural::from),
            count: Natural::from(run.count),
            size: pair((run.width, run.keep)),
        }
    }

    /// The name of the loop.
    fn name(&self) -> &'static str {
        if self.seed.is_some() { Model::DRAWN } else { Model::WINDOWED }
    }

    /// The tokens the loop puts out through `evaluator`.
    fn apply<E: Evaluator>(&self, evaluator: &mut E) -> Result<Vec<TokenId>, E::Error> {
        let (end, prompt) = (&self.run.end, &self.run.prompt);
        match &self.seed {
            None => evaluator.apply::<GenerateWindow<Model>>((
                &self.hash,
                &self.count,
                end,
                &self.size,
                prompt,
            )),
            Some(seed) => evaluator.apply::<GenerateWindowDrawn<Model>>((
                &self.hash,
                &self.table,
                seed,
                &self.count,
                end,
                &self.size,
                prompt,
            )),
        }
    }
}

/// Makes `run` at every stage, the step, the choice or the draw and the
/// bookkeeping compared where the loop is descended into, and checks the
/// tokens are the specification's; then descends into it with every part
/// computed natively and checks it took the specification's steps.
fn checked(run: &Run, seed: Option<u64>) -> Specified {
    let expected = specification(run, seed);
    let mut library = library();
    let applied = Applied::new(run, seed);
    let name = applied.name();
    for stage in [Stage::Native, Stage::Reduce, Stage::Compare, Stage::Descend] {
        let policy = move |component: &ComponentIdentity| {
            if component.name == name { stage } else { Stage::Compare }
        };
        let mut staged = Staged::new(&mut library, policy, Fuel::DEFAULT);
        let tokens = applied
            .apply(&mut staged)
            .unwrap_or_else(|error| panic!("{stage:?}, {run:?}, {seed:?}: {error}"));
        assert_eq!(tokens, expected.tokens, "{stage:?}: {run:?}, {seed:?}");
    }
    let policy = move |component: &ComponentIdentity| {
        if component.name == name { Stage::Descend } else { Stage::Native }
    };
    let mut staged = Staged::with_observer(&mut library, policy, Counted::default(), Fuel::DEFAULT);
    let tokens = applied.apply(&mut staged).expect("generated");
    assert_eq!(tokens, expected.tokens, "{run:?}, {seed:?}");
    let counted = staged.into_observer().0;
    assert_eq!(counted.get("window_step").copied().unwrap_or(0), expected.steps, "{run:?}");
    expected
}

/// [`checked`] with the choice.
fn check(run: &Run) -> Specified {
    checked(run, None)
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
        let unended = specification(&run(&prompt, 6, None, width, keep), None);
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

#[test]
fn a_draw_carries_its_generator_across_the_rolls() {
    // Two seeds and the choice on a run that rolls at nearly every token:
    // the specification's generator goes on across the rolls, and every
    // stage of the loop agrees with it.
    let rolling = run(&[1, 2, 3], 9, None, 4, 2);
    let chosen = check(&rolling);
    let [first, second] = [4, 9].map(|seed| checked(&rolling, Some(seed)));
    assert!(first.rolls >= 3, "{first:?}");
    assert_ne!(first.tokens, chosen.tokens);
    assert_ne!(first.tokens, second.tokens);
    // A roll that keeps nothing, and an end that falls after one.
    checked(&run(&[5, 6], 10, None, 3, 0), Some(2));
    let unended = specification(&run(&[5, 6], 10, None, 3, 0), Some(2));
    let late = unended.tokens[4];
    if !unended.tokens[..4].contains(&late) {
        let ended = checked(&run(&[5, 6], 10, Some(late.get()), 3, 0), Some(2));
        assert_eq!(ended.tokens, unended.tokens[..4]);
    }
}

/// The show of the tests on `library`: the letters, and the sink that
/// shows [`SEPARATOR`] before every piece.
fn show(library: &mut Library) -> HeldShow<Bytes> {
    let store = library.store_mut();
    let vocabulary =
        token::hold(HeldName::new("letters"), Rc::new(letters()), store, DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let held = separated(library, SEPARATOR);
    HeldShow::new(HeldName::new("show"), vocabulary, held, library)
}

/// What the sink `K` shows.
type Shown<K> = <<K as Sink>::State as TermType>::Value;

impl Applied<'_> {
    /// The name of the loop that shows its tokens.
    fn shown_name(&self) -> &'static str {
        if self.seed.is_some() { Model::SHOWN_DRAWN } else { Model::SHOWN }
    }

    /// The tokens the loop puts out through `evaluator`, each shown by
    /// `show` on `shown`, and what is shown after the last.
    fn apply_shown<K: Sink, E: Evaluator>(
        &self,
        evaluator: &mut E,
        show: &HeldShow<K>,
        shown: &Shown<K>,
    ) -> Result<(Vec<TokenId>, Shown<K>), E::Error>
    where
        Shown<K>: Clone,
    {
        let (end, prompt) = (&self.run.end, &self.run.prompt);
        match &self.seed {
            None => evaluator.apply::<GenerateWindowShown<Model, K>>((
                &self.hash,
                show,
                shown,
                &self.count,
                end,
                &self.size,
                prompt,
            )),
            Some(seed) => evaluator.apply::<GenerateWindowDrawnShown<Model, K>>((
                &self.hash,
                &self.table,
                show,
                &(seed.clone(), shown.clone()),
                &self.count,
                end,
                &self.size,
                prompt,
            )),
        }
    }
}

/// Makes `run` with the loop that shows its tokens, at every stage, and
/// checks the tokens are the specification's and what is shown is the
/// prompt's bytes and then every token's after the separator; then
/// descends into it with every part computed natively and checks it
/// decoded and appended once a token put out, and never the end.
fn checked_shown(run: &Run, seed: Option<u64>) -> Specified {
    let expected = specification(run, seed);
    let mut library = library();
    let show = show(&mut library);
    let prompt = b"prompt".to_vec();
    let text: Vec<u8> = expected.tokens.iter().fold(prompt.clone(), |mut text, &token| {
        text.extend(SEPARATOR);
        text.push(letter(token));
        text
    });
    let applied = Applied::new(run, seed);
    let name = applied.shown_name();
    for stage in [Stage::Native, Stage::Reduce, Stage::Compare, Stage::Descend] {
        let policy = move |component: &ComponentIdentity| {
            if component.name == name { stage } else { Stage::Compare }
        };
        let mut staged = Staged::new(&mut library, policy, Fuel::DEFAULT);
        let (tokens, shown) = applied
            .apply_shown(&mut staged, &show, &prompt)
            .unwrap_or_else(|error| panic!("{stage:?}, {run:?}, {seed:?}: {error}"));
        assert_eq!(tokens, expected.tokens, "{stage:?}: {run:?}, {seed:?}");
        assert_eq!(shown, text, "{stage:?}: {run:?}, {seed:?}");
    }
    let policy = move |component: &ComponentIdentity| {
        if component.name == name { Stage::Descend } else { Stage::Native }
    };
    let mut staged = Staged::with_observer(&mut library, policy, Counted::default(), Fuel::DEFAULT);
    let (tokens, shown) = applied.apply_shown(&mut staged, &show, &prompt).expect("generated");
    assert_eq!((&tokens, &shown), (&expected.tokens, &text), "{run:?}, {seed:?}");
    let counted = staged.into_observer().0;
    let count = |name| counted.get(name).copied().unwrap_or(0);
    assert_eq!(count("window_step"), expected.steps, "{run:?}");
    assert_eq!((count("token_decode"), count("window_append")), (tokens.len(), tokens.len()));
    expected
}

#[test]
fn a_loop_shows_every_token_it_puts_out_and_not_the_end_across_the_rolls() {
    // The rolls of the choice and of two seeds, shown at every stage.
    let rolling = run(&[1, 2, 3], 9, None, 4, 2);
    let chosen = checked_shown(&rolling, None);
    assert_eq!(chosen, check(&rolling));
    let drawn = checked_shown(&rolling, Some(4));
    assert!(drawn.rolls >= 3, "{drawn:?}");
    assert_eq!(drawn, checked(&rolling, Some(4)));
    // An end after a roll that keeps nothing is not shown.
    let unended = specification(&run(&[5, 6], 10, None, 3, 0), Some(2));
    let late = unended.tokens[4];
    assert!(!unended.tokens[..4].contains(&late), "{unended:?}");
    let ended = checked_shown(&run(&[5, 6], 10, Some(late.get()), 3, 0), Some(2));
    assert_eq!(ended.tokens, unended.tokens[..4]);
    let unended = specification(&run(&[1, 2, 3], 6, None, 5, 2), None);
    let first = unended.tokens[0];
    assert_eq!(checked_shown(&run(&[1, 2, 3], 6, Some(first.get()), 5, 2), None).tokens, []);
    // Without a prompt or a count, only what was shown at first.
    assert_eq!(checked_shown(&run(&[], 4, None, 3, 1), None).tokens, []);
    assert_eq!(checked_shown(&run(&[1, 2], 0, None, 3, 1), Some(3)).tokens, []);
}

#[test]
fn a_loop_shows_its_text_on_a_page_that_scrolls_as_the_terms_do() {
    // Four cells by two of unscii-8's letters: nine letters after the
    // prompt's two fill the page and scroll it, at every stage of the
    // loop, the appends reduced as their terms and compared.
    let mut library = library();
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range('a'..='z'));
    let binary = pixel::Binary::new(PixelSize::new(2).expect("a size"));
    let cells = Shape { columns: 4, rows: 2 };
    let layout = Rc::new(TextLayout::new(glyphs, cells, Leading(1), binary).expect("a terminal"));
    let store = library.store_mut();
    let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font").term();
    let held =
        HeldTerm::new(Held::new(HeldName::new("terminal"), Rc::clone(&layout)), terminal, store);
    let vocabulary =
        token::hold(HeldName::new("letters"), Rc::new(letters()), store, DEFAULT_NODE_LIMIT)
            .expect("a small vocabulary");
    let show = HeldShow::<PageSink>::new(HeldName::new("page"), vocabulary, held, &mut library);
    let rolling = run(&[1, 2, 3], 9, None, 4, 2);
    for seed in [None, Some(4)] {
        let expected = specification(&rolling, seed);
        let prompt = b"ab";
        let first = PageState::empty(&layout).appended(&layout, prompt).expect("its terminal");
        let text: Vec<u8> = prompt
            .iter()
            .copied()
            .chain(expected.tokens.iter().map(|&token| letter(token)))
            .collect();
        assert!(text.len() > 8, "the page scrolls");
        let whole = PageState::empty(&layout).appended(&layout, &text).expect("its terminal");
        let applied = Applied::new(&rolling, seed);
        let name = applied.shown_name();
        for stage in [Stage::Native, Stage::Reduce, Stage::Descend] {
            let policy = move |component: &ComponentIdentity| {
                if component.name == name { stage } else { Stage::Compare }
            };
            let mut staged = Staged::new(&mut library, policy, Fuel::DEFAULT);
            let (tokens, page) = applied
                .apply_shown(&mut staged, &show, &first)
                .unwrap_or_else(|error| panic!("{stage:?}, {seed:?}: {error}"));
            assert_eq!(tokens, expected.tokens, "{stage:?}, {seed:?}");
            assert!(page == whole, "{stage:?}, {seed:?}");
        }
    }
}

/// Every application reduced, and a page carried from one append to the
/// next as the root of the append that returned it, if `carries` says so.
struct Appending {
    carries: bool,
}

impl Policy for Appending {
    fn stage(&mut self, _: &ComponentIdentity) -> Stage {
        Stage::Reduce
    }

    fn carries(&mut self, component: &ComponentIdentity) -> bool {
        self.carries && component.name == PageAppend::NAME
    }
}

/// The most a session that collects often kept while `count` letters were
/// appended one by one to a page of four cells by six, scrolling it, each
/// page carried to the next append as the root of the one that returned
/// it if `carries` says so, and entered again if not.
fn peak_survivors_of_appends(count: usize, carries: bool) -> usize {
    let mut library = library();
    let glyphs = Rc::new(GlyphSet::unscii_8().in_range('a'..='z'));
    let binary = pixel::Binary::new(PixelSize::new(2).expect("a size"));
    let cells = Shape { columns: 4, rows: 6 };
    let layout = Rc::new(TextLayout::new(glyphs, cells, Leading(1), binary).expect("a terminal"));
    let store = library.store_mut();
    let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a small font").term();
    let held =
        HeldTerm::new(Held::new(HeldName::new("terminal"), Rc::clone(&layout)), terminal, store);
    let collection =
        CollectionPolicy { minimum_objects: 4_096, growth_factor: 2, young_objects: usize::MAX };
    let options = SessionOptions {
        machine: MachineOptions { collection, ..MachineOptions::DEFAULT },
        compaction: CompactionPolicy::DEFAULT,
    };
    let policy = Appending { carries };
    let mut staged = Staged::new(&mut library, policy, Fuel::UNLIMITED).in_session(options);
    let (mut page, mut cell) = (PageState::empty(&layout), TermCell::new());
    let mut text = Vec::new();
    for index in 0..count {
        let letter = b'a' + u8::try_from(index % 26).expect("a letter");
        let next = TermCell::new();
        let carried = CarriedValue::new(&page, &cell);
        page = staged
            .apply_carried::<PageAppend>((&held, carried, &vec![letter]), &next)
            .expect("appended");
        cell = next;
        staged.finish_step();
        text.push(letter);
    }
    let whole = PageState::empty(&layout).appended(&layout, &text).expect("its terminal");
    assert!(page == whole, "{count} letters, carried: {carries}");
    staged.session_metrics().peak_survivors
}

#[test]
fn a_page_entered_again_at_every_append_keeps_as_much_after_many_as_after_few() {
    // Four pages' letters and sixteen, the first filled and scrolled.
    let (few, many) = (peak_survivors_of_appends(96, false), peak_survivors_of_appends(384, false));
    assert!(many <= few + few / 8, "{few} after 96 letters, {many} after 384");
}

#[test]
#[ignore = "a display of more than two rows reaches, on the machine, a part of every display it \
            was written from: display_text_run as one term grows too"]
fn a_page_carried_from_append_to_append_keeps_as_much_after_many_as_after_few() {
    // Four pages' letters and sixteen, the first filled and scrolled.
    let (few, many) = (peak_survivors_of_appends(96, true), peak_survivors_of_appends(384, true));
    assert!(many <= few + few / 8, "{few} after 96 letters, {many} after 384");
}
