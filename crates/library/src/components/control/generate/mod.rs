//! Generation: the loop of a language model as one term, whose reduction
//! is the whole run.
//!
//! A model is a step and a choice. The step takes the model's state and a
//! token and gives the next state and the scores of every token; the
//! choice picks a token from the scores. `generate_tokens force step
//! choose count end state token` feeds `token` to the step, puts out the
//! token the choice picks and feeds that in turn, until it has put out
//! `count` tokens, or put out `end` if that is some token. `force` forces
//! the state at the start of every round, so that the loop holds one state
//! however long it runs, and the tokens come out as a list made as it is
//! read. What the loop costs a token beside its step and its choice, and
//! what it keeps, are laws of the group.
//!
//! In a staged run the loop is the component [`Generate`], the top of a
//! model's hierarchy: its native definition applies the model's step and
//! its choice through the evaluator, round after round, so that a run
//! reduces the whole loop as its term, computes it natively, compares the
//! two, or descends into it and stages every step and every choice as its
//! policy says, and a journal of the run holds the loop's application with
//! every step's and every choice's below it. A model says what its loop is
//! made of by [`Generation`]: its step and its choice as components, its
//! constants, held once and handed to every step, and the definition of
//! its loop in the library, `generate_tokens` applied to the force of its
//! state, its step with its constants and its choice.
//!
//! # A rolling window
//!
//! A model of `W` positions reads no more than `W` tokens. `generate_window
//! force step choose count end (pair W K) prompt` feeds the prompt and then
//! the tokens it chooses, as `generate_tokens` does, and when all `W`
//! positions are taken it rolls: the last `K` tokens are fed again at
//! positions 0 to `K − 1`, the earliest first, and the token goes on at
//! position `K`. `K` is less than `W`, so that the token always has a
//! place; with `K = 0` a roll begins afresh, and with `K = W − 1` every
//! token after the first window rolls. The loop stops after `count`
//! tokens, or before the first that is `end`, which, unlike
//! `generate_tokens`, it leaves out: what it puts out is the continuation
//! alone. The last token it puts out is never fed.
//!
//! The model's state in a window is its log: what its step added at every
//! position since the window began, the earliest first, as a cache keeps
//! the keys and the values of the positions it has read. A step takes the
//! log and a token and gives `pair entry scores`, the entry of the token's
//! position and the scores; the loop forces the entry, adds it at the end
//! of the log, and empties the log when the window rolls. In a staged run
//! the log is a [`Kept`] list, which a journal holds by its name and its
//! length and to which every step adds one entry, so that the journal
//! grows by what a step adds and never by the whole state.
//!
//! `generate_window_drawn force step draw seed count end size prompt` is
//! the same loop with a generator: every token is drawn by `draw` from the
//! scores and the generator's state, `seed` at first, which the draw gives
//! back after it and the loop carries from round to round and across the
//! rolls, so that a seed makes the same text however the loop is run.
//! `generate_window` is the drawn loop whose draw is the choice and keeps
//! the generator as it is.
//!
//! Its two pieces of bookkeeping are components of their own:
//! [`generate_window_place`](Generations::window_place) says where a token
//! goes and what a roll feeds again, and
//! [`generate_window_next`](Generations::window_next) whether a chosen
//! token is put out and how many are left. [`GenerateWindow`] and
//! [`GenerateWindowDrawn`] are the loops in a staged run: their native
//! definitions apply the model's step and its choice or its draw and the
//! two pieces through the evaluator, so that a run that descends into one
//! reduces every piece of the loop as its term while the step and the
//! choice are computed natively, or reduced in turn. What a token and a
//! roll cost the loop are laws of the group.
//!
//! # Showing the text
//!
//! `generate_window_shown force step choose (pair show strict) shown count
//! end size prompt` is the loop that shows its text as it goes: every
//! token it puts out, once it is found not to be the end, is shown by
//! `show` on what is shown so far, `shown` at first, and what is shown then
//! is forced by `strict` before the next round, so that on a machine that
//! evaluates by need the loop holds it as a value and not as a chain of
//! shows still to be made (a test of the laws measures it). The loop gives
//! `pair tokens shown`, the tokens and what is shown after the last.
//! `generate_window_drawn_shown force step draw (pair show strict) (pair
//! seed shown) …` is the same with a draw. What is shown is a sink's
//! state: a list of bytes, or a page of a display. In the loop's term it
//! has one place: the third argument of every round, `s s count generator
//! state log place token`, is `pair tokens shown`, and `shown` is the
//! value `strict` is applied to after every token.
//! The prompt is the caller's to show, on the state it begins with, so
//! that the whole text appears. `generate_show decode append` is the show
//! of a sink: the token's bytes, `decode (cons token nil)`, appended by
//! `append : S → List Byte → S`.
//!
//! A [`Sink`] names the append as a component, what it holds, such as a
//! display's terminal, and the force of its state; a [`HeldShow`] holds a
//! vocabulary and a sink and builds the show and its force once, which the
//! loops take as the argument [`Showing`]. [`GenerateWindowShown`] and [`GenerateWindowDrawnShown`]
//! are the loops in a staged run: their native definitions apply the
//! decoding and the append through the evaluator, so that a journal
//! records every append as an application it can rebuild. A
//! [`PageSink`] shows the text on a page of a display's terminal, a
//! character at a time and scrolling when the page is full. What showing
//! costs the loop a token, beside the show itself, is a law of the group.

mod checks;
mod component;
mod laws;
mod page;
mod sink;
#[cfg(test)]
mod tests;
pub(super) mod tiny;
#[cfg(test)]
pub(crate) mod window_tests;

pub use self::component::{
    Generate, GenerateWindow, GenerateWindowDrawn, GenerateWindowDrawnShown, GenerateWindowShown,
    Generation, HeldArgument, SampledGeneration, ShownGeneration, ShownSampledGeneration,
    WindowNext, WindowPlace, WindowedGeneration,
};
pub use self::page::{PageAppend, PageSink};
pub use self::sink::{HeldShow, ShowType, Showing, Sink};
use std::rc::Rc;

use crate::component_group;
use crate::components::Naming;
use crate::components::display::text::{Page, PageState};
use crate::components::text::token::TokenId;
use crate::evaluation::{HeldName, Kept};
use crate::number::Natural;
use crate::reference::ReferenceOverflow;
use crate::reference::native::{binary, curried};
use crate::typed::number::Binary;
use crate::typed::{
    Byte, Church, Force, Function, Function2, Function3, Function4, Function5, List,
    NativeFunction, Optional, Pair, TermType, Token,
};

/// The window of a loop: how many positions are free, and the tokens fed
/// since it began, the latest first.
pub type Window = (Natural, Vec<TokenId>);

/// Where a token goes: the tokens to feed again first, if the window
/// rolls, and the window once the token is in.
pub type Placed = (Option<Vec<TokenId>>, Window);

/// The meaning of `generate_window_place size place token`: where `token`
/// goes in the window `place` of `size`, its width and how many tokens a
/// roll keeps.
#[must_use]
pub fn placed(
    (width, keep): &(Natural, Natural),
    (room, recent): &Window,
    token: TokenId,
) -> Placed {
    let latest = std::iter::once(token);
    if room.is_zero() {
        let kept = usize::try_from(keep).unwrap_or(usize::MAX);
        let kept: Vec<TokenId> = recent.iter().take(kept).copied().collect();
        let again = kept.iter().rev().copied().collect();
        let after = latest.chain(kept).collect();
        (Some(again), (width.saturating_subtract(keep).predecessor(), after))
    } else {
        (None, (room.predecessor(), latest.chain(recent.iter().copied()).collect()))
    }
}

/// The meaning of `generate_window_next end count chosen`: none if
/// `chosen` is the end, and otherwise how many tokens are left after it.
#[must_use]
pub fn next(end: Option<TokenId>, count: &Natural, chosen: TokenId) -> Option<Natural> {
    (end != Some(chosen)).then(|| count.predecessor())
}

/// A model run by the windowed loop, part by part: natively or through an
/// evaluator.
trait WindowRun {
    /// What a step adds to the model's log.
    type Entry;
    /// The scores a step gives.
    type Scores;
    /// Why a part fails.
    type Error;

    /// The entry of `token` at the position after those `log` holds, and
    /// the scores after it.
    fn step(
        &mut self,
        log: &Kept<Self::Entry>,
        token: TokenId,
    ) -> Result<(Self::Entry, Self::Scores), Self::Error>;

    /// The token drawn from `scores` with `generator`, and the generator
    /// after the draw.
    fn draw(
        &mut self,
        scores: &Self::Scores,
        generator: &Natural,
    ) -> Result<(TokenId, Natural), Self::Error>;

    /// Where `token` goes in `window`.
    fn place(
        &mut self,
        size: &(Natural, Natural),
        window: &Window,
        token: TokenId,
    ) -> Result<Placed, Self::Error>;

    /// Whether `chosen` is put out, and how many are left after it.
    fn next(
        &mut self,
        end: Option<TokenId>,
        count: &Natural,
        chosen: TokenId,
    ) -> Result<Option<Natural>, Self::Error>;

    /// Shows `chosen`, a token put out, on what is shown so far.
    fn show(&mut self, chosen: TokenId) -> Result<(), Self::Error>;

    /// The end of a step of the model.
    fn finish_step(&mut self);
}

/// What a windowed loop is given beside its model.
struct WindowRequest<'r> {
    /// The name the model's log is kept under.
    log: HeldName,
    /// The generator's first state.
    seed: &'r Natural,
    count: &'r Natural,
    end: Option<TokenId>,
    size: &'r (Natural, Natural),
    prompt: &'r [TokenId],
}

/// `token` fed at the next place of `window`, after a roll if the window
/// is full, its entry added to `log`: the window and the scores after it.
fn fed<R: WindowRun>(
    run: &mut R,
    size: &(Natural, Natural),
    log: &mut Kept<R::Entry>,
    window: &Window,
    token: TokenId,
) -> Result<(Window, R::Scores), R::Error> {
    let (roll, after) = run.place(size, window, token)?;
    if let Some(again) = roll {
        log.truncate(0);
        for token in again {
            let (entry, _) = run.step(log, token)?;
            log.push(entry);
            run.finish_step();
        }
    }
    let (entry, scores) = run.step(log, token)?;
    log.push(entry);
    Ok((after, scores))
}

/// The tokens the windowed loop puts out, as `generate_window_drawn`
/// makes them.
fn windowed<R: WindowRun>(
    run: &mut R,
    request: &WindowRequest<'_>,
) -> Result<Vec<TokenId>, R::Error> {
    let Some((&last, earlier)) = request.prompt.split_last() else {
        return Ok(Vec::new());
    };
    if request.count.is_zero() {
        return Ok(Vec::new());
    }
    let mut window: Window = (request.size.0.clone(), Vec::new());
    let mut log = Kept::new(request.log.clone());
    for &token in earlier {
        (window, _) = fed(run, request.size, &mut log, &window, token)?;
        run.finish_step();
    }
    let (mut count, mut generator) = (request.count.clone(), request.seed.clone());
    let (mut token, mut tokens) = (last, Vec::new());
    loop {
        let (after, scores) = fed(run, request.size, &mut log, &window, token)?;
        let (chosen, drawn) = run.draw(&scores, &generator)?;
        let left = run.next(request.end, &count, chosen)?;
        if left.is_some() {
            run.show(chosen)?;
        }
        run.finish_step();
        let Some(left) = left else { break };
        tokens.push(chosen);
        if left.is_zero() {
            break;
        }
        (window, token, count, generator) = (after, chosen, left, drawn);
    }
    Ok(tokens)
}

/// The step of a model of entries `L` and scores `P` as a native
/// function of the log and the token.
type NativeStep<L, P> = NativeFunction<List<L>, Function<Token, Pair<L, P>>>;

/// A draw from scores `P` as a native function of the scores and the
/// generator.
type NativeDraw<P> = NativeFunction<P, Function<Binary, Pair<Token, Binary>>>;

/// A show of what is shown `S` as a native function of it and a token.
type NativeShow<S> = NativeFunction<S, Function<Token, S>>;

/// A model of native functions, for the meanings of the windowed loops,
/// with the show of a loop that shows its tokens and what it has shown.
struct NativeWindow<L: TermType, P: TermType, S: TermType> {
    step: NativeStep<L, P>,
    draw: NativeDraw<P>,
    show: Option<NativeShow<S>>,
    shown: S::Value,
}

impl<L: TermType, P: TermType, S: TermType> WindowRun for NativeWindow<L, P, S> {
    type Entry = L::Value;
    type Scores = P::Value;
    type Error = ReferenceOverflow;

    fn step(
        &mut self,
        log: &Kept<L::Value>,
        token: TokenId,
    ) -> Result<(L::Value, P::Value), ReferenceOverflow> {
        (self.step)(log.entries().to_vec())?(token)
    }

    fn draw(
        &mut self,
        scores: &P::Value,
        generator: &Natural,
    ) -> Result<(TokenId, Natural), ReferenceOverflow> {
        (self.draw)(scores.clone())?(generator.clone())
    }

    fn place(
        &mut self,
        size: &(Natural, Natural),
        window: &Window,
        token: TokenId,
    ) -> Result<Placed, ReferenceOverflow> {
        Ok(placed(size, window, token))
    }

    fn next(
        &mut self,
        end: Option<TokenId>,
        count: &Natural,
        chosen: TokenId,
    ) -> Result<Option<Natural>, ReferenceOverflow> {
        Ok(next(end, count, chosen))
    }

    fn show(&mut self, chosen: TokenId) -> Result<(), ReferenceOverflow> {
        if let Some(show) = &self.show {
            self.shown = show(self.shown.clone())?(chosen)?;
        }
        Ok(())
    }

    fn finish_step(&mut self) {}
}

/// The meaning of `generate_window_drawn force step draw seed count end
/// size prompt`: the loop with a rolling window and a generator, run
/// natively.
#[expect(clippy::too_many_arguments, reason = "the arguments of the term, in its order")]
#[expect(clippy::needless_pass_by_value, reason = "a native meaning takes its values")]
pub(crate) fn drawn_window<L: TermType, P: TermType>(
    (): (),
    step: NativeStep<L, P>,
    draw: NativeDraw<P>,
    seed: Natural,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let log = HeldName::new("log");
    let request =
        WindowRequest { log, seed: &seed, count: &count, end, size: &size, prompt: &prompt };
    let mut run = NativeWindow::<L, P, Binary> { step, draw, show: None, shown: Natural::zero() };
    windowed(&mut run, &request)
}

/// What is left of a loop that shows its tokens once it has its model,
/// its draw or its choice, its show and where it starts: the count, the
/// end, the size and the prompt, to the tokens and what is shown after the
/// last.
pub(crate) type ShownRest<S> =
    Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, Pair<List<Token>, S>>;

/// The loop of `step`, `draw` and `show` from the generator `seed` and
/// what is `shown` at first, as [`drawn_shown_window`] gives what is left
/// of it.
fn shown_rest<L: TermType, P: TermType, S: TermType>(
    step: NativeStep<L, P>,
    draw: NativeDraw<P>,
    show: NativeShow<S>,
    (seed, shown): (Natural, S::Value),
) -> <ShownRest<S> as TermType>::Value {
    curried(
        move |count: Natural,
              end: Option<TokenId>,
              size: (Natural, Natural),
              prompt: Vec<TokenId>| {
            let log = HeldName::new("log");
            let request = WindowRequest {
                log,
                seed: &seed,
                count: &count,
                end,
                size: &size,
                prompt: &prompt,
            };
            let (step, draw, show) = (Rc::clone(&step), Rc::clone(&draw), Some(Rc::clone(&show)));
            let mut run = NativeWindow::<L, P, S> { step, draw, show, shown: shown.clone() };
            let tokens = windowed(&mut run, &request)?;
            Ok::<_, ReferenceOverflow>((tokens, run.shown))
        },
    )
}

/// The meaning of `generate_window_drawn_shown force step draw show from
/// count end size prompt`: the drawn loop, every token it puts out shown,
/// run natively.
pub(crate) fn drawn_shown_window<L: TermType, P: TermType, S: TermType>(
    (): (),
    step: NativeStep<L, P>,
    draw: NativeDraw<P>,
    (show, ()): (NativeShow<S>, ()),
    from: (Natural, S::Value),
) -> <ShownRest<S> as TermType>::Value {
    shown_rest::<L, P, S>(step, draw, show, from)
}

/// The draw that is the choice `choose` and keeps the generator.
fn chosen_draw<P: TermType>(choose: NativeFunction<P, Token>) -> NativeDraw<P> {
    Rc::new(move |scores| {
        let chosen = choose(scores)?;
        let kept: NativeFunction<Binary, Pair<Token, Binary>> =
            Rc::new(move |generator| Ok((chosen, generator)));
        Ok(kept)
    })
}

/// The meaning of `generate_window_shown force step choose show shown
/// count end size prompt`: the loop with a rolling window, every token
/// chosen and shown, run natively.
pub(crate) fn shown_window<L: TermType, P: TermType, S: TermType>(
    (): (),
    step: NativeStep<L, P>,
    choose: NativeFunction<P, Token>,
    (show, ()): (NativeShow<S>, ()),
    shown: S::Value,
) -> <ShownRest<S> as TermType>::Value {
    shown_rest::<L, P, S>(step, chosen_draw::<P>(choose), show, (Natural::zero(), shown))
}

/// The meaning of `generate_show decode append shown token`: the bytes of
/// `token` appended to `shown`.
pub(crate) fn shown_token<S: TermType>(
    decode: NativeFunction<List<Token>, List<Byte>>,
    append: NativeFunction<S, Function<List<Byte>, S>>,
    shown: S::Value,
    token: TokenId,
) -> Result<S::Value, ReferenceOverflow> {
    let bytes = decode(vec![token])?;
    append(shown)?(bytes)
}

/// The meaning of `generate_window force step choose count end size
/// prompt`: the loop with a rolling window, every token chosen, run
/// natively.
pub(crate) fn generated_window<L: TermType, P: TermType>(
    (): (),
    step: NativeStep<L, P>,
    choose: NativeFunction<P, Token>,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let draw = chosen_draw::<P>(choose);
    drawn_window::<L, P>((), step, draw, Natural::zero(), count, end, size, prompt)
}

/// The meaning of `generate_tokens force step choose count end state
/// token`: the loop, run natively.
pub(crate) fn generated<S: TermType, P: TermType>(
    (): (),
    step: NativeFunction<S, Function<Token, Pair<S, P>>>,
    choose: NativeFunction<P, Token>,
    count: Natural,
    end: Option<TokenId>,
    mut state: S::Value,
    mut token: TokenId,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    // A count past a u64 is more rounds than any run makes.
    let rounds = u64::try_from(&count).unwrap_or(u64::MAX);
    let mut tokens = Vec::new();
    for _ in 0..rounds {
        let (next, scores) = step(state)?(token)?;
        let chosen = choose(scores)?;
        tokens.push(chosen);
        if end == Some(chosen) {
            break;
        }
        (state, token) = (next, chosen);
    }
    Ok(tokens)
}

component_group! {
    /// The loop of a language model.
    pub struct Generations {
        family: "control",
        group: "generate",
        names: Naming::Prefixed(&["generate"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `generate_tokens force step choose count end state token`: the
    /// tokens a model of states `S` and scores `P` generates from `state`
    /// and `token`, `count` of them or fewer if the last is `end`.
    tokens<S = Binary, P = Binary> = "generate_tokens"
        : Function2<
            Force<S>,
            Function2<S, Token, Pair<S, P>>,
            Function5<Function<P, Token>, Binary, Optional<Token>, S, Token, List<Token>>,
        >
        => curried(generated::<S, P>),
        checked with checks::runs;

    /// `generate_window_place size place token`: where `token` goes in the
    /// window `place` of `size`, `pair width keep`; see the
    /// [module](self).
    window_place = "generate_window_place"
        : Function3<
            Pair<Binary, Binary>,
            Pair<Binary, List<Token>>,
            Token,
            Pair<Optional<List<Token>>, Pair<Binary, List<Token>>>,
        >
        => curried(|size: (Natural, Natural), window: Window, token: TokenId| {
            placed(&size, &window, token)
        }),
        checked with checks::places;

    /// `generate_window_next end count chosen`: none if `chosen` is `end`,
    /// and otherwise some count after it.
    window_next = "generate_window_next"
        : Function3<Optional<Token>, Binary, Token, Optional<Binary>>
        => curried(|end: Option<TokenId>, count: Natural, chosen: TokenId| {
            next(end, &count, chosen)
        });

    /// `generate_window_drawn force step draw seed count end size prompt`:
    /// the tokens a model of log entries `L` and scores `P` generates after
    /// `prompt` in a rolling window of `size`, `pair width keep`, its log
    /// empty at first and after every roll, each token drawn by `draw` from
    /// the scores and the generator, which begins at `seed` and goes on
    /// across the rolls: `count` of them, or fewer if the next would be
    /// `end`.
    window_drawn<L = Binary, P = Binary> = "generate_window_drawn"
        : Function2<
            Force<L>,
            Function2<List<L>, Token, Pair<L, P>>,
            Function<
                Function2<P, Binary, Pair<Token, Binary>>,
                Function5<Binary, Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
            >,
        >
        => curried(drawn_window::<L, P>),
        checked with checks::draws;

    /// `generate_window force step choose count end size prompt`: the
    /// same with the token `choose` picks from the scores.
    window<L = Binary, P = Binary> = "generate_window"
        : Function2<
            Force<L>,
            Function2<List<L>, Token, Pair<L, P>>,
            Function5<Function<P, Token>, Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(generated_window::<L, P>),
        checked with checks::windows;

    /// `generate_window_drawn_shown force step draw show from count end
    /// size prompt`: the tokens `generate_window_drawn` puts out from the
    /// generator's state `seed`, where `from` is `pair seed shown`, each
    /// shown by `show` on what is shown so far, `shown` at first, once it
    /// is found not to be the end: `pair tokens shown`, the tokens and
    /// what is shown after the last.
    window_drawn_shown<L = Binary, P = Binary, S = Binary> = "generate_window_drawn_shown"
        : Function2<
            Force<L>,
            Function2<List<L>, Token, Pair<L, P>>,
            Function3<
                Function2<P, Binary, Pair<Token, Binary>>,
                ShowType<S>,
                Pair<Binary, S>,
                ShownRest<S>,
            >,
        >
        => curried(drawn_shown_window::<L, P, S>),
        checked with checks::drawn_shows;

    /// `generate_window_shown force step choose show shown count end size
    /// prompt`: the same with the token `choose` picks from the scores.
    window_shown<L = Binary, P = Binary, S = Binary> = "generate_window_shown"
        : Function2<
            Force<L>,
            Function2<List<L>, Token, Pair<L, P>>,
            Function3<Function<P, Token>, ShowType<S>, S, ShownRest<S>>,
        >
        => curried(shown_window::<L, P, S>),
        checked with checks::shows;

    /// `generate_show decode append shown token`: the bytes `decode` gives
    /// `token`, appended to `shown` by `append`: the show of a loop whose
    /// text is bytes.
    show<S = List<Byte>> = "generate_show"
        : Function4<Function<List<Token>, List<Byte>>, Function2<S, List<Byte>, S>, S, Token, S>
        => curried(shown_token::<S>),
        checked with checks::token_shows;

    /// `generate_page_force page next`: the force of a page of a display's
    /// text, as far as a force reaches it: its cursor and the bytes it has
    /// pending, and not its display. It is `next` once it is done.
    page_force = "generate_page_force": Function2<Page, Church, Church>
        => binary(|_: PageState, next: u64| next),
        checked with checks::pages;
}
