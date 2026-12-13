//! The loop on a tiny made-up model, against the native loop: reduced as
//! one term, computed natively, both and compared, and descended into with
//! every step and every choice compared.

use std::collections::BTreeMap;

use lambda_reduce::Fuel;

use super::tiny::{self, Table};
use super::{Generate, Generation};
use crate::components::model::llama::components::Choose;
use crate::components::text::token::TokenId;
use crate::evaluation::{
    Application, Component, ComponentIdentity, Constant, Evaluator, Held, HeldName, Observer,
    Output, Passed, Stage, Staged,
};
use crate::number::{Integer, Natural};
use crate::typed::number::Signed;
use crate::typed::{List, Pair, Token};
use crate::{Library, StandardLibrary};

/// The tiny model's step as a component.
struct Step;

impl Component for Step {
    const NAME: &'static str = "tiny_step";
    type Arguments = (Constant<Table>, Token, Token);
    type Result = Pair<Token, List<Signed>>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, earlier, later): Passed<'_, Self>,
    ) -> Result<(TokenId, Vec<Integer>), E::Error> {
        Ok((*later, tiny::scores(table.value(), *earlier, *later)))
    }
}

/// The tiny model: its step, and the first greatest score's token.
struct Tiny;

impl Generation for Tiny {
    const NAME: &'static str = "tiny_generate";
    type Constants = Constant<Table>;
    type State = Token;
    type Scores = List<Signed>;
    type Step = Step;
    type Choice = Choose;
}

/// The standard library with the tiny model's step and loop.
fn library() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let step = tiny::step(&mut library);
    library.insert("tiny_step", step).expect("a new name");
    let generate = "λtable. generate_tokens force_binary (tiny_step table) model_llama_choose";
    library.define("tiny_generate", generate).expect("a new name");
    library
}

/// The tokens the tiny model generates, by its native loop.
fn generated(count: u64, end: Option<TokenId>, earlier: TokenId, later: TokenId) -> Vec<TokenId> {
    tiny::generated(&tiny::table(), count, end, (earlier, later))
}

/// The runs the tests make: counts, ends and the two tokens to start from.
fn runs() -> Vec<(u64, Option<TokenId>, TokenId, TokenId)> {
    let token = TokenId::new;
    let mut runs = Vec::new();
    for count in [0, 1, 5, 12] {
        for end in [None, Some(token(0)), Some(token(3))] {
            for (earlier, later) in [(token(0), token(1)), (token(3), token(2))] {
                runs.push((count, end, earlier, later));
            }
        }
    }
    runs
}

/// Counts the applications of every component, by name, and how many
/// descents enclose them.
#[derive(Default)]
struct Counted(BTreeMap<(&'static str, u32), usize>);

impl Observer for Counted {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let key = (application.component.name, application.descents.get());
        *self.0.entry(key).or_default() += 1;
    }
}

#[test]
fn the_tiny_model_generates_what_the_native_loop_does_at_every_stage() {
    let mut library = library();
    let table = Held::new(HeldName::new("table"), tiny::table());
    for stage in [Stage::Native, Stage::Reduce, Stage::Compare, Stage::Descend] {
        // Descended into, every step and every choice is compared.
        let policy = move |component: &ComponentIdentity| {
            if component.name == Tiny::NAME { stage } else { Stage::Compare }
        };
        let mut staged = Staged::new(&mut library, policy, Fuel::DEFAULT);
        for (count, end, earlier, later) in runs() {
            let count_value = Natural::from(count);
            let tokens = staged
                .apply::<Generate<Tiny>>((&table, &count_value, &end, &earlier, &later))
                .unwrap_or_else(|error| panic!("{stage:?}, {count} tokens: {error}"));
            let expected = generated(count, end, earlier, later);
            assert_eq!(tokens, expected, "{stage:?}: {count}, {end:?}, {earlier:?}, {later:?}");
        }
    }
}

#[test]
fn the_end_token_is_put_out_and_ends_the_run() {
    let start = (TokenId::new(0), TokenId::new(1));
    let unended = generated(12, None, start.0, start.1);
    let ended = generated(12, Some(unended[2]), start.0, start.1);
    let first = unended.iter().position(|&token| token == unended[2]).expect("there");
    assert_eq!(ended, unended[..=first]);
    // The table's runs go round a cycle that holds both ends of the tests.
    for end in [0, 3] {
        assert!(unended.contains(&TokenId::new(end)), "{unended:?}");
    }
}

#[test]
fn a_run_descended_into_applies_one_step_and_one_choice_a_token() {
    let mut library = library();
    let table = Held::new(HeldName::new("table"), tiny::table());
    let policy = |component: &ComponentIdentity| {
        if component.name == Tiny::NAME { Stage::Descend } else { Stage::Reduce }
    };
    let mut staged = Staged::with_observer(&mut library, policy, Counted::default(), Fuel::DEFAULT);
    let (earlier, later) = (TokenId::new(3), TokenId::new(2));
    let tokens = staged
        .apply::<Generate<Tiny>>((&table, &Natural::from(9_u64), &None, &earlier, &later))
        .expect("generated");
    assert_eq!(tokens.len(), 9);
    let counted = staged.into_observer().0;
    let expected: BTreeMap<(&'static str, u32), usize> =
        [(("model_llama_choose", 1), 9), (("tiny_generate", 0), 1), (("tiny_step", 1), 9)].into();
    assert_eq!(counted, expected);
}
