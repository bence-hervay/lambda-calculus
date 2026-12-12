//! What the two campaigns over reduction share: the families of closed
//! terms they draw from, the machine options every run is repeated under,
//! and normal order as the judge.
//!
//! | module        | contents                                                        |
//! |---------------|-----------------------------------------------------------------|
//! | [`options`]   | machine options, from collecting as often as possible to never  |
//! | [`judge`]     | the steppers with a budget; normal order judges the others      |
//! | [`effort`]    | what a case costs in operations, and its budget                 |
//! | [`choices`]   | decisions read from bytes, so that shrinking them simplifies    |
//! | [`deep`]      | terms whose closures reach across more than 63 binders          |
//! | [`pieces`]    | the terms and normal forms of the corpus applied to each other  |
//! | [`programs`]  | the library's linked components applied to encoded arguments   |
//! | [`types`]     | the types of the components, and unification                    |
//! | [`watch`]     | which case a round is on, for a round that seems stuck          |

// Each test file is a crate of its own and uses its own part of this module.
#![allow(dead_code)]

pub mod choices;
pub mod deep;
pub mod effort;
pub mod judge;
pub mod options;
pub mod pieces;
pub mod programs;
pub mod types;
pub mod watch;

pub use watch::watch;

use lambda_term::analysis::measure;
use lambda_term::testing::closed_trees;
use lambda_term::{TermId, TermStore, TermTree};
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

/// Where a term comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    /// Small closed terms drawn uniformly, as `lambda_term::testing` makes
    /// them.
    Uniform,
    /// Terms with runs of more than 63 binders: [`deep`].
    Deep,
    /// Cases of the corpus applied to each other: [`pieces`].
    Pieces,
    /// Components of the library applied to values: [`programs`].
    Programs,
}

impl Family {
    /// Every family.
    pub const ALL: [Self; 4] = [Self::Uniform, Self::Deep, Self::Pieces, Self::Programs];

    /// The fuel of every engine on a term of the family. Normal order is
    /// given ten times as much, and is the judge of what the others reach.
    pub const fn fuel(self) -> u64 {
        match self {
            Self::Uniform | Self::Deep => 256,
            Self::Pieces | Self::Programs => 1_000,
        }
    }

    /// The fuel of applicative order and call by value, which evaluate
    /// arguments that may never be needed: where they diverge on a term
    /// with a normal form, the term often grows with every step.
    pub const fn eager_fuel(self) -> u64 {
        match self {
            Self::Uniform | Self::Deep => 256,
            Self::Pieces | Self::Programs => 400,
        }
    }

    /// The recipes of the family's terms.
    pub fn recipes(self) -> BoxedStrategy<Recipe> {
        let bytes = |length| proptest::collection::vec(any::<u8>(), 0..length);
        match self {
            Self::Uniform => closed_trees(128).prop_map(Recipe::Uniform).boxed(),
            Self::Deep => bytes(96).prop_map(Recipe::Deep).boxed(),
            Self::Pieces => proptest::collection::vec(any::<pieces::Placement>(), 2..=4)
                .prop_map(Recipe::Pieces)
                .boxed(),
            Self::Programs => bytes(96).prop_map(Recipe::Programs).boxed(),
        }
    }
}

/// How to make one term of a family: what proptest generates and shrinks.
#[derive(Clone, Debug)]
pub enum Recipe {
    /// A uniform term.
    Uniform(TermTree),
    /// The bytes a deep term is decoded from.
    Deep(Vec<u8>),
    /// The pieces and their sides.
    Pieces(Vec<pieces::Placement>),
    /// The bytes a program is decoded from.
    Programs(Vec<u8>),
}

/// A term ready to be reduced, and how to show it.
pub struct Sample {
    /// The store that holds the term.
    pub store: TermStore,
    /// The term.
    pub term: TermId,
    /// The term as text, for failure messages and for the list of what was
    /// found.
    pub text: String,
    /// Whether the term is known to have a normal form that normal order
    /// takes more steps to reach than can be run.
    pub beyond_normal_order: bool,
}

impl Recipe {
    /// Makes the term.
    pub fn sample(&self) -> Sample {
        match self {
            Self::Uniform(tree) => {
                let mut store = TermStore::new();
                let term = store.insert_tree(tree);
                Sample::described(store, term, false)
            }
            Self::Deep(bytes) => {
                let mut store = TermStore::new();
                let term = deep::term(bytes, &mut store);
                Sample::described(store, term, false)
            }
            Self::Pieces(placements) => {
                let pieces::Sample { store, term, beyond_normal_order } =
                    pieces::sample(placements);
                Sample::described(store, term, beyond_normal_order)
            }
            Self::Programs(bytes) => {
                let program = programs::program(bytes);
                Sample {
                    store: program.store,
                    term: program.term,
                    text: program.text,
                    beyond_normal_order: false,
                }
            }
        }
    }
}

impl Sample {
    /// A sample whose text is the term in the named notation.
    pub fn described(store: TermStore, term: TermId, beyond_normal_order: bool) -> Self {
        Self { text: describe(&store, term), store, term, beyond_normal_order }
    }
}

/// The largest term, in nodes of its tree, that is written out in full.
const PRINTABLE_TREE_NODES: u64 = 20_000;

/// A term in the named notation, or its dimensions if it is too large to
/// write out.
pub fn describe(store: &TermStore, term: TermId) -> String {
    let measurements = measure(store, term);
    if measurements.tree_nodes > PRINTABLE_TREE_NODES {
        return format!(
            "<a term of {} tree nodes, {} distinct, height {}>",
            measurements.tree_nodes, measurements.distinct_nodes, measurements.height
        );
    }
    lambda_syntax::named::print(store, term)
}

/// Reads a term the campaign found, written in the named notation with
/// the components of the library by name.
pub fn read(text: &str) -> Sample {
    let (store, term) = programs::read(text);
    Sample { store, term, text: text.to_owned(), beyond_normal_order: false }
}

/// How the properties are run: on `quick` cases each in the suite, always
/// the same ones, or on as many as the environment variable
/// `PROPTEST_CASES` asks for, drawn afresh.
///
/// The suite draws the same cases every time because a few terms in many
/// thousands take minutes, in work the engines do not count (see the
/// campaigns' documentation): drawn afresh, one now and then would hold up
/// the suite. Failures are not persisted: one found is minimised and kept
/// in the list of what the campaign found, in the file of the property.
pub fn configuration(quick: u32) -> ProptestConfig {
    let from_environment = ProptestConfig::default();
    let (cases, rng_seed) = match std::env::var_os("PROPTEST_CASES") {
        Some(_) => (from_environment.cases, from_environment.rng_seed),
        None => (quick, RngSeed::Fixed(QUICK_SEED)),
    };
    ProptestConfig { cases, rng_seed, failure_persistence: None, ..from_environment }
}

/// The seed of the cases the suite draws.
const QUICK_SEED: u64 = 1;
