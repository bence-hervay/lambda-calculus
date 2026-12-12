//! How the cost of a forward pass grows: with the shape of a model whose
//! weights are dense, with the bits of those weights, and with the number
//! of blocks of the demonstrations.

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::{TermId, TermStore};

use super::Transformers;
use super::demonstration::{DEMONSTRATION_SCALE, Demonstration};
use super::native::SelectionRule;
use super::weights::{BLOCK, BlockWeights, FEED_FORWARD, FeedForwardWeights, MODEL, Weights};
use crate::components::model::attention::HeadWeights;
use crate::components::model::attention::head::RECORD as HEAD;
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::{Encoding, list};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{Church, List, Signed};

/// The bits of every weight of the models whose shape grows.
pub(in crate::components::model) const DENSE_BITS: u64 = 4;

/// The width of the models whose bits grow.
pub(super) const DENSE_WIDTH: u64 = 4;

/// The most bits a weight of a dense model has.
const MAXIMUM_BITS: u64 = 32;

/// The weights of a dense model, drawn one after the other. A weight of
/// `bits` bits has the magnitude the pattern gives a number of that many
/// bits and a sign that alternates along rows and columns. On a random
/// pattern every weight has a random sign and random bits below a one at
/// the top, taken from one draw of the pattern for the model's width: a
/// weight of `b + 1` bits is the weight of `b` bits with one more bit of
/// precision, so that a model's cost grows smoothly with its bits.
struct Draws {
    pattern: Pattern,
    bits: u64,
    /// The random bits of the weights not yet drawn, [`MAXIMUM_BITS`] a
    /// weight, the last weight's first.
    random: Vec<bool>,
}

impl Draws {
    /// The weights of a model of width `width` with weights of `bits` bits:
    /// eight matrices of `width × width` and two vectors of `width`.
    fn new(pattern: Pattern, width: u64, bits: u64) -> Self {
        assert!((1..=MAXIMUM_BITS).contains(&bits), "a weight of {bits} bits");
        let weights = 8 * width * width + 2 * width;
        let random = match pattern {
            Pattern::Random(_) => {
                // A pattern's top bit is always a one: it is left out.
                let mut drawn = pattern.bits(weights * MAXIMUM_BITS + 1);
                drawn.pop();
                drawn
            }
            Pattern::Ones | Pattern::Power | Pattern::Alternating => Vec::new(),
        };
        Self { pattern, bits, random }
    }

    /// The weight in row `row` and column `column`.
    fn weight(&mut self, row: usize, column: usize) -> Integer {
        let (magnitude, negative) = match self.pattern {
            Pattern::Random(_) => {
                let start = self.random.len() - MAXIMUM_BITS as usize;
                let slot = self.random.split_off(start);
                // The sign, then the bits below the top one, the most
                // significant first.
                let below = slot[1..self.bits as usize].iter().rev().copied();
                (Natural::from_bits(below.chain([true])), slot[0])
            }
            Pattern::Ones | Pattern::Power | Pattern::Alternating => {
                (self.pattern.natural(self.bits), (row + column) % 2 == 1)
            }
        };
        let number = Integer::from(magnitude);
        if negative { -number } else { number }
    }

    /// A matrix of `rows` rows of `columns` weights.
    fn matrix(&mut self, rows: u64, columns: u64) -> Vec<Vec<Integer>> {
        (0..rows as usize)
            .map(|row| (0..columns as usize).map(|column| self.weight(row, column)).collect())
            .collect()
    }

    /// A vector of `length` weights.
    fn vector(&mut self, length: u64) -> Vec<Integer> {
        (0..length as usize).map(|column| self.weight(0, column)).collect()
    }
}

/// The rows of a matrix of `N` columns, as an array of `M`.
fn array<const M: usize, const N: usize>(rows: Vec<Vec<Integer>>) -> [[Integer; N]; M] {
    let rows: Vec<[Integer; N]> = rows.into_iter().map(entries).collect();
    rows.try_into().unwrap_or_else(|_| unreachable!("as many rows as asked for"))
}

/// The entries of a vector, as an array of `N`.
fn entries<const N: usize>(entries: Vec<Integer>) -> [Integer; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("as many entries as asked for"))
}

/// The weights of the dense model of width `N` with weights of `bits`
/// bits: the value whose term [`dense_forward`] builds, drawn in the same
/// order.
pub(super) fn dense_weights<const N: usize>(bits: u64, pattern: Pattern) -> Weights<N, N, N, N, N> {
    let width = N as u64;
    let mut draws = Draws::new(pattern, width, bits);
    let embedding = array(draws.matrix(width, width));
    let positions = array(draws.matrix(width, width));
    let query = array(draws.matrix(width, width));
    let key = array(draws.matrix(width, width));
    let value = array(draws.matrix(width, width));
    let hidden = array(draws.matrix(width, width));
    let output = array(draws.matrix(width, width));
    let unembedding = array(draws.matrix(width, width));
    let hidden_bias = entries(draws.vector(width));
    let output_bias = entries(draws.vector(width));
    Weights {
        embedding,
        positions,
        blocks: vec![BlockWeights {
            attention: HeadWeights { query, key, value },
            feed_forward: FeedForwardWeights { hidden, hidden_bias, output, output_bias },
        }],
        unembedding,
    }
}

/// The tokens a dense model of width `width` is run on: 0, 1, …,
/// `width − 1`.
pub(in crate::components::model) fn dense_tokens(width: u64) -> Vec<Natural> {
    (0..width).map(Natural::from).collect()
}

/// The term of a model of one block in which every shape is `width`
/// (tokens, positions, the width of a position, of a key and of the hidden
/// layer), with dense weights of `bits` bits at the scale `bits`, so that
/// every weight lies between −1 and 1.
pub(in crate::components::model) fn dense_model(
    store: &mut TermStore,
    width: u64,
    bits: u64,
    pattern: Pattern,
) -> TermId {
    let mut draws = Draws::new(pattern, width, bits);
    let mut matrix = |store: &mut TermStore, rows: u64, columns: u64| {
        <List<List<Signed>>>::encode(&draws.matrix(rows, columns), store).term()
    };
    let embedding = matrix(store, width, width);
    let positions = matrix(store, width, width);
    let query = matrix(store, width, width);
    let key = matrix(store, width, width);
    let value = matrix(store, width, width);
    let hidden = matrix(store, width, width);
    let output = matrix(store, width, width);
    let unembedding = matrix(store, width, width);
    let hidden_bias = <List<Signed>>::encode(&draws.vector(width), store).term();
    let output_bias = <List<Signed>>::encode(&draws.vector(width), store).term();
    let head = HEAD.construct([query, key, value], store);
    let layer = FEED_FORWARD.construct([hidden, hidden_bias, output, output_bias], store);
    let block = BLOCK.construct([head, layer], store);
    // The list of the one block.
    let empty = list::CONSTRUCTORS.construct(list::EMPTY, &[], store);
    let blocks = list::CONSTRUCTORS.construct(list::CELL, &[block, empty], store);
    MODEL.construct([embedding, positions, blocks, unembedding], store)
}

/// `model_forward_hard s weights tokens` for a dense model of width
/// `width` with weights of `bits` bits, on the tokens 0, 1, …, `width − 1`.
pub(super) fn dense_forward(
    library: &mut Library,
    width: u64,
    bits: u64,
    pattern: Pattern,
) -> TermId {
    let forward = library.lookup("model_forward_hard").expect("the model family is loaded");
    let store = library.store_mut();
    let scale = Church::encode(&bits, store).term();
    let weights = dense_model(store, width, bits, pattern);
    let tokens = <List<Binary>>::encode(&dense_tokens(width), store).term();
    let applied = store.app(forward, scale);
    let applied = store.app(applied, weights);
    store.app(applied, tokens)
}

/// The workload of a law in the width, at [`DENSE_BITS`].
pub(super) fn by_width(library: &mut Library, input: Input) -> TermId {
    dense_forward(library, input.size, DENSE_BITS, input.pattern)
}

/// The workload of a law in the bits, at [`DENSE_WIDTH`].
pub(super) fn by_bits(library: &mut Library, input: Input) -> TermId {
    dense_forward(library, DENSE_WIDTH, input.size, input.pattern)
}

/// The tokens a stacked demonstration is run on: the eight bits the
/// pattern gives a number of eight bits, two to a token, the least
/// significant first. `ones` gives 3 3 3 3, `power` 0 0 0 2 and
/// `alternating` 2 2 2 2.
pub(in crate::components::model) fn pattern_tokens(pattern: Pattern) -> [Natural; 4] {
    let bits = pattern.bits(8);
    std::array::from_fn(|position| {
        Natural::from(u64::from(bits[2 * position]) + 2 * u64::from(bits[2 * position + 1]))
    })
}

/// The patterns of the stacked demonstrations: three different sequences
/// of tokens.
const TOKEN_PATTERNS: [Pattern; 3] = [Pattern::Ones, Pattern::Power, Pattern::Alternating];

/// The patterns of the dense models: two draws of random weights.
pub(in crate::components::model) const DENSE_PATTERNS: [Pattern; 2] =
    [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// `model_forward_hard` on the demonstration with its block stacked as
/// many times as the size says, on the tokens the pattern gives.
fn stacked(transformers: Transformers, demonstration: Demonstration) -> Workload {
    Workload::new(move |library, input| {
        let base = demonstration.weights();
        let copies = usize::try_from(input.size).unwrap_or(usize::MAX);
        let weights = Weights { blocks: vec![base.blocks[0].clone(); copies], ..base };
        let store = library.store_mut();
        transformers
            .forward::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard)
            .apply_to(DEMONSTRATION_SCALE as u64, store)
            .apply_to(weights, store)
            .apply_to(pattern_tokens(input.pattern), store)
            .term()
            .term()
    })
}

/// The laws of the group: how a forward pass grows with the shape and the
/// bits of a dense model, in work and at its peak, and with the blocks of
/// the demonstrations.
pub(super) fn laws(transformers: &Transformers) -> Vec<Law> {
    let transformers = *transformers;
    let growth = |name: &'static str, workload, patterns: &[Pattern], sizes, shape| Growth {
        name: name.into(),
        workload,
        patterns: patterns.to_vec(),
        sizes,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    };
    vec![
        // Every matrix of the block is n × n and is applied to n positions:
        // n³ products of a weight and an entry, each with its sum, in each
        // of the seven matrix products and in the scores: from 1 242n³ to
        // 1 441n³, and to 1 562n³ on the machine that shares no closed
        // subterm.
        Law::Growth(growth(
            "model_forward_hard s (dense weights, width n, 4 bits) tokens",
            Workload::new(by_width),
            &DENSE_PATTERNS,
            3..=8,
            Shape::Bounded { degree: 3, leading: 1_000..=1_800 },
        )),
        // A product adds its second operand once for every signed digit of
        // its first that is not zero, and a sum or a rounding costs a few
        // steps a bit: the terms in b still weigh at these sizes, and the
        // count per b² falls by about an eighth from 14 bits to 20: from
        // 1 900b² to 2 317b², and to 2 421b² on the machine that shares no
        // closed subterm.
        Law::Growth(growth(
            "model_forward_hard s (dense weights, width 4, b bits) tokens",
            Workload::new(by_bits),
            &DENSE_PATTERNS,
            14..=20,
            Shape::Bounded { degree: 2, leading: 1_600..=2_700 },
        )),
        // From the third copy of the block on, every copy costs what the
        // third does: an exact count a block for given tokens, 30 302 to
        // 30 368 (31 746 on the machine that shares no closed subterm).
        Law::Growth(growth(
            "model_forward_hard (reversal with its block k times) tokens",
            stacked(transformers, Demonstration::Reversal),
            &TOKEN_PATTERNS,
            2..=6,
            Shape::Polynomial { degree: 1, leading: 23_000..=38_000 },
        )),
        // The same, with a count a block that depends on which positions
        // the tokens point at: only the value rows selected are computed.
        // 24 396 to 26 370 (27 607 on the machine that shares no closed
        // subterm).
        Law::Growth(growth(
            "model_forward_hard (indirection with its block k times) tokens",
            stacked(transformers, Demonstration::Indirection),
            &TOKEN_PATTERNS,
            2..=6,
            Shape::Polynomial { degree: 1, leading: 18_500..=33_000 },
        )),
        // What is alive at once grows with the weights and the sequence,
        // both n²: the peak on a machine that collects whenever the heap
        // has doubled, from the start.
        Law::Growth(Growth {
            unit: Unit::PeakSurvivors,
            machine: MachineOptions {
                collection: CollectionPolicy::STRESS,
                ..MachineOptions::DEFAULT
            },
            ..growth(
                "model_forward_hard s (dense weights, width n, 4 bits) tokens, at its peak",
                Workload::new(by_width),
                &DENSE_PATTERNS,
                5..=8,
                Shape::Bounded { degree: 2, leading: 95..=180 },
            )
        }),
    ]
}
