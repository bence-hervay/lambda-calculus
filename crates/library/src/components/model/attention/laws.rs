//! How the cost of attention grows with its heads: every head adds what it
//! costs alone, and nothing is shared between heads, not even a head given
//! twice.

use lambda_reduce::MachineOptions;

use super::{Attention, HeadWeights};
use crate::components::model::draws::{Draws, array};
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, SharingPair, Unit, Workload};
use crate::number::Integer;

/// The bits of every weight and entry, and the scale: every number lies
/// between −1 and 1, as in the dense models of the transformer group.
pub(super) const BITS: u64 = 4;

/// The number of positions and every width: of a position, of a key and of
/// a value.
pub(super) const WIDTH: usize = 4;

/// The most heads drawn.
pub(super) const MAXIMUM_HEADS: u64 = 8;

/// A sequence of [`WIDTH`] positions of [`WIDTH`] entries.
pub(super) type Sequence = [[Integer; WIDTH]; WIDTH];

/// A head whose every matrix is [`WIDTH`] × [`WIDTH`].
pub(super) type DenseHead = HeadWeights<WIDTH, WIDTH>;

/// The patterns of the laws: random weights, on two seeds.
const PATTERNS: [Pattern; 2] = [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// A sequence, then the first `count` of [`MAXIMUM_HEADS`] heads, all from
/// one draw of the pattern, so that the heads drawn for `h + 1` are those
/// drawn for `h` and one more.
///
/// # Panics
///
/// Panics if `count` is more than [`MAXIMUM_HEADS`].
pub(super) fn drawn(pattern: Pattern, count: u64) -> (Sequence, Vec<DenseHead>) {
    assert!(count <= MAXIMUM_HEADS, "{count} heads, of at most {MAXIMUM_HEADS}");
    let width = WIDTH as u64;
    let mut draws = Draws::new(pattern, (1 + 4 * MAXIMUM_HEADS) * width * width, BITS);
    let sequence = array(draws.matrix(width, width));
    let heads = (0..count)
        .map(|_| HeadWeights {
            query: array(draws.matrix(width, width)),
            key: array(draws.matrix(width, width)),
            value: array(draws.matrix(width, width)),
            output: array(draws.matrix(width, width)),
        })
        .collect();
    (sequence, heads)
}

/// `model_multi_head_hard s heads sequence` on the heads that `heads`
/// makes of those [`drawn`] for the input, and the sequence drawn with
/// them.
pub(super) fn with_heads(
    attention: Attention,
    heads: impl Fn(Vec<DenseHead>) -> Vec<DenseHead> + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let (sequence, drawn) = drawn(input.pattern, input.size);
        let store = library.store_mut();
        attention
            .multi_head_hard::<{ BITS as usize }, WIDTH, WIDTH, WIDTH>()
            .apply_to(BITS, store)
            .apply_to(heads(drawn), store)
            .apply_to(sequence, store)
            .term()
            .term()
    })
}

/// The head with its output projection doubled: what the head given twice
/// adds, exactly.
pub(super) fn doubled(head: DenseHead) -> DenseHead {
    let output = head.output.map(|row| row.map(|weight| &weight + &weight));
    HeadWeights { output, ..head }
}

/// The first head drawn given twice, against that head once with its
/// output projection doubled: the two compute the same, and the machine
/// does all the work of the head twice.
fn given_twice(attention: Attention) -> SharingPair {
    SharingPair {
        rule: "a head given twice is computed twice: give it once, its output doubled".into(),
        unshared: with_heads(attention, |heads| [heads.clone(), heads].concat()),
        shared: with_heads(attention, |heads| heads.into_iter().map(doubled).collect()),
        input: Input { size: 1, pattern: Pattern::Random(Seed(1)) },
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 180,
    }
}

/// The laws of the group.
pub(super) fn laws(attention: &Attention) -> Vec<Law> {
    let attention = *attention;
    vec![
        // Every head computes its own queries, keys, values and scores, and
        // projects what every position receives: what one costs does not
        // depend on the others, and a head more adds what it costs and one
        // sum of two matrices. A head of width 4 on four positions costs
        // from 57 354 to 62 293 beta-steps, and to 67 813 on the machine
        // that shares no closed subterm, most of it in its products.
        Law::Growth(Growth {
            name: "model_multi_head_hard s (h dense heads, width 4, 4 bits) sequence".into(),
            workload: with_heads(attention, |heads| heads),
            patterns: PATTERNS.to_vec(),
            sizes: 1..=MAXIMUM_HEADS,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 43_000..=80_000 },
        }),
        Law::Sharing(given_twice(attention)),
    ]
}
