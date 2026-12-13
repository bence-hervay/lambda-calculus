//! How the cost of a split grows with the length of the text: in
//! proportion to it, every character read once out of its bytes, tested
//! by each step, and written out once as bytes.

use lambda_reduce::MachineOptions;

use super::{SplitStep, Splits, split_term};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::Text;

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The steps of `SmolLM2`'s tokenizer.
const STEPS: [SplitStep; 2] = [SplitStep::Digits, SplitStep::Gpt2];

/// The step of the tokenizers of Llama 3 and `BitNet`.
const LLAMA3: [SplitStep; 1] = [SplitStep::Llama3];

/// A line of prose, 30 bytes, that takes the cases of the pattern prose
/// takes most: words after a space, a contraction, a number cut into
/// digits, punctuation, a character of two bytes, and a line break before
/// the next line.
pub(in crate::components::text) const LINE: &str = "It's 42 days, I'd say: café.\n";

/// The law of the pieces of k lines of prose by `steps`.
fn law(splits: &Splits, name: &'static str, steps: &'static [SplitStep], shape: Shape) -> Growth {
    let pieces = splits.pieces().term().term();
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            let splitter = split_term(steps, library.store_mut(), DEFAULT_NODE_LIMIT)
                .expect("a splitter is far below the limit")
                .term()
                .term();
            let count = usize::try_from(input.size).expect("a size of a law is small");
            let text = Text::encode(&LINE.repeat(count), library.store_mut()).term();
            library.store_mut().app_many(pieces, [splitter, text])
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 1..=16,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// The laws of the group.
pub(super) fn laws(splits: &Splits) -> Vec<Growth> {
    vec![
        // The pieces of k lines of prose, by the steps of SmolLM2: 5 590
        // beta-steps a line of 30 bytes, about 190 a byte (5 940 without
        // closed sharing). It is no exact polynomial with closed sharing.
        law(
            splits,
            "split_pieces (digits, gpt2) (k × line)",
            &STEPS,
            Shape::Bounded { degree: 1, leading: 4_400..=7_300 },
        ),
        // By the pattern of Llama 3, an exact polynomial (closed_forms.md
        // has it): a tenth less a line than by the steps of SmolLM2, which
        // cut every digit off on its own.
        law(
            splits,
            "split_pieces (llama3) (k × line)",
            &LLAMA3,
            Shape::Polynomial { degree: 1, leading: 3_800..=6_600 },
        ),
    ]
}
