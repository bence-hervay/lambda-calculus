//! How the cost of the conversions grows with the bytes: in proportion
//! to them, every byte's eight bits made or read once.

use lambda_reduce::MachineOptions;

use super::Blcs;
use super::types::BlcStream;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::{Byte, List};

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// A line of 16 bytes, from both ends of the range.
const LINE: &[u8] = b"\0\xFFOnce upon a\x80\x7F";

/// `count` lines.
fn lines(input: Input) -> Vec<u8> {
    LINE.repeat(usize::try_from(input.size).expect("a size of a law is small"))
}

/// The laws of the group.
pub(super) fn laws(blcs: &Blcs) -> Vec<Growth> {
    let from_bytes = blcs.from_bytes().term().term();
    let to_bytes = blcs.to_bytes().term().term();
    vec![
        // The stream of k lines: the same on both machines, an exact
        // polynomial that closed_forms.md has.
        Growth {
            name: "blc_from_bytes (k × line)".into(),
            workload: Workload::new(move |library, input: Input| {
                let bytes = List::<Byte>::encode(&lines(input), library.store_mut()).term();
                library.store_mut().app(from_bytes, bytes)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 1_000..=1_650 },
        },
        // The bytes of a stream of k lines: a sixth more without closed
        // sharing, an exact polynomial that closed_forms.md has.
        Growth {
            name: "blc_to_bytes (k × line)".into(),
            workload: Workload::new(move |library, input: Input| {
                let stream = BlcStream::encode(&lines(input), library.store_mut()).term();
                library.store_mut().app(to_bytes, stream)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 1_420..=2_750 },
        },
    ]
}
