//! How the cost of making bytes a text grows with their length: in
//! proportion to it, every byte's bits read once to see what it is, and
//! once more if it goes on a character.

use lambda_reduce::MachineOptions;

use super::Utf8s;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::{Byte, List};

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// A line of 32 bytes, written for this law: characters of one, two,
/// three and four bytes, a character cut short by a space, and a byte that
/// starts none.
pub(super) const LINE: &[u8] = b"It's caf\xC3\xA9, \xE2\x98\x83 or \xF0\x9F\x98\x80: \xC3 \xFF.\n";

/// The laws of the group.
pub(super) fn laws(utf8s: &Utf8s) -> Vec<Growth> {
    let repair = utf8s.repair().term().term();
    vec![
        // The text of k lines: 2 876 beta-steps a line of 32 bytes, about
        // 90 a byte (2 944 without closed sharing), an exact polynomial
        // that closed_forms.md has.
        Growth {
            name: "utf8_repair (k × line)".into(),
            workload: Workload::new(move |library, input: Input| {
                let count = usize::try_from(input.size).expect("a size of a law is small");
                let bytes = List::<Byte>::encode(&LINE.repeat(count), library.store_mut()).term();
                library.store_mut().app(repair, bytes)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 2_150..=3_650 },
        },
    ]
}
