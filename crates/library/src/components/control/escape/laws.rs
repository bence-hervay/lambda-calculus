//! How the cost of escapable statements grows with their number, and what
//! leaving early saves.
//!
//! The statements change nothing, so that the slope of a law is what
//! sequencing costs, and the state is `true`, which costs nothing to read
//! back.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::Escapes;
use crate::components::control::state::{Nesting, chain};
use crate::cost::law::{Growth, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::{Boolean, List};

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// A law on `escape_run statements true`, with the statements made from
/// the size by `statements`.
fn run(
    escapes: &Escapes,
    name: &'static str,
    statements: impl Fn(&mut lambda_term::TermStore, u64) -> TermId + 'static,
    shape: Shape,
) -> Growth {
    let run = escapes.run::<Boolean>().term().term();
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let store = library.store_mut();
            let statements = statements(store, input.size);
            let truth = Boolean::encode(&true, store).term();
            store.app_many(run, [statements, truth])
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=24,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// The laws of the group.
pub(super) fn laws(escapes: &Escapes) -> Vec<Growth> {
    let sequence = escapes.sequence::<Boolean>().term().term();
    let skip = escapes.skip::<Boolean>().term().term();
    let exit = escapes.exit::<Boolean>().term().term();
    let statement = escapes.statement::<List<Boolean>>().term().term();
    let while_loop = escapes.while_loop::<List<Boolean>>().term().term();
    let run_lists = escapes.run::<List<Boolean>>().term().term();
    vec![
        // Two beta-steps for the sequence, one for the skip: what
        // `state_sequence` costs.
        run(
            escapes,
            "escape_run (escape_sequence escape_skip (… escape_skip)): k, to the right",
            move |store, size| chain(store, sequence, skip, size, Nesting::Right),
            Shape::Polynomial { degree: 1, leading: 2..=4 },
        ),
        // Leaving first skips the rest at no cost when the sequences nest
        // to the right: the same six beta-steps whatever follows.
        run(
            escapes,
            "escape_run (escape_sequence escape_exit (k skips, to the right))",
            move |store, size| {
                let rest = chain(store, sequence, skip, size, Nesting::Right);
                store.app_many(sequence, [exit, rest])
            },
            Shape::Polynomial { degree: 0, leading: 5..=8 },
        ),
        // To the left, every sequence that is left costs the beta-steps of
        // handing it the rest.
        run(
            escapes,
            "escape_run (escape_sequence (escape_sequence escape_exit …) escape_skip): k, to the left",
            move |store, size| {
                let mut statements = exit;
                for _ in 0..size {
                    statements = store.app_many(sequence, [statements, skip]);
                }
                statements
            },
            Shape::Polynomial { degree: 1, leading: 2..=4 },
        ),
        // A loop over the cells of a list, as `loop_while` runs it in the
        // laws of the loops: seven beta-steps for the condition, five for
        // the step and two to make it escapable, and the loop's own.
        Growth {
            name: "escape_run (escape_while (λl. l false (λh t. true)) (escape_statement (λl. l l (λh t. t)))) x"
                .into(),
            workload: Workload::new(move |library, input| {
                let condition = library.parse("λl. l false (λh t. true)").expect("closed");
                let rest = library.parse("λl. l l (λh t. t)").expect("closed");
                let store = library.store_mut();
                let body = store.app(statement, rest);
                let loop_term = store.app_many(while_loop, [condition, body]);
                let list = <List<Boolean>>::encode(&input.bits(), store).term();
                store.app_many(run_lists, [loop_term, list])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 12..=20 },
        },
    ]
}
