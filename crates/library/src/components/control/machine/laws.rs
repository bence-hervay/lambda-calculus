//! How the cost of a run grows with the instructions it carries out.
//!
//! The laws in beta-steps run a loop for a number of rounds that the size
//! sets, so that the slope of a law is what a round costs: the addition of
//! the counter machine, two instructions a round on unary registers, and
//! the countdown of the stack machine, seven instructions a round on a
//! binary numeral, its arithmetic included. The laws of memory are stated
//! as the [family's](super::super::memory) are: `64k` rounds, on a machine
//! that collects at every chance.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::form::{CompileOptions, Form};
use super::{Machines, counter, stack};
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::components::control::state::store::StoreLayout;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::Unary;
use crate::typed::number::Binary;

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The rounds of the countdown for each unit of size: enough that a round
/// of a law costs what a round costs on average.
const ROUNDS: u64 = 16;

/// The term that runs the addition, compiled to `form`, on `r0 = rounds`
/// and `r1 = 0`: `rounds` rounds of a decrement and an increment.
fn addition(library: &mut Library, form: Form, rounds: u64) -> TermId {
    let program = counter::programs::add();
    let compiled = counter::compile_with(&program, library, CompileOptions { form })
        .expect("the standard library has the machine");
    let store = library.store_mut();
    let values = [rounds, 0].map(|value| Unary::encode(&value, store).term());
    let registers = program.layout().construct_terms(&values, store).expect("two registers");
    store.app(compiled.term(), registers)
}

/// The term that runs the countdown, compiled to `form`, from `rounds`.
fn countdown(library: &mut Library, form: Form, rounds: u64) -> TermId {
    let program = stack::programs::countdown::<Binary>();
    let compiled = stack::compile_with(&program, library, CompileOptions { form })
        .expect("the standard library has the machine");
    let store = library.store_mut();
    let start = Binary::encode(&Natural::from(rounds), store).term();
    let memory = program.layout().construct_terms(&[start], store).expect("one variable");
    store.app(compiled.term(), memory)
}

/// A law of a machine run for `rounds(k)` rounds of `run`.
fn law(
    name: String,
    run: fn(&mut Library, Form, u64) -> TermId,
    form: Form,
    rounds: fn(u64) -> u64,
    unit: Unit,
    shape: Shape,
) -> Growth {
    let (sizes, machine) = match unit {
        Unit::PeakSurvivors => (2..=16, COLLECTING),
        Unit::BetaSteps | Unit::Instructions | Unit::Thunks => (2..=12, MachineOptions::DEFAULT),
    };
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            run(library, form, rounds(input.size))
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes,
        unit,
        machine,
        shape,
    }
}

/// The laws of the group.
pub(super) fn laws(_machines: &Machines) -> Vec<Growth> {
    let exactly = |leading| Shape::Polynomial { degree: 1, leading };
    let bounded = |degree, leading| Shape::Bounded { degree, leading };
    let units = |k| k;
    let sixteen = |k| ROUNDS * k;
    let sixty_four = |k| ROUNDS_PER_SIZE * k;
    let mut laws = Vec::new();
    for (form, add, count) in [
        // The addition is exact, and its closed form is pinned; the
        // countdown varies with the bits its subtraction carries through.
        // Without closed sharing, the threaded form takes a few
        // beta-steps a round more; the listed form, whose code is data,
        // takes the same.
        (Form::Threaded, 33..=54, 1230..=2050),
        // A listed instruction is fetched and taken apart besides: up to
        // twice the beta-steps of a threaded one.
        (Form::Listed, 52..=86, 2520..=4200),
    ] {
        laws.push(law(
            format!("counter machine, r1 := r0 + r1 from r0 = k, {form}"),
            addition,
            form,
            units,
            Unit::BetaSteps,
            exactly(add),
        ));
        laws.push(law(
            format!("stack machine, while v0 ≠ 0 {{ v0 := v0 − 1 }} from 16k, {form}"),
            countdown,
            form,
            sixteen,
            Unit::BetaSteps,
            bounded(1, count),
        ));
    }
    for (form, add, count) in [
        // Every increment leaves the register a suspended successor of
        // the registers before it, which the next increment builds on
        // until the end: a few objects a round, somewhat more without
        // closed sharing. The countdown reads its number every round and
        // keeps the same objects however long it runs.
        (Form::Threaded, 310..=760, 80..=155),
        // Listed, the same shapes, a little higher.
        (Form::Listed, 400..=880, 85..=170),
    ] {
        laws.push(law(
            format!("counter machine, r1 := r0 + r1 from r0 = 64k, {form}"),
            addition,
            form,
            sixty_four,
            Unit::PeakSurvivors,
            bounded(1, add),
        ));
        laws.push(law(
            format!("stack machine, while v0 ≠ 0 {{ v0 := v0 − 1 }} from 64k, {form}"),
            countdown,
            form,
            sixty_four,
            Unit::PeakSurvivors,
            bounded(0, count),
        ));
    }
    laws
}
