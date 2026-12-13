//! What the exponentials cost: the exponentials of `k` numbers in a list,
//! in binary32 and in binary64.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId};

use super::FloatElementary;
use crate::components::float::operands::{RANDOM, near_one};
use crate::cost::law::{Growth, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::list::{CONSTRUCTORS, EMPTY};
use crate::typed::Float;

/// The laws of the group.
pub(super) fn laws(elementary: &FloatElementary) -> Vec<Growth> {
    vec![
        Growth {
            name: "float32_exp, the exponentials of k numbers".into(),
            workload: exponentials::<24, 8>(elementary.exp().term().term()),
            patterns: RANDOM.to_vec(),
            sizes: 8..=40,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 9930..=17_760 },
        },
        Growth {
            name: "float64_exp, the exponentials of k numbers".into(),
            workload: exponentials::<53, 11>(elementary.exp_binary64().term().term()),
            patterns: RANDOM.to_vec(),
            sizes: 4..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 42_800..=74_800 },
        },
    ]
}

/// `(λf. [f x₁, …, f xₖ]) exp`: the exponential of `k` numbers near one,
/// the exponential shared by all of them.
fn exponentials<const P: usize, const W: usize>(exp: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let function = store.var(Index::ZERO);
        let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
        for number in near_one::<P, W>(input) {
            let number = Float::<P, W>::encode(&number, store).term();
            let element = store.app(function, number);
            list = store.app_many(cons, [element, list]);
        }
        let body = store.abs(list);
        store.app(body, exp)
    })
}
