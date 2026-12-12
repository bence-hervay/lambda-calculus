//! What the exponential costs: the exponentials of `k` numbers in a list.

use lambda_reduce::MachineOptions;
use lambda_term::Index;

use super::FloatElementary;
use crate::components::float::operands::{RANDOM, near_one};
use crate::cost::law::{Growth, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::list::{CONSTRUCTORS, EMPTY};
use crate::typed::Float;

/// The laws of the group.
pub(super) fn laws(elementary: &FloatElementary) -> Vec<Growth> {
    let exp = elementary.exp().term().term();
    let workload = Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let function = store.var(Index::ZERO);
        let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
        for number in near_one::<24, 8>(input) {
            let number = Float::<24, 8>::encode(&number, store).term();
            let element = store.app(function, number);
            list = store.app_many(cons, [element, list]);
        }
        let body = store.abs(list);
        store.app(body, exp)
    });
    vec![Growth {
        name: "float32_exp, the exponentials of k numbers".into(),
        workload,
        patterns: RANDOM.to_vec(),
        sizes: 8..=40,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Bounded { degree: 1, leading: 11_900..=19_800 },
    }]
}
