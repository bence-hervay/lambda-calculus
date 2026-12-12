//! How the costs of matrix operations grow with the dimension and with the
//! size of the entries.
//!
//! Against the dimension `n`, the matrices are `n × n` booleans, the bits
//! of an input of `n²` bits row by row, and the operations on them cost a
//! fixed number of beta-steps ([`same`]), so that what grows is the
//! plumbing: the cost less six steps for each of the `n³` multiplications
//! and `n³` additions of a product (`n²` of each for a matrix times a
//! vector). Against the size of the entries, the matrices are `2 × 2` and
//! the entries binary numerals of the input's size.

use lambda_reduce::MachineOptions;

use lambda_term::TermId;

use super::Matrices;
use crate::components::data::vector::laws::{
    ANY_ENTRIES, applied, booleans, integers, negation, numerals, same, signed_pair, two_numbers,
};
use crate::cost::law::{Growth, Input, Law, Pattern, Shape, SharingPair, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Signed};

/// The `n × n` matrix of booleans of an input of size `n`: the `n²` bits
/// of the input's pattern, row by row.
pub(in crate::components::data) fn square(library: &mut Library, input: Input) -> TermId {
    let side = usize::try_from(input.size).unwrap_or(usize::MAX);
    let bits = input.pattern.bits(input.size.saturating_mul(input.size));
    let rows: Vec<Vec<bool>> = bits.chunks(side.max(1)).map(<[bool]>::to_vec).collect();
    <List<List<Boolean>>>::encode(&rows, library.store_mut()).term()
}

/// The `2 × 2` matrix of the [two numbers](two_numbers) of an input, the
/// one on the diagonal and the other off it.
fn square_of_numerals(library: &mut Library, input: Input) -> TermId {
    let [number, other] = two_numbers(input);
    let rows = vec![vec![number.clone(), other.clone()], vec![other, number]];
    <List<List<Binary>>>::encode(&rows, library.store_mut()).term()
}

/// The `2 × 2` matrix of the [signed pair](signed_pair) of an input,
/// the positive one on the diagonal and the negative one off it.
fn square_of_integers(library: &mut Library, input: Input) -> TermId {
    let [positive, negative] = signed_pair(input);
    let rows = vec![vec![positive.clone(), negative.clone()], vec![negative, positive]];
    <List<List<Signed>>>::encode(&rows, library.store_mut()).term()
}

/// The laws of the group: how its costs grow, and the rule its product is
/// written by.
pub(super) fn laws(matrices: &Matrices) -> Vec<Law> {
    let mut laws: Vec<Law> = growth(matrices).into_iter().map(Law::from).collect();
    laws.push(Law::Sharing(transposed_once()));
    laws
}

/// The rule the product is written by: what does not depend on the row is
/// computed outside its binder. Written under it, the transposition is done
/// again for every row, which at `n = 8` costs more than half as much
/// again.
fn transposed_once() -> SharingPair {
    let product_of = |function: &'static str| {
        Workload::new(move |library: &mut Library, input: Input| {
            let function = library.parse(function).expect("the data family is defined");
            let matrix = square(library, input);
            let store = library.store_mut();
            let same = same(store).term();
            let truth = Boolean::encode(&true, store).term();
            applied(store, function, &[same, same, truth, matrix, matrix])
        })
    };
    SharingPair {
        rule: "what does not depend on a binder is computed outside it".into(),
        unshared: product_of(
            "λadd multiply zero a b. \
             (λdot. map (λrow. map (dot row) (matrix_transpose b)) a) \
             (vector_dot_with add multiply zero)",
        ),
        shared: product_of("matrix_multiply_with"),
        input: Input { size: 8, pattern: Pattern::Alternating },
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 140,
    }
}

/// The laws of growth of the group.
fn growth(matrices: &Matrices) -> Vec<Growth> {
    // The dimensions are the inputs', so the handles are used as bare
    // terms and the sizes of their types are placeholders.
    let transpose = matrices.transpose::<Boolean, 0, 0>().term().term();
    let map = matrices.map::<Boolean, Boolean, 0, 0>().term().term();
    let zip_with = matrices.zip_with::<Boolean, Boolean, Boolean, 0, 0>().term().term();
    let apply_with = matrices.apply_with::<Boolean, 0, 0>().term().term();
    let multiply_with = matrices.multiply_with::<Boolean, 0, 0, 0>().term().term();
    let binary_apply = matrices.binary_apply::<0, 0>().term().term();
    let binary_multiply = matrices.binary_multiply::<0, 0, 0>().term().term();
    let integer_apply = matrices.integer_apply::<0, 0>().term().term();
    let integer_multiply = matrices.integer_multiply::<0, 0, 0>().term().term();
    let fixed_apply = matrices.fixed_apply::<0, 0, 0>().term().term();
    let fixed_multiply = matrices.fixed_multiply::<0, 0, 0, 0>().term().term();
    vec![
        // The machine that shares no closed subterm takes 16k².
        Growth {
            name: "matrix_transpose x".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square(library, input);
                applied(library.store_mut(), transpose, &[matrix])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 11..=18 },
        },
        // Three steps of `not` an entry.
        Growth {
            name: "matrix_map not x".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square(library, input);
                let store = library.store_mut();
                let not = negation(store);
                applied(store, map, &[not, matrix])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 9..=14 },
        },
        Growth {
            name: "matrix_zip_with same x x".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square(library, input);
                let store = library.store_mut();
                let same = same(store).term();
                applied(store, zip_with, &[same, matrix, matrix])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 15..=24 },
        },
        // Ten steps of plumbing an entry, and the two operations.
        Growth {
            name: "matrix_apply_with same same true x v".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square(library, input);
                let vector = booleans(library, input);
                let store = library.store_mut();
                let same = same(store).term();
                let truth = Boolean::encode(&true, store).term();
                applied(store, apply_with, &[same, same, truth, matrix, vector])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 17..=28 },
        },
        // Ten steps of plumbing for every multiplication, and the two
        // operations.
        Growth {
            name: "matrix_multiply_with same same true x x".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square(library, input);
                let store = library.store_mut();
                let same = same(store).term();
                let truth = Boolean::encode(&true, store).term();
                applied(store, multiply_with, &[same, same, truth, matrix, matrix])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=9,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 3, leading: 17..=28 },
        },
        // Four multiplications of 2k ones, each of which is a subtraction
        // and an addition (see the laws of binary_multiply), so linear in
        // the pairs of bits; 320k on the machine that shares no closed
        // subterm. The laws start at two pairs, since 3 = 11 is multiplied
        // by an addition alone.
        Growth {
            name: "binary_matrix_apply x v (2 × 2 of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square_of_numerals(library, input);
                let vector = numerals(library, input, 2);
                applied(library.store_mut(), binary_apply, &[matrix, vector])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 222..=370 },
        },
        // Eight multiplications of 2k ones, made by four multipliers; 512k
        // on the machine that shares no closed subterm.
        Growth {
            name: "binary_matrix_multiply x x (2 × 2 of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square_of_numerals(library, input);
                applied(library.store_mut(), binary_multiply, &[matrix, matrix])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 366..=610 },
        },
        // The same with signed integers, the negative ones off the
        // diagonal: the signs add a constant, and the machine that shares
        // no closed subterm takes 320k and 512k.
        Growth {
            name: "integer_matrix_apply x v (2 × 2 of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square_of_integers(library, input);
                let vector = integers(library, input, 2);
                applied(library.store_mut(), integer_apply, &[matrix, vector])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 222..=370 },
        },
        Growth {
            name: "integer_matrix_multiply x x (2 × 2 of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square_of_integers(library, input);
                applied(library.store_mut(), integer_multiply, &[matrix, matrix])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 366..=610 },
        },
        // At the scale of the 2k bits, the integer forms above and a
        // rescaling of every entry, linear: 20k + 95 more for the two
        // entries of the product with a vector, 40k + 205 for the four of
        // the product of matrices.
        Growth {
            name: "fixed_matrix_apply 2k x v (2 × 2 of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square_of_integers(library, input);
                let vector = integers(library, input, 2);
                let store = library.store_mut();
                let scale = Church::encode(&input.size, store).term();
                applied(store, fixed_apply, &[scale, matrix, vector])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 237..=395 },
        },
        Growth {
            name: "fixed_matrix_multiply 2k x x (2 × 2 of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let matrix = square_of_integers(library, input);
                let store = library.store_mut();
                let scale = Church::encode(&input.size, store).term();
                applied(store, fixed_multiply, &[scale, matrix, matrix])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 396..=660 },
        },
    ]
}
