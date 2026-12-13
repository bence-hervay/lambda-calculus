use std::cell::Cell;

use lambda_reduce::Fuel;
use lambda_term::{Index, TermDigest, TermId, TermStore, term_digest};

use super::{
    Application, ArgumentVisitor, Arguments, Built, Component, ComponentIdentity, Constant,
    Evaluator, Held, HeldName, HeldTerm, Kept, Log, Native, Observer, Origin, Output, Passed,
    Shared, SharedValue, Stage, Staged, StagedError, TermCell, native,
};
use crate::StandardLibrary;
use crate::components::model::llama::{Multiplier, RescaledRows, Rescaling, WeightMatrix};
use crate::encoding::{DecodeError, Encoding};
use crate::number::{Integer, Natural};
use crate::typed::{List, Signature, Signed, TermType, Typed};

/// `integer_add x y`: `x + y`.
struct Add;

impl Component for Add {
    const NAME: &'static str = "integer_add";
    type Arguments = (Signed, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (x, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(x + y)
    }
}

/// `integer_multiply x y`: `x · y`.
struct Multiply;

impl Component for Multiply {
    const NAME: &'static str = "integer_multiply";
    type Arguments = (Signed, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (x, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(x * y)
    }
}

/// `accumulator_dot u v`: a [`Multiply`] and an [`Add`] an entry.
struct Dot;

impl Component for Dot {
    const NAME: &'static str = "accumulator_dot";
    type Arguments = (List<Signed>, List<Signed>);
    type Result = Signed;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (u, v): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        u.iter().zip(v).try_fold(Integer::zero(), |sum, (x, y)| {
            let product = evaluator.apply::<Multiply>((x, y))?;
            evaluator.apply::<Add>((&sum, &product))
        })
    }
}

/// `model_llama_rescale z r`: `⟦z · m⟧_s`.
struct Rescale;

impl Component for Rescale {
    const NAME: &'static str = "model_llama_rescale";
    type Arguments = (Signed, Rescaling);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (z, r): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok((z * Integer::from(r.multiplier.clone())).shift_right_rounded(r.shift))
    }
}

/// `model_llama_apply w x`: a [`Dot`] and a [`Rescale`] a row, the matrix
/// held.
struct Apply;

impl Component for Apply {
    const NAME: &'static str = "model_llama_apply";
    type Arguments = (Constant<RescaledRows>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        matrix
            .value()
            .rows_with_multipliers()
            .map(|(row, multiplier)| {
                let sum = evaluator.apply::<Dot>((&row.to_vec(), x))?;
                evaluator.apply::<Rescale>((&sum, multiplier))
            })
            .collect()
    }
}

fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}

/// A stage for every application, whatever the component.
fn always(stage: Stage) -> impl FnMut(&ComponentIdentity) -> Stage {
    move |_: &ComponentIdentity| stage
}

/// `integer_add` with a native definition that subtracts.
struct WrongAdd;

impl Component for WrongAdd {
    const NAME: &'static str = "integer_add";
    type Arguments = (Signed, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (x, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(x - y)
    }
}

/// `integer_add`, read back as a list.
struct AddAsList;

impl Component for AddAsList {
    const NAME: &'static str = "integer_add";
    type Arguments = (Signed, Signed);
    type Result = List<Signed>;

    fn native<E: Evaluator>(_: &mut E, _: Passed<'_, Self>) -> Result<Vec<Integer>, E::Error> {
        Ok(Vec::new())
    }
}

/// A component the library does not define.
struct Missing;

impl Component for Missing {
    const NAME: &'static str = "no_such_definition";
    type Arguments = (Signed,);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (x,): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(x.clone())
    }
}

#[test]
fn a_reduced_application_gives_what_the_native_definition_gives() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (left, right) = (integers(&[3, -1, 4, 0, 9]), integers(&[2, 7, -1, 5, -3]));
    let expected = native::<Dot>((&left, &right));
    assert_eq!(expected, Integer::from(-32));
    assert_eq!(Native.apply::<Dot>((&left, &right)), Ok(expected.clone()));
    for stage in [Stage::Native, Stage::Reduce, Stage::Compare, Stage::Descend] {
        let mut staged = Staged::new(&mut library, always(stage), Fuel::steps(100_000));
        assert_eq!(staged.apply::<Dot>((&left, &right)), Ok(expected.clone()), "{stage}");
    }
}

#[test]
fn a_definition_the_library_lacks_is_named_in_the_error() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut staged = Staged::new(&mut library, always(Stage::Native), Fuel::steps(100));
    let error = staged.apply::<Missing>((&Integer::from(1),)).expect_err("no definition");
    assert_eq!(error, StagedError::Undefined { name: "no_such_definition" });
    assert!(error.to_string().contains("no_such_definition"), "{error}");
    assert_eq!(ComponentIdentity::of::<Missing>(&library), None);
}

#[test]
fn a_native_definition_that_disagrees_with_its_term_is_caught_by_comparing() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (x, y) = (Integer::from(5), Integer::from(3));
    let identity = ComponentIdentity::of::<WrongAdd>(&library).expect("integer_add");
    // Natively the evaluator trusts the definition; reduced it is right.
    let mut trusting = Staged::new(&mut library, always(Stage::Native), Fuel::steps(10_000));
    assert_eq!(trusting.apply::<WrongAdd>((&x, &y)), Ok(Integer::from(2)));
    let mut reducing = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(10_000));
    assert_eq!(reducing.apply::<WrongAdd>((&x, &y)), Ok(Integer::from(8)));
    let mut comparing = Staged::new(&mut library, always(Stage::Compare), Fuel::steps(10_000));
    let error = comparing.apply::<WrongAdd>((&x, &y)).expect_err("a disagreement");
    let StagedError::Disagreement { component, reduced, native } = &error else {
        panic!("a disagreement, not {error}");
    };
    assert_eq!((*component, reduced.as_str(), native.as_str()), (identity, "8", "2"));
    assert!(error.to_string().contains("integer_add"), "{error}");
}

#[test]
fn a_reduction_past_its_fuel_is_an_error_of_its_component() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let identity = ComponentIdentity::of::<Dot>(&library).expect("accumulator_dot");
    let (left, right) = (integers(&[3, -1, 4]), integers(&[2, 7, -1]));
    let mut staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(10));
    let error = staged.apply::<Dot>((&left, &right)).expect_err("too little fuel");
    assert!(
        matches!(&error, StagedError::Reduction { component, .. } if *component == identity),
        "{error}"
    );
    assert!(error.to_string().contains("accumulator_dot"), "{error}");
}

#[test]
fn a_normal_form_of_another_type_is_an_error_of_its_component() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (x, y) = (Integer::from(5), Integer::from(3));
    let mut staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(10_000));
    let error = staged.apply::<AddAsList>((&x, &y)).expect_err("not a list");
    assert!(
        matches!(&error, StagedError::Decode { component, .. } if component.name == "integer_add")
    );
}

/// What a journal keeps of an application: the component, the stage,
/// the descents around it, whether it was reduced, and the names of the
/// inputs held.
type Entry = (&'static str, Stage, u32, bool, Vec<String>);

/// A journal of every application.
#[derive(Default)]
struct Journal {
    entered: Vec<(&'static str, u32, Vec<String>)>,
    finished: Vec<Entry>,
}

/// The names of the held and kept inputs, and a mark for every value.
#[derive(Default)]
struct Names(Vec<String>);

impl ArgumentVisitor for Names {
    fn value<M: Encoding>(&mut self, _: &M::Value) {
        self.0.push("value".to_owned());
    }

    fn held<M: Encoding>(&mut self, held: &Held<M::Value>) {
        self.0.push(held.name().to_string());
    }

    fn kept<M: Encoding>(&mut self, kept: &Kept<M::Value>) {
        self.0.push(format!("{} ({})", kept.name(), kept.len()));
    }

    fn built<V, T: TermType>(&mut self, held: &HeldTerm<V, T>) {
        self.0.push(format!("{} (built)", held.name()));
    }

    fn shared<M: Encoding>(&mut self, shared: &SharedValue<'_, M::Value>) {
        self.0.push(match shared.origin() {
            Origin::Value => "shared value".to_owned(),
            Origin::Row { of, row } => format!("{of} row {row}"),
            Origin::Entry { of, entry } => format!("{of} entry {entry}"),
        });
    }
}

impl Observer for Journal {
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>) {
        let mut names = Names::default();
        C::Arguments::visit(arguments, &mut names);
        self.entered.push((application.component.name, application.descents.get(), names.0));
    }

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let name = application.component.name;
        let held = self.entered.iter().rev().find(|entered| entered.0 == name);
        let names = held.map(|entered| entered.2.clone()).unwrap_or_default();
        let reduced = application.reduction.is_some();
        self.finished.push((name, application.stage, application.descents.get(), reduced, names));
    }
}

#[test]
fn a_journal_has_an_entry_an_application_inside_its_descents_with_its_inputs_by_name() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let multiplier = |m: u64, s: u64| Multiplier { multiplier: Natural::from(m), shift: s };
    let rows = vec![integers(&[1, 2, -3]), integers(&[0, 4, 5])];
    let matrix = WeightMatrix::new(rows, vec![multiplier(3, 1), multiplier(1, 0)]).unwrap();
    let matrix = Held::new(HeldName::new("layer 0 query"), matrix);
    let x = integers(&[5, -6, 7]);
    let policy = |component: &ComponentIdentity| match component.name {
        "model_llama_apply" | "accumulator_dot" => Stage::Descend,
        "model_llama_rescale" => Stage::Reduce,
        _ => Stage::Native,
    };
    let mut staged =
        Staged::with_observer(&mut library, policy, Journal::default(), Fuel::steps(100_000));
    let product = staged.apply::<Apply>((&matrix, &x)).expect("a product");
    assert_eq!(product, native::<Apply>((&matrix, &x)));
    let journal = staged.into_observer();
    let names: Vec<(&str, u32)> =
        journal.finished.iter().map(|(name, _, descents, _, _)| (*name, *descents)).collect();
    let entry = [("integer_multiply", 2), ("integer_add", 2)];
    let mut expected = Vec::new();
    for _ in 0..2 {
        for _ in 0..3 {
            expected.extend(entry);
        }
        expected.extend([("accumulator_dot", 1), ("model_llama_rescale", 1)]);
    }
    expected.push(("model_llama_apply", 0));
    assert_eq!(names, expected, "children finish before their parents");
    for (name, stage, _, reduced, _) in &journal.finished {
        assert_eq!(*reduced, *stage == Stage::Reduce, "{name} reduced only when asked to");
    }
    let (_, _, _, _, inputs) = journal.finished.last().expect("the product");
    assert_eq!(inputs, &["layer 0 query".to_owned(), "value".to_owned()]);
}

/// `integer_add c x`, the constant `c` passed as the term built for it.
struct AddBuilt;

impl Component for AddBuilt {
    const NAME: &'static str = "integer_add";
    type Arguments = (Built<Integer, Signed>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (c, x): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(c.value() + x)
    }
}

/// `value` held as `name`, its term built in `library`.
fn built(library: &mut crate::Library, name: &str, value: i64) -> HeldTerm<Integer, Signed> {
    let value = Integer::from(value);
    let term = Signed::encode(&value, library.store_mut());
    HeldTerm::new(Held::new(HeldName::new(name), value), term, library.store())
}

#[test]
fn a_built_constant_is_passed_as_its_term_and_shown_by_its_name() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let offset = built(&mut library, "offset", -12);
    let x = Integer::from(5);
    assert_eq!(native::<AddBuilt>((&offset, &x)), Integer::from(-7));
    let fuel = Fuel::steps(10_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Compare), Journal::default(), fuel);
    assert_eq!(staged.apply::<AddBuilt>((&offset, &x)), Ok(Integer::from(-7)));
    let journal = staged.into_observer();
    let (_, _, _, reduced, inputs) = &journal.finished[0];
    assert!(reduced);
    assert_eq!(inputs, &["offset (built)".to_owned(), "value".to_owned()]);
}

#[test]
#[should_panic(expected = "the term of `offset` is in another store")]
fn a_built_constant_from_another_store_is_refused() {
    let mut other = StandardLibrary::new().library;
    let offset = built(&mut other, "offset", 3);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let x = Integer::from(5);
    let mut staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(10_000));
    let _ = staged.apply::<AddBuilt>((&offset, &x));
}

#[test]
fn equal_terms_in_two_stores_have_equal_digests_and_others_differ() {
    let first = StandardLibrary::new().library;
    let second = StandardLibrary::new().library;
    let dot = ComponentIdentity::of::<Dot>(&first).expect("accumulator_dot");
    assert_eq!(Some(dot), ComponentIdentity::of::<Dot>(&second));
    let others = [
        ComponentIdentity::of::<Add>(&first),
        ComponentIdentity::of::<Multiply>(&first),
        ComponentIdentity::of::<Rescale>(&first),
        ComponentIdentity::of::<Apply>(&first),
    ];
    for other in others {
        let other = other.expect("a definition");
        assert_ne!(other.digest, dot.digest, "{other} against {dot}");
    }
    let mut store = TermStore::new();
    let zero = store.var(Index::ZERO);
    let one = store.var(Index::new(1));
    let identity = store.abs(zero);
    let constant = store.abs_many(2, one);
    let first_of_two = store.abs_many(2, zero);
    let digests = [identity, constant, first_of_two].map(|term| term_digest(&store, term));
    assert_ne!(digests[0], digests[1]);
    assert_ne!(digests[1], digests[2]);
    assert_eq!(digests[0].to_string().len(), 32);
}

#[test]
fn a_digest_walks_a_term_a_million_nodes_deep() {
    // The body of the Church numeral for a million, one application a
    // level.
    let mut store = TermStore::new();
    let (successor, zero) = (store.var(Index::new(1)), store.var(Index::ZERO));
    let mut body = zero;
    for _ in 0..1_000_000 {
        body = store.app(successor, body);
    }
    let numeral = store.abs_many(2, body);
    let one = store.app(successor, zero);
    let shorter = store.abs_many(2, one);
    let digest: TermDigest = term_digest(&store, numeral);
    assert_ne!(digest, term_digest(&store, shorter));
    assert_eq!(digest, term_digest(&store, numeral));
}

#[test]
fn every_stage_is_known_by_its_name() {
    for stage in Stage::ALL {
        assert_eq!(stage.name().parse::<Stage>(), Ok(stage));
    }
    assert!("halfway".parse::<Stage>().is_err());
}

#[test]
fn a_held_matrix_is_encoded_as_its_value() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let multiplier = Multiplier { multiplier: Natural::one(), shift: 0 };
    let matrix = WeightMatrix::new(vec![integers(&[1, -1])], vec![multiplier]).unwrap();
    let held = Held::new(HeldName::new("m"), matrix.clone());
    let x = integers(&[2, 3]);
    let store = library.store_mut();
    let terms = <<Apply as Component>::Arguments as Arguments>::encode(&(&held, &x), store);
    assert_eq!(terms[0], RescaledRows::encode(&matrix, store).term());
    assert_eq!(terms.len(), 2);
}

/// The metrics of every application reduced, in order.
#[derive(Default)]
struct Reductions(Vec<lambda_reduce::MachineMetrics>);

impl Observer for Reductions {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        self.0.extend(application.reduction);
    }
}

#[test]
fn a_held_matrix_applied_again_costs_what_a_fresh_machine_counts() {
    // The second application finds the matrix compiled by the first, and
    // still counts what a machine made for its term alone counts.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let multiplier = |m: u64, s: u64| Multiplier { multiplier: Natural::from(m), shift: s };
    let rows = vec![integers(&[1, 2, -3]), integers(&[0, 4, 5]), integers(&[-6, 0, 7])];
    let multipliers = vec![multiplier(3, 1), multiplier(1, 0), multiplier(181, 7)];
    let matrix = Held::new(HeldName::new("m"), WeightMatrix::new(rows, multipliers).unwrap());
    let x = integers(&[5, -6, 7]);
    let fuel = Fuel::steps(1_000_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Reduce), Reductions::default(), fuel);
    let first = staged.apply::<Apply>((&matrix, &x)).expect("a product");
    let second = staged.apply::<Apply>((&matrix, &x)).expect("a product");
    assert_eq!((&first, &second), (&native::<Apply>((&matrix, &x)), &first));
    let reductions = staged.into_observer().0;
    assert_eq!(reductions.len(), 2);
    assert_eq!(reductions[1], reductions[0]);
    let function = library.lookup(Apply::NAME).expect("the model family");
    let store = library.store_mut();
    let terms = <<Apply as Component>::Arguments as Arguments>::encode(&(&matrix, &x), store);
    let applied = store.app_many(function, terms);
    let fresh = library.normalize(applied, fuel).expect("a normal form");
    assert_eq!(reductions[0], fresh.metrics);
}

thread_local! {
    /// How often [`Counted`] has encoded a value on this thread.
    static ENCODINGS: Cell<usize> = const { Cell::new(0) };
}

/// The term of an argument of the kind `A`.
fn encoded<A: super::Argument>(passed: &A::Passed<'_>, store: &mut TermStore) -> TermId {
    A::encode(passed, store)
}

/// How often [`Counted`] has encoded a value on this thread.
fn encodings() -> usize {
    ENCODINGS.with(Cell::get)
}

/// A list of integers, encoded as [`List`] of [`Signed`] and counted.
struct Counted;

impl TermType for Counted {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        <List<Signed>>::signature()
    }
}

impl Encoding for Counted {
    fn encode(value: &Vec<Integer>, store: &mut TermStore) -> Typed<Self> {
        ENCODINGS.with(|count| count.set(count.get() + 1));
        Typed::assume(<List<Signed>>::encode(value, store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<Integer>, DecodeError> {
        <List<Signed>>::decode(store, term)
    }
}

/// `accumulator_dot u v`, both vectors shared and counted.
struct SharedDot;

impl Component for SharedDot {
    const NAME: &'static str = "accumulator_dot";
    type Arguments = (Shared<Counted>, Shared<Counted>);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (u, v): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(u.iter().zip(v.value()).map(|(x, y)| x * y).sum())
    }
}

#[test]
fn a_held_constant_is_encoded_once_in_each_store_a_run_moves_on_to() {
    let held = Held::new(HeldName::new("c"), integers(&[4, -1, 7]));
    let (mut first, mut second) = (TermStore::new(), TermStore::new());
    let start = encodings();
    let term = encoded::<Constant<Counted>>(&&held, &mut first);
    assert_eq!(encoded::<Constant<Counted>>(&&held, &mut first), term);
    assert_eq!(encodings() - start, 1);
    assert_eq!(term, <List<Signed>>::encode(held.value(), &mut first).term());
    let moved = encoded::<Constant<Counted>>(&&held, &mut second);
    assert_eq!(encoded::<Constant<Counted>>(&&held, &mut second), moved);
    assert_eq!(encodings() - start, 2, "once in each store");
    assert_eq!(moved, <List<Signed>>::encode(held.value(), &mut second).term());
    // Used alternately, two stores build the term at every change.
    assert_eq!(encoded::<Constant<Counted>>(&&held, &mut first), term);
    assert_eq!(encoded::<Constant<Counted>>(&&held, &mut second), moved);
    assert_eq!(encodings() - start, 4);
}

#[test]
fn a_vector_passed_to_every_row_and_every_row_are_encoded_once_however_often_applied() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let rows = vec![integers(&[1, 2, -3]), integers(&[0, 4, 5]), integers(&[-6, 0, 7])];
    let matrix = Held::new(HeldName::new("m"), rows.clone());
    let x = integers(&[5, -6, 7]);
    let cell = TermCell::new();
    let start = encodings();
    let mut staged = Staged::new(&mut library, always(Stage::Compare), Fuel::steps(100_000));
    for _ in 0..2 {
        for (index, row) in rows.iter().enumerate() {
            let product =
                staged.apply::<SharedDot>((matrix.row(index), SharedValue::new(&x, &cell)));
            assert_eq!(product, Ok(native::<Dot>((row, &x))));
        }
    }
    assert_eq!(encodings() - start, rows.len() + 1, "three rows and the vector");
}

#[test]
fn a_row_of_a_held_matrix_and_an_entry_kept_are_subterms_of_the_whole() {
    let mut store = TermStore::new();
    let rows = vec![integers(&[1, 2]), integers(&[-3, 4]), integers(&[5, -6])];
    let matrix = Held::new(HeldName::new("m"), rows.clone());
    let whole = encoded::<Constant<List<List<Signed>>>>(&&matrix, &mut store);
    let size = store.len();
    for row in 0..rows.len() {
        let _ = encoded::<Shared<List<Signed>>>(&matrix.row(row), &mut store);
    }
    assert_eq!(store.len(), size, "the rows were in the matrix's term");
    let kept = Kept::with_entries(HeldName::new("k"), rows);
    assert_eq!(encoded::<Log<List<Signed>>>(&&kept, &mut store), whole);
    let _ = encoded::<Shared<List<Signed>>>(&kept.entry(2), &mut store);
    assert_eq!(store.len(), size);
}

/// `model_llama_apply m x` whose native passes every row of `m` and `x`
/// shared to a counted dot product.
struct SharedApply;

impl Component for SharedApply {
    const NAME: &'static str = "model_llama_apply";
    type Arguments = (Constant<RescaledRows>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let cell = TermCell::new();
        let x = SharedValue::new(x, &cell);
        matrix
            .value()
            .multipliers()
            .iter()
            .enumerate()
            .map(|(row, multiplier)| {
                let sum = evaluator.apply::<SharedDot>((matrix.row(row), x))?;
                evaluator.apply::<Rescale>((&sum, multiplier))
            })
            .collect()
    }
}

#[test]
fn a_journal_names_a_row_of_a_held_matrix_by_the_matrix_and_the_row() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let multiplier = |m: u64, s: u64| Multiplier { multiplier: Natural::from(m), shift: s };
    let rows = vec![integers(&[1, 2, -3]), integers(&[0, 4, 5])];
    let matrix = WeightMatrix::new(rows, vec![multiplier(3, 1), multiplier(1, 0)]).unwrap();
    let matrix = Held::new(HeldName::new("layer 0 query"), matrix);
    let x = integers(&[5, -6, 7]);
    let policy = |component: &ComponentIdentity| match component.name {
        "model_llama_apply" => Stage::Descend,
        _ => Stage::Reduce,
    };
    let mut staged =
        Staged::with_observer(&mut library, policy, Journal::default(), Fuel::steps(100_000));
    let product = staged.apply::<SharedApply>((&matrix, &x)).expect("a product");
    assert_eq!(product, native::<Apply>((&matrix, &x)));
    let journal = staged.into_observer();
    let dots: Vec<&Vec<String>> = journal
        .entered
        .iter()
        .filter(|(name, _, _)| *name == "accumulator_dot")
        .map(|(_, _, names)| names)
        .collect();
    let named = |row: usize| vec![format!("layer 0 query row {row}"), "shared value".to_owned()];
    assert_eq!(dots, [&named(0), &named(1)]);
}
