//! The model run natively over the window's positions, through a staged
//! evaluator at the positions measured: what the parts other than
//! products took, and the inputs of every product at one position.

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::sampling::SplitMix64;
use lambda_library::components::model::llama::components::Choose;
use lambda_library::components::model::llama::{ModelForward, ModelWeights, WeightMatrix};
use lambda_library::evaluation::{
    Application, ArgumentVisitor, Arguments as _, Component, ComponentIdentity, Evaluator, Held,
    HeldTerm, Kept, Observer, Output, Passed, SharedValue, Stage, Staged,
};
use lambda_library::typed::{List, Signed};
use lambda_library::{Encoding, Integer, StandardLibrary, TermType};
use lambda_reduce::Fuel;
use lambda_term::TermStore;

use super::super::project::Tally;
use super::PARTS;
use super::measure::Matrix;
use super::request::Request;
use crate::failure::Failure;

/// What the visitor of a product's arguments found: the matrix's name and
/// the vector.
#[derive(Default)]
pub struct Inputs {
    pub matrix: Option<String>,
    pub vector: Option<Vec<Integer>>,
}

impl ArgumentVisitor for Inputs {
    fn value<M: Encoding>(&mut self, value: &M::Value) {
        if let Some(vector) = (value as &dyn Any).downcast_ref::<Vec<Integer>>() {
            self.vector = Some(vector.clone());
        }
    }

    fn held<M: Encoding>(&mut self, held: &Held<M::Value>) {
        self.matrix = Some(held.name().as_str().to_owned());
    }

    fn kept<M: Encoding>(&mut self, _: &Kept<M::Value>) {}

    fn built<V, T: TermType>(&mut self, _: &HeldTerm<V, T>) {}

    fn shared<M: Encoding>(&mut self, _: &SharedValue<'_, M::Value>) {}

    fn applied<M: Encoding>(&mut self, _: &'static str, _: &SharedValue<'_, M::Value>) {}
}

/// Tallies the parts at the positions measured, and keeps the inputs of
/// the products at one of them.
pub struct Watch<'a> {
    /// The length of the cache at the step, if it is measured.
    pub measuring: &'a Cell<Option<usize>>,
    pub capturing: &'a Cell<bool>,
    pub tallies: BTreeMap<(&'static str, usize), Tally>,
    pub inputs: Vec<(String, Vec<Integer>)>,
}

impl Observer for Watch<'_> {
    fn entered<C: Component>(&mut self, _: &Application, arguments: &Passed<'_, C>) {
        if self.capturing.get() && C::NAME == "model_llama_apply" {
            let mut inputs = Inputs::default();
            C::Arguments::visit(arguments, &mut inputs);
            if let (Some(matrix), Some(vector)) = (inputs.matrix, inputs.vector) {
                self.inputs.push((matrix, vector));
            }
        }
    }

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let Some(length) = self.measuring.get() else { return };
        let name = application.component.name;
        if !PARTS.iter().any(|&(_, part)| part == name) && name != Choose::NAME {
            return;
        }
        let tally = self.tallies.entry((name, length)).or_default();
        tally.add(application.reduction.map(|metrics| metrics.beta_steps));
    }
}

/// The rows of `held` to measure: all of them, or the first `first` and
/// a sample of `sample` of the rest, in order.
pub fn matrix(
    held: &Held<WeightMatrix>,
    role: &'static str,
    layer: Option<usize>,
    first: usize,
    sample: usize,
    generator: &mut SplitMix64,
) -> Matrix {
    let whole = held.value();
    let total_rows = whole.rows();
    let mut chosen: Vec<usize> = (0..total_rows.min(first)).collect();
    let first = chosen.len();
    if total_rows > first {
        let share = sample as f64 / (total_rows - first) as f64;
        chosen.extend((first..total_rows).filter(|_| generator.next_unit() < share));
    }
    Matrix {
        name: held.name().as_str().to_owned(),
        role,
        layer,
        rows: chosen.iter().map(|&row| whole.row(row).integers()).collect(),
        multipliers: chosen.iter().map(|&row| whole.multiplier(row).clone()).collect(),
        total_rows,
        columns: whole.columns(),
        first,
    }
}

/// What the native run found: the parts by the length of the cache, the
/// products' inputs, and the size of a head's cache as terms.
pub struct NativeRun {
    pub tallies: BTreeMap<(&'static str, usize), Tally>,
    pub inputs: Vec<(String, Vec<Integer>)>,
    /// The nodes of the keys and the values of one head's cache, as terms,
    /// at the longest cache.
    pub cache_nodes: usize,
    pub seconds: f64,
}

/// Runs the model natively over `ids`, through a staged evaluator at the
/// positions measured.
pub fn native_run(
    weights: &ModelWeights,
    ids: &[TokenId],
    request: &Request,
) -> Result<NativeRun, Failure> {
    let started = Instant::now();
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut forward = ModelForward::new(weights);
    let measuring = Cell::new(None);
    let capturing = Cell::new(false);
    let mut generator = SplitMix64::new(request.seed);
    let mut watch = Watch {
        measuring: &measuring,
        capturing: &capturing,
        tallies: BTreeMap::new(),
        inputs: Vec::new(),
    };
    let longest = request.lengths.iter().copied().max().unwrap_or(1).max(request.capture);
    for (position, &token) in ids.iter().enumerate().take(longest) {
        let length = position + 1;
        let measured = request.lengths.contains(&length);
        let captured = length == request.capture;
        if !measured && !captured {
            forward.step(token).map_err(|error| format!("at position {position}: {error}"))?;
            continue;
        }
        measuring.set(measured.then_some(length));
        capturing.set(captured);
        let (attention, vector) = (request.attention_rate, request.vector_rate);
        let policy = |identity: &ComponentIdentity| {
            if !measured {
                return Stage::Native;
            }
            let share = match identity.name {
                "model_llama_attend" => attention,
                "model_llama_choose" | "model_llama_embed" => 1.0,
                name if PARTS.iter().any(|&(_, part)| part == name) => vector,
                _ => return Stage::Native,
            };
            if generator.next_unit() < share { Stage::Compare } else { Stage::Native }
        };
        let mut staged = Staged::with_observer(&mut library, policy, watch, Fuel::UNLIMITED);
        let logits = forward
            .step_with(&mut staged, token)
            .map_err(|error| format!("at position {position}: {error:?}"))?;
        if measured && length == longest {
            staged.apply::<Choose>((&logits,)).map_err(|error| format!("choice: {error:?}"))?;
        }
        watch = staged.into_observer();
    }
    let cache = forward.cache(0, 0);
    let mut store = TermStore::new();
    let _ = <List<List<Signed>>>::encode(&cache.keys.entries().to_vec(), &mut store);
    let _ = <List<List<Signed>>>::encode(&cache.values.entries().to_vec(), &mut store);
    Ok(NativeRun {
        tallies: watch.tallies,
        inputs: watch.inputs,
        cache_nodes: store.len(),
        seconds: started.elapsed().as_secs_f64(),
    })
}
