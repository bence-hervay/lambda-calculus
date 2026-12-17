//! The term of a run at its beta-steps, read back from the journal, and
//! the regions found in it by its structure.

use std::collections::HashSet;
use std::fmt;
use std::ops::Range;
use std::rc::Rc;

use lambda_emulate::run::journal::{Part, Role, Sources, Unpacker};
use lambda_library::components::display::interleaved::InterleavedPage;
use lambda_reduce::MachineOptions;
use lambda_term::{Node, NodeLimit, TermId, TermStore};

use super::{RecordedRun, RunStage, failed};
use crate::source::SourceError;
use crate::storyboard::RunRegion;

/// How the term of a run is read back at a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunTermOptions {
    /// The most nodes a frame's term may take.
    pub nodes: NodeLimit,
    /// The nodes past which the store of the frames is let go and the
    /// run's term made again in a new one.
    pub store: usize,
}

impl RunTermOptions {
    /// Fifty million nodes a frame, a store let go past a hundred and
    /// twenty million, some seven gigabytes.
    pub const DEFAULT: Self = Self { nodes: NodeLimit::nodes(50_000_000), store: 120_000_000 };
}

/// The fewest distinct nodes a value of a run has for
/// [`RunTerm::current_arguments`] to give it.
pub const MARKED_NODES: usize = 64;

/// Whether `term` of `store` has `nodes` distinct nodes at least, counted
/// no further than that.
fn has_nodes(store: &TermStore, term: TermId, nodes: usize) -> bool {
    let mut seen = HashSet::new();
    let mut stack = vec![term];
    while let Some(term) = stack.pop() {
        if !seen.insert(term) {
            continue;
        }
        if seen.len() >= nodes {
            return true;
        }
        match store.node(term) {
            Node::Var(_) => {}
            Node::Abs(body) => stack.push(body),
            Node::App(function, argument) => stack.extend([function, argument]),
        }
    }
    false
}

/// The term of a run at its beta-steps, read back as the machine's shared
/// form, forward only.
pub struct RunTerm {
    run: Rc<RecordedRun>,
    unpacker: Unpacker,
    store: TermStore,
    options: RunTermOptions,
    reached: Option<(u64, TermId)>,
    nodes: u64,
    /// The model's term in the store, once looked for.
    model: Option<Option<TermId>>,
    /// The values of the application last asked for, with the beta-steps
    /// its reduction spans, kept while the store holds their terms: the
    /// same terms at every beta-step of it.
    arguments: Option<(Range<u64>, Vec<TermId>)>,
}

impl fmt::Debug for RunTerm {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunTerm")
            .field("run", &self.run)
            .field("reached", &self.reached.map(|(beta_steps, _)| beta_steps))
            .finish_non_exhaustive()
    }
}

impl RunTerm {
    /// The term of `run`, at its start.
    ///
    /// # Errors
    ///
    /// Fails if the run's term cannot be made from its journal.
    pub fn new(run: Rc<RecordedRun>, options: RunTermOptions) -> Result<Self, SourceError> {
        let mut term = Self {
            run,
            unpacker: Unpacker::new(MachineOptions::DEFAULT),
            store: TermStore::new(),
            options,
            reached: None,
            nodes: 0,
            model: None,
            arguments: None,
        };
        term.reach(0)?;
        Ok(term)
    }

    /// The store the term is in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// Takes the run's term to `beta_steps` beta-steps of the run, or to its
    /// normal form if it has fewer.
    ///
    /// # Errors
    ///
    /// Fails if the term cannot be made from the journal or reduced.
    pub fn reach(&mut self, beta_steps: u64) -> Result<(), SourceError> {
        let beta_steps = beta_steps.min(self.run.total());
        if self.reached.is_some_and(|(reached, _)| reached == beta_steps) {
            return Ok(());
        }
        if self.store.len() > self.options.store {
            self.store = TermStore::new();
            self.model = None;
            self.arguments = None;
        }
        let run = &*self.run;
        let held = run.held();
        let sources = Sources { journal: &run.journal, library: &run.library, held: &held };
        let reached = self
            .unpacker
            .run_term_at(sources, beta_steps, &mut self.store, self.options.nodes)
            .map_err(|error| failed(RunStage::Unpack)(&error))?;
        self.reached = Some((beta_steps, reached.term));
        self.nodes = reached.nodes;
        Ok(())
    }

    /// The beta-steps of the run.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.run.total()
    }

    /// The run.
    #[must_use]
    pub fn run(&self) -> &RecordedRun {
        &self.run
    }

    /// The nodes reading back the term reached last took.
    #[must_use]
    pub const fn nodes(&self) -> u64 {
        self.nodes
    }

    /// The values the application the run is reducing at the beta-step
    /// reached last takes, as terms of its store, each once: what it is
    /// given or an earlier application made, not the constants it reads,
    /// such as the model, which its region shows. None once it has reduced
    /// them all. A value of fewer than `MARKED_NODES` distinct nodes,
    /// such as a truth value or a small number, is left out: the store
    /// shares it with every other place it occurs in the run's term, so it
    /// is no one part of the term.
    ///
    /// # Errors
    ///
    /// Fails if an argument's term cannot be made from the journal.
    pub fn current_arguments(&mut self) -> Result<Vec<TermId>, SourceError> {
        let Some((beta_steps, _)) = self.reached else { return Ok(Vec::new()) };
        if let Some((span, terms)) = &self.arguments
            && span.contains(&beta_steps)
        {
            return Ok(terms.clone());
        }
        let run = &*self.run;
        let held = run.held();
        let sources = Sources { journal: &run.journal, library: &run.library, held: &held };
        let tracked = self
            .unpacker
            .tracked_at(sources, beta_steps, &mut self.store)
            .map_err(|error| failed(RunStage::Unpack)(&error))?;
        let mut terms: Vec<TermId> = Vec::new();
        for part in tracked.arguments {
            let value = matches!(part.role, Role::Value | Role::Prepared(_));
            if value
                && !terms.contains(&part.term)
                && has_nodes(&self.store, part.term, MARKED_NODES)
            {
                terms.push(part.term);
            }
        }
        // The application is the first that ends after the beta-steps, and
        // stays so until it ends.
        let span = tracked.interval.map_or(beta_steps..beta_steps + 1, |interval| {
            beta_steps.min(interval.start)..interval.end
        });
        self.arguments = Some((span, terms.clone()));
        Ok(terms)
    }

    /// Every constant and row of one that the run's term binds, once
    /// each, in the order the run first read it, as terms of its store.
    ///
    /// # Errors
    ///
    /// Fails if a constant's term cannot be made.
    pub fn constants(&mut self) -> Result<Vec<Part>, SourceError> {
        let run = &*self.run;
        let held = run.held();
        let sources = Sources { journal: &run.journal, library: &run.library, held: &held };
        self.unpacker
            .constants(sources, &mut self.store)
            .map_err(|error| failed(RunStage::Unpack)(&error))
    }

    /// The regions of the term reached last, each a subterm: the parts of
    /// the model it binds, its embedding, each layer's matrices and the
    /// rest, and the applications it binds that are of a kind of
    /// component a region names.
    ///
    /// # Errors
    ///
    /// Fails if the model's term cannot be made.
    pub fn regions(&mut self) -> Result<Vec<(RunRegion, TermId)>, SourceError> {
        if self.model.is_none() {
            let constants = self.constants()?;
            let model = constants
                .into_iter()
                .find(|part| matches!(&part.role, Role::Constant(name) if name.as_str() == MODEL));
            self.model = Some(model.map(|part| part.term));
        }
        let store = &self.store;
        let mut regions = Vec::new();
        if let Some(Some(model)) = self.model {
            model_regions(store, model, &mut regions);
        }
        let components: Vec<&str> =
            self.run.intervals().iter().map(|interval| interval.component).collect();
        regions.extend(chain_regions(store, self.current(), &components));
        // A part of fewer than `MARKED_NODES` distinct nodes is shared
        // with every other place it occurs in the term, so it is no one
        // part of it, as `current_arguments` says.
        regions.retain(|&(_, term)| has_nodes(store, term, MARKED_NODES));
        Ok(regions)
    }

    /// The term the library defines as `name`, made in the store, if the
    /// library defines it: where the run's term holds it whole, it is this
    /// subterm.
    pub fn definition(&mut self, name: &str) -> Option<TermId> {
        let library = &self.run.library;
        let term = library.lookup(name)?;
        Some(self.store.import(library.store(), term))
    }

    /// The names the library defines, in the order it made them.
    #[must_use]
    pub fn definition_names(&self) -> Vec<String> {
        self.run.library.definitions().iter().map(|definition| definition.name.clone()).collect()
    }

    /// The term reached last.
    #[must_use]
    pub fn current(&self) -> TermId {
        self.reached.expect("made at the start").1
    }

    /// The display of the page shown at the beta-steps reached last, made
    /// in the store: where the term holds that page whole, this subterm.
    ///
    /// # Errors
    ///
    /// Fails if the page cannot be made from the journal.
    pub fn display(&mut self) -> Result<TermId, SourceError> {
        let (beta_steps, _) = self.reached.expect("made at the start");
        let page = self.run.page(beta_steps, &mut self.unpacker, &mut self.store)?;
        InterleavedPage::display(&self.store, page).map_err(|error| failed(RunStage::Page)(&error))
    }
}

/// The name the run holds the model by.
const MODEL: &str = "model";

/// The fields of the record `term`: its arguments, if it is `binders`
/// binders and then a variable applied to them.
fn record(store: &TermStore, term: TermId, binders: usize) -> Option<Vec<TermId>> {
    let mut inner = term;
    for _ in 0..binders {
        let Node::Abs(body) = store.node(inner) else { return None };
        inner = body;
    }
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(inner) {
        fields.push(argument);
        inner = function;
    }
    fields.reverse();
    matches!(store.node(inner), Node::Var(_)).then_some(fields)
}

/// The regions of the model's term: its embedding, the matrices of each
/// layer on its list, its classifier and the rest. A model of another
/// shape gives what of it matches.
fn model_regions(store: &TermStore, model: TermId, regions: &mut Vec<(RunRegion, TermId)>) {
    /// The matrices of a layer: four of attention, then three of the
    /// feed-forward network.
    const MATRICES: usize = 7;
    const ATTENTION: usize = 4;
    let Some(fields) = record(store, model, 1) else { return };
    for (index, &field) in fields.iter().enumerate() {
        match index {
            0 => regions.push((RunRegion::Embedding, field)),
            1 => {
                // A list: a cell of two binders, the layer and the rest.
                let mut list = field;
                while let Some(cell) = record(store, list, 2)
                    && let [layer, rest] = cell.as_slice()
                {
                    if let Some(matrices) = record(store, *layer, 1)
                        && matrices.len() == MATRICES
                    {
                        for (place, matrix) in matrices.into_iter().enumerate() {
                            let region = if place < ATTENTION {
                                RunRegion::Attention
                            } else {
                                RunRegion::Mlp
                            };
                            regions.push((region, matrix));
                        }
                    }
                    list = *rest;
                }
            }
            2 => regions.push((RunRegion::Classifier, field)),
            _ => regions.push((RunRegion::Tables, field)),
        }
    }
}

/// The regions of the applications of the chain `term` whose components,
/// in the order of their intervals, are `components`: the chain binds its
/// roots one after another, and its body is the tuple of the
/// applications. An application already bound to a root is the variable
/// of that root in the tuple, and its region is the root's term, which the
/// chain binds: not the variable, whose every occurrence in the term a mark
/// on it would take.
fn chain_regions(store: &TermStore, term: TermId, components: &[&str]) -> Vec<(RunRegion, TermId)> {
    let mut body = term;
    let mut roots = Vec::new();
    while let Node::App(function, root) = store.node(body) {
        let Node::Abs(inner) = store.node(function) else { break };
        roots.push(root);
        body = inner;
    }
    let Some(applications) = record(store, body, 1) else { return Vec::new() };
    if applications.len() != components.len() {
        return Vec::new();
    }
    let mut regions = Vec::new();
    for (application, component) in applications.into_iter().zip(components) {
        let Some(region) = component_region(component) else { continue };
        let term = match store.node(application) {
            // Under the tuple's own binder, index 1 is the innermost root.
            Node::Var(index) => {
                let outward = index.get() as usize;
                match outward.checked_sub(1).and_then(|out| roots.len().checked_sub(out + 1)) {
                    Some(at) => roots[at],
                    None => continue,
                }
            }
            Node::Abs(_) | Node::App(..) => application,
        };
        regions.push((region, term));
    }
    regions
}

/// The region of an application of the component named `component`.
fn component_region(component: &str) -> Option<RunRegion> {
    if component.starts_with("model_") {
        Some(RunRegion::Step)
    } else if component.starts_with("sample_") {
        Some(RunRegion::Sampling)
    } else if component.starts_with("generate_") {
        Some(RunRegion::Loop)
    } else if component.starts_with("token_") {
        Some(RunRegion::Tokens)
    } else if component.starts_with("display_") {
        Some(RunRegion::Page)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bound_application_s_region_is_its_root_and_a_small_one_has_none() {
        let mut store = TermStore::new();
        // Church numerals of `n` distinct nodes and more.
        let numeral = |n: usize| format!("(λf x. {}x{})", "f (".repeat(n), ")".repeat(n));
        let (first, second, made) = (numeral(70), numeral(80), numeral(90));
        // Two roots bound one after another, then the tuple of three
        // applications: one made in place, one bound to the inner root,
        // and one too small to be a part of the term of its own.
        let text = format!("(λr1. (λr2. λs. s {made} r2 (λy. y)) {second}) {first}");
        let chain = lambda_syntax::named::parse(&text, &mut store).unwrap();
        let mut term = |text: &str| lambda_syntax::named::parse(text, &mut store).unwrap();
        let (made, second, small) = (term(&made), term(&second), term("λy. y"));
        let steps = ["model_step"; 3];
        let regions = chain_regions(&store, chain, &steps);
        assert_eq!(
            regions,
            [(RunRegion::Step, made), (RunRegion::Step, second), (RunRegion::Step, small)]
        );
        let kept: Vec<TermId> = regions
            .iter()
            .filter(|&&(_, term)| has_nodes(&store, term, MARKED_NODES))
            .map(|&(_, term)| term)
            .collect();
        assert_eq!(kept, [made, second]);
        // A tuple of another length than the intervals' is no chain's.
        assert!(chain_regions(&store, chain, &steps[1..]).is_empty());
    }

    #[test]
    fn a_value_counts_its_distinct_nodes_only_as_far_as_it_needs_to() {
        let mut store = TermStore::new();
        // `λa b. b`, three nodes, and a Church numeral, whose application
        // nodes are each one node, distinct from the others.
        let small = lambda_syntax::named::parse("λa b. b", &mut store).unwrap();
        assert!(has_nodes(&store, small, 3) && !has_nodes(&store, small, 4));
        let mut numeral = store.var(lambda_term::Index::new(0));
        for _ in 0..100 {
            let f = store.var(lambda_term::Index::new(1));
            numeral = store.app(f, numeral);
        }
        let numeral = store.abs(numeral);
        let numeral = store.abs(numeral);
        assert!(has_nodes(&store, numeral, MARKED_NODES));
        // Shared subterms count once: `(λa b. b) (λa b. b)` is four.
        let twice = store.app(small, small);
        assert!(has_nodes(&store, twice, 4) && !has_nodes(&store, twice, 5));
    }
}
