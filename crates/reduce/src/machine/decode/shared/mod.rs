//! The shared form: the machine's state written as a term that keeps the
//! machine's sharing.
//!
//! Every thunk the term uses in two places or more is written once, as a
//! binding `(λ. body) definition`, its definition being what the thunk
//! holds and its uses the binding's variable; a thunk used once is written
//! where it is used. The binding goes as far out as what the thunk refers
//! to allows: just inside the binder of the deepest level it refers to, or
//! at the root. A computation in progress is bound to the frames of its
//! work so far, which carry binders and bindings of their own. A constant,
//! a closed term in normal form, is written as itself wherever it is used,
//! and never bound: it holds no work, and the store shares it already.
//!
//! The decoding takes four passes: one finds what is shared and how far
//! out each piece can go, one lays the bindings and binders out, one counts
//! the nodes the term takes, and the last, if they fit the limit, builds
//! them.

mod analysis;
mod bindings;
mod build;
mod contraction;
mod copied;
mod index;
mod layout;
mod memory;
mod sink;

use lambda_term::{Depth, Importer, NodeLimit, TermId, TermSet, TermStore};

use self::analysis::{Analysis, Top};
pub use self::bindings::{BindingKind, Bindings};
use self::build::{Builder, Plan};
pub use self::contraction::Contractor;
pub use self::copied::{CopiedValues, SharedFormOptions};
use self::layout::Layout;
pub use self::memory::DecodingMemory;
use self::sink::{Build, Count, CountCopies, Export, Sink};
use crate::machine::Machine;
use crate::machine::error::MachineError;
use crate::machine::heap::{HeapMark, ThunkId};
use crate::machine::node_limit::TooManyNodes;

/// The machine's state written as a term with its sharing kept: a term
/// that reduces to the [reduct](crate::Reduct) of the same state by
/// contracting its [bindings](Bindings), and to nothing else of the kind.
///
/// It is not itself a term the start reduces to: the bindings are
/// expansions, which no reduction of the start makes. It is what a
/// timelapse draws, being in proportion to the state, where the reduct
/// is an intermediate term of the beta-reduction in the strict sense.
///
/// Two shared forms of one run, at steps `s` and `s + k`, are beta-equal
/// and in general not reducts of one another. What relates them is the
/// machine's work in between. A binding of the earlier form whose thunk
/// the later still uses twice is a binding of the later one too, and its
/// definition, contracted, has reduced. The later form also has a binding
/// for every thunk created or come to be used twice in between, and lacks
/// one for every thunk since used up. Their reducts are reducts of one
/// another: the later is reached from the earlier by contracting, for each
/// beta-step in between, every copy the earlier has of the redex the
/// machine contracted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SharedForm {
    term: TermId,
    bindings: Bindings,
    nodes: u64,
    abstractions_read_back: u64,
    effort: u64,
}

impl SharedForm {
    /// The term.
    #[must_use]
    pub fn term(&self) -> TermId {
        self.term
    }

    /// Where its bindings are, and what each binds.
    #[must_use]
    pub fn bindings(&self) -> &Bindings {
        &self.bindings
    }

    /// The number of nodes building it took: at most this many were added
    /// to the store.
    #[must_use]
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// The number of abstractions written as what the machine has read
    /// back of them, where the machine would apply the closure: wholly,
    /// as their normal form, or in part, as a reading back in progress
    /// that something else uses too. A root of a
    /// [session's form](crate::SessionForm) that only its tuple uses is
    /// applied nowhere, and is not counted.
    ///
    /// A machine resumed from the form applies these terms where the
    /// paused machine applies closures, and the two can differ in cost
    /// either way: the reading back may have done work an application
    /// redoes, and a normal form copies under its binders what the
    /// closure shared. So the beta-steps of a resumed run are exactly
    /// those the paused run had left and one for each binding only when
    /// there are none, and closed subterms are not shared.
    #[must_use]
    pub fn abstractions_read_back(&self) -> u64 {
        self.abstractions_read_back
    }

    /// The number of tasks the decoding performed, over its four passes.
    #[must_use]
    pub fn effort(&self) -> u64 {
        self.effort
    }

    /// The term with every binding contracted: the reduct of the state the
    /// form was taken from, as [`Contractor::contract`] builds it.
    ///
    /// # Errors
    ///
    /// Returns [`TooManyNodes`] if that takes more than `limit` nodes to
    /// build. Nothing is built then.
    ///
    /// # Panics
    ///
    /// Panics if the form is not of a term of `store`.
    pub fn contract(
        &self,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<TermId, TooManyNodes> {
        Contractor::new().contract(store, self, limit)
    }
}

/// What decoding a shared form keeps from one decoding to the next.
#[derive(Default)]
pub(crate) struct Sharing {
    analysis: Analysis,
    layout: Layout,
    counted: Builder<()>,
    built: Builder<TermId>,
    /// The terms of the store read that a form written into another store
    /// copies, as its count finds them.
    copied: TermSet,
    pending: Vec<TermId>,
    /// Copies the terms of the machine's store into the store a caller has
    /// a [`shared_form_into`](Machine::shared_form_into) written into,
    /// remembering them while that store is the same.
    exporting: Importer,
}

impl Sharing {
    /// The bytes its tables take.
    fn bytes(&self) -> usize {
        self.analysis.bytes()
            + self.layout.bytes()
            + self.counted.bytes()
            + self.built.bytes()
            + memory::vector_bytes(&self.pending)
    }
}

impl Machine {
    /// What decoding the machine's shared forms keeps between decodings:
    /// see [`DecodingMemory`].
    #[must_use]
    pub fn decoding_memory(&self) -> DecodingMemory {
        DecodingMemory {
            elements: self.sharing.analysis.elements.len() as u64,
            bytes: self.sharing.bytes() as u64,
        }
    }

    /// The machine's state as a term that keeps its sharing: its
    /// [`SharedForm`].
    ///
    /// Before the first step this is the term the machine was loaded with,
    /// and after it has finished, the normal form, both without bindings.
    ///
    /// It takes time, and adds nodes to the store, in proportion to the
    /// state, an abstraction counted at the size of its code: every thunk
    /// is written once, every piece of code once for each place in the term
    /// it stands in, and every term the machine has built once, renumbered
    /// for the bindings among its binders. A constant, code closed and in
    /// normal form, is the term it was compiled from wherever it stands,
    /// and costs nothing: a model's weights are the same terms in every
    /// form of a run. So is a closed value a thunk holds, written in every
    /// place the thunk is used if it is no larger than
    /// [`SharedFormOptions`] say, and bound once otherwise. A term built
    /// out of the normal
    /// forms of thunks is written as the thunks where the heap still
    /// remembers them: a variable applied to arguments being read back is
    /// the thunk's value with fewer arguments, and elsewhere the arguments
    /// whose normal forms are those of thunks are the thunks.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyNodes`] if the term takes more than
    /// `limit` nodes to build, as [`shared_form_nodes`](Self::shared_form_nodes)
    /// counts them, and [`MachineError::TooManyBinders`] if it is more than
    /// 2^29 binders deep. Nothing is built then, and the machine is as it
    /// was before the call.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form(
        &mut self,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<SharedForm, MachineError> {
        self.shared_form_with(store, limit, SharedFormOptions::DEFAULT)
    }

    /// The [`shared_form`](Self::shared_form), written as `options` say.
    ///
    /// # Errors
    ///
    /// Fails where [`shared_form`](Self::shared_form) does.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_with(
        &mut self,
        store: &mut TermStore,
        limit: NodeLimit,
        options: SharedFormOptions,
    ) -> Result<SharedForm, MachineError> {
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut sharing = std::mem::take(&mut self.sharing);
        let form = self.decode_shared(store, &mut sharing, limit, mark, options);
        self.heap.release(mark);
        self.sharing = sharing;
        form
    }

    /// The number of nodes building the [`shared_form`](Self::shared_form)
    /// takes now: each adds at most one node to the store.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyBinders`] if the term is more than
    /// 2^29 binders deep.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_nodes(&mut self, store: &TermStore) -> Result<u64, MachineError> {
        self.shared_form_nodes_with(store, SharedFormOptions::DEFAULT)
    }

    /// The number of nodes building the
    /// [`shared_form_with`](Self::shared_form_with) these `options` takes
    /// now.
    ///
    /// # Errors
    ///
    /// Fails where [`shared_form_nodes`](Self::shared_form_nodes) does.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_nodes_with(
        &mut self,
        store: &TermStore,
        options: SharedFormOptions,
    ) -> Result<u64, MachineError> {
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut sharing = std::mem::take(&mut self.sharing);
        let Sharing { analysis, layout, counted, .. } = &mut sharing;
        let mut count = Count::new(store);
        let nodes = self
            .count_shared(&mut count, (analysis, layout, counted), mark, Top::Machine, options)
            .map(|_| count.nodes);
        self.heap.release(mark);
        self.sharing = sharing;
        nodes
    }

    /// The [`shared_form`](Self::shared_form) written into `into` rather
    /// than into the machine's own store, which it leaves as it was: a
    /// caller who looks at a run many times, as a timelapse does, drops or
    /// reuses `into` after each look, and the machine's store does not keep
    /// every look.
    ///
    /// The terms of the machine's store the form is made of are copied
    /// into `into`; the machine remembers what it copied while `into` is
    /// the same store, so a store reused from look to look is given each
    /// of them once. It takes time, and nodes, in proportion to the state,
    /// as the shared form does, and the copies besides.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyNodes`] if it may add more than
    /// `limit` nodes to `into`, as
    /// [`shared_form_into_nodes`](Self::shared_form_into_nodes) counts
    /// them, and [`MachineError::TooManyBinders`] if it is more than 2^29
    /// binders deep. Nothing is built then, and the machine is as it was
    /// before the call.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_into(
        &mut self,
        store: &TermStore,
        into: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<SharedForm, MachineError> {
        self.shared_form_into_with(store, into, limit, SharedFormOptions::DEFAULT)
    }

    /// The [`shared_form_into`](Self::shared_form_into) a store, written as
    /// `options` say.
    ///
    /// # Errors
    ///
    /// Fails where [`shared_form_into`](Self::shared_form_into) does.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_into_with(
        &mut self,
        store: &TermStore,
        into: &mut TermStore,
        limit: NodeLimit,
        options: SharedFormOptions,
    ) -> Result<SharedForm, MachineError> {
        let mut importer = std::mem::take(&mut self.sharing.exporting);
        let top = Top::Machine;
        let form = self.exported_form(store, top, into, &mut importer, limit, options);
        self.sharing.exporting = importer;
        form
    }

    /// The nodes that writing the [`shared_form_into`](Self::shared_form_into)
    /// a store now adds to it at most: those it builds, and every distinct
    /// subterm of the terms it copies from the machine's store, which a
    /// store that holds some of them already does not add again.
    ///
    /// # Errors
    ///
    /// Returns [`MachineError::TooManyBinders`] if the term is more than
    /// 2^29 binders deep.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_into_nodes(&mut self, store: &TermStore) -> Result<u64, MachineError> {
        self.shared_form_into_nodes_with(store, SharedFormOptions::DEFAULT)
    }

    /// The nodes that writing the
    /// [`shared_form_into_with`](Self::shared_form_into_with) these
    /// `options` adds to a store at most.
    ///
    /// # Errors
    ///
    /// Fails where [`shared_form_into_nodes`](Self::shared_form_into_nodes)
    /// does.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the machine was created from.
    pub fn shared_form_into_nodes_with(
        &mut self,
        store: &TermStore,
        options: SharedFormOptions,
    ) -> Result<u64, MachineError> {
        self.exported_form_nodes(store, Top::Machine, options)
    }

    /// The shared form of a session's state, whose term is the tuple of the
    /// session's `roots` with each root bound, written into `into`: the
    /// terms of the machine's store it is made of are copied with
    /// `importer`, and the limit counts them, each distinct subterm once.
    pub(crate) fn session_form(
        &mut self,
        store: &TermStore,
        roots: &[ThunkId],
        into: &mut TermStore,
        importer: &mut Importer,
        limit: NodeLimit,
        options: SharedFormOptions,
    ) -> Result<SharedForm, MachineError> {
        self.exported_form(store, Top::Session(roots), into, importer, limit, options)
    }

    /// The nodes the [`session_form`](Self::session_form) of `roots` adds
    /// to the store it is written into at most.
    pub(crate) fn session_form_nodes(
        &mut self,
        store: &TermStore,
        roots: &[ThunkId],
        options: SharedFormOptions,
    ) -> Result<u64, MachineError> {
        self.exported_form_nodes(store, Top::Session(roots), options)
    }

    /// The shared form of `top` written into `into`, the terms of the
    /// machine's store it is made of copied with `importer`.
    fn exported_form(
        &mut self,
        store: &TermStore,
        top: Top<'_>,
        into: &mut TermStore,
        importer: &mut Importer,
        limit: NodeLimit,
        options: SharedFormOptions,
    ) -> Result<SharedForm, MachineError> {
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut sharing = std::mem::take(&mut self.sharing);
        let tables = (importer, &mut sharing);
        let form = self.decode_exported(store, top, into, tables, (limit, options), mark);
        self.heap.release(mark);
        self.sharing = sharing;
        form
    }

    /// The nodes the [`exported_form`](Self::exported_form) of `top` adds
    /// to the store it is written into at most.
    fn exported_form_nodes(
        &mut self,
        store: &TermStore,
        top: Top<'_>,
        options: SharedFormOptions,
    ) -> Result<u64, MachineError> {
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut sharing = std::mem::take(&mut self.sharing);
        let Sharing { analysis, layout, counted, copied, pending, .. } = &mut sharing;
        let mut count = CountCopies::new(store, copied, pending);
        let nodes = self
            .count_shared(&mut count, (analysis, layout, counted), mark, top, options)
            .map(|_| count.nodes);
        self.heap.release(mark);
        self.sharing = sharing;
        nodes
    }

    /// The first three passes, counting into `count`: the effort they took.
    fn count_shared<S: Sink<Term = ()>>(
        &mut self,
        count: &mut S,
        (analysis, layout, counted): (&mut Analysis, &mut Layout, &mut Builder<()>),
        mark: HeapMark,
        top: Top<'_>,
        options: SharedFormOptions,
    ) -> Result<u64, MachineError> {
        self.analyse(count.store(), analysis, mark, top, options);
        self.lay_out(analysis, layout);
        if layout.deepest > self.capacity.levels {
            return Err(self.too_many_binders(Depth::new(layout.deepest)));
        }
        let plan = Plan { analysis, layout };
        self.write_shared(plan, count, counted)?;
        Ok(analysis.effort + layout.effort + counted.effort)
    }

    fn decode_shared(
        &mut self,
        store: &mut TermStore,
        sharing: &mut Sharing,
        limit: NodeLimit,
        mark: HeapMark,
        options: SharedFormOptions,
    ) -> Result<SharedForm, MachineError> {
        let Sharing { analysis, layout, counted, built, .. } = sharing;
        let mut count = Count::new(store);
        let tables = (&mut *analysis, &mut *layout, &mut *counted);
        let effort = self.count_shared(&mut count, tables, mark, Top::Machine, options)?;
        let nodes = count.nodes;
        if !limit.allows(nodes) {
            return Err(MachineError::TooManyNodes(TooManyNodes { nodes, limit }));
        }
        let plan = Plan { analysis, layout };
        let term = self.write_shared(plan, &mut Build { store }, built)?;
        Ok(self.finish_shared(analysis, layout, built, term, nodes, effort))
    }

    fn decode_exported(
        &mut self,
        store: &TermStore,
        top: Top<'_>,
        into: &mut TermStore,
        (importer, sharing): (&mut Importer, &mut Sharing),
        (limit, options): (NodeLimit, SharedFormOptions),
        mark: HeapMark,
    ) -> Result<SharedForm, MachineError> {
        let Sharing { analysis, layout, counted, built, copied, pending, exporting: _ } = sharing;
        let mut count = CountCopies::new(store, copied, pending);
        let tables = (&mut *analysis, &mut *layout, &mut *counted);
        let effort = self.count_shared(&mut count, tables, mark, top, options)?;
        let nodes = count.nodes;
        if !limit.allows(nodes) {
            return Err(MachineError::TooManyNodes(TooManyNodes { nodes, limit }));
        }
        let plan = Plan { analysis, layout };
        let term = self.write_shared(plan, &mut Export { from: store, into, importer }, built)?;
        Ok(self.finish_shared(analysis, layout, built, term, nodes, effort))
    }

    /// The shared form whose term the last pass built.
    fn finish_shared(
        &self,
        analysis: &Analysis,
        layout: &Layout,
        built: &Builder<TermId>,
        term: TermId,
        nodes: u64,
        effort: u64,
    ) -> SharedForm {
        SharedForm {
            term,
            bindings: self.bindings(analysis, layout),
            nodes,
            abstractions_read_back: built.normal_forms + self.readings_in_progress(analysis),
            effort: effort + built.effort,
        }
    }
}
