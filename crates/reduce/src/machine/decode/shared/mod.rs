//! The shared form: the machine's state written as a term that keeps the
//! machine's sharing.
//!
//! Every thunk the term uses in two places or more is written once, as a
//! binding `(λ. body) definition`, its definition being what the thunk
//! holds and its uses the binding's variable; a thunk used once is written
//! where it is used. The binding goes as far out as what the thunk refers
//! to allows: just inside the binder of the deepest level it refers to, or
//! at the root. A computation in progress is bound to the frames of its
//! work so far, which carry binders and bindings of their own.
//!
//! The decoding takes four passes: one finds what is shared and how far
//! out each piece can go, one lays the bindings and binders out, one counts
//! the nodes the term takes, and the last, if they fit the limit, builds
//! them.

mod analysis;
mod bindings;
mod build;
mod contraction;
mod layout;
mod sink;

use lambda_term::{Depth, TermId, TermStore};

use self::analysis::Analysis;
pub use self::bindings::{BindingKind, Bindings};
use self::build::{Builder, Plan};
pub use self::contraction::Contractor;
use self::layout::Layout;
use self::sink::{Build, Count};
use crate::machine::Machine;
use crate::machine::error::MachineError;
use crate::machine::heap::HeapMark;
use crate::machine::node_limit::{NodeLimit, TooManyNodes};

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
    /// that something else uses too.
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
}

impl Machine {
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
    /// for the bindings among its binders. A term built out of the normal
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
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut sharing = std::mem::take(&mut self.sharing);
        let form = self.decode_shared(store, &mut sharing, limit, mark);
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
        self.assert_store(store);
        let mark = self.heap.mark();
        let mut sharing = std::mem::take(&mut self.sharing);
        let nodes = self.count_shared(store, &mut sharing, mark).map(|(nodes, _)| nodes);
        self.heap.release(mark);
        self.sharing = sharing;
        nodes
    }

    /// The first three passes: the nodes the shared form takes, and the
    /// effort that took.
    fn count_shared(
        &mut self,
        store: &TermStore,
        sharing: &mut Sharing,
        mark: HeapMark,
    ) -> Result<(u64, u64), MachineError> {
        let Sharing { analysis, layout, counted, .. } = sharing;
        self.analyse(store, analysis, mark);
        self.lay_out(analysis, layout);
        if layout.deepest > self.capacity.levels {
            return Err(self.too_many_binders(Depth::new(layout.deepest)));
        }
        let mut count = Count::new(store);
        let plan = Plan { analysis, layout };
        self.write_shared(plan, &mut count, counted)?;
        Ok((count.nodes, analysis.effort + layout.effort + counted.effort))
    }

    fn decode_shared(
        &mut self,
        store: &mut TermStore,
        sharing: &mut Sharing,
        limit: NodeLimit,
        mark: HeapMark,
    ) -> Result<SharedForm, MachineError> {
        let (nodes, effort) = self.count_shared(store, sharing, mark)?;
        if !limit.allows(nodes) {
            return Err(MachineError::TooManyNodes(TooManyNodes { nodes, limit }));
        }
        let Sharing { analysis, layout, built, .. } = sharing;
        let plan = Plan { analysis, layout };
        let term = self.write_shared(plan, &mut Build { store }, built)?;
        let bindings = self.bindings(analysis, layout);
        Ok(SharedForm {
            term,
            bindings,
            nodes,
            abstractions_read_back: built.normal_forms + self.readings_in_progress(analysis),
            effort: effort + built.effort,
        })
    }
}
