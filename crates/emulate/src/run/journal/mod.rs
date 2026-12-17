//! The journal of a staged run: an [`Observer`] of the library's
//! [`Staged`](lambda_library::evaluation::Staged) evaluator that writes
//! one entry for every application, in the order they began, from which
//! any application is rebuilt as a term and reduced on its own.
//!
//! An entry names its component by its [`ComponentIdentity`], says how
//! the run computed it
//! ([`Stage`](lambda_library::evaluation::Stage)), where it sits in the
//! hierarchy (the entry it was descended from, if any) and at which
//! position of the run, and lists its arguments ([`Argument`]):
//!
//! * a value no earlier entry returned, kept once as its canonical term,
//!   written in binary lambda calculus or as its graph
//!   ([`lambda_syntax::graph`]), whichever is shorter, and found by the
//!   term's [`TermDigest`](lambda_term::TermDigest), however many
//!   applications pass it;
//! * the result of an earlier entry, the first that returned the value;
//! * a constant by its name: a matrix of weights, a table, never copied
//!   in, and a row of a held matrix by the matrix's name and the row's
//!   number, as a product descended into passes its rows;
//! * a kept list by its name and its length: the keys or the values a
//!   cache holds, each entry kept once as a value when the list is first
//!   seen with it, so that a cache read at every position costs the
//!   journal one entry a position and not the whole list again, and an
//!   entry of one by the list and the entry's number;
//! * a value prepared by a definition of the library, by the definition's
//!   name and the value.
//!
//! An entry the run reduced says, too, how each argument reached the
//! reduction ([`Passings`](lambda_library::evaluation::Passings)): entered
//! for it alone, a root of the run's session held from before, or a value
//! with a definition applied to it that the application made, to be held.
//!
//! Its result is a value too, and the costs of its reduction: what it
//! cost the run, if the run reduced it, and what it costs alone, once it
//! has been rebuilt from the journal and reduced on a machine of its own.
//! The result of a component [`Journaling::Replayed`] or
//! [`Journaling::Shown`] is known by its digest alone, and a later application passed it names this entry as
//! any result is named: a page of text, which every token makes from the
//! page before, is made again by rebuilding the application that gave it
//! and reducing it, its own page argument made again the same way. So
//! that making one again stays bounded, the journal keeps a replayed
//! component's result as a value whenever making it again would reduce
//! more applications than its [`ReplayDepth`]: what a run of `n` tokens
//! keeps of its pages is a page every `K + 1` tokens, and making any page
//! again reduces at most `K` appends, each of which costs what the
//! append's law says. The applications of a component
//! [`Journaling::Shown`] are listed besides ([`Journal::shown`]): the page
//! a run shows at any of its applications is the result of the last of
//! them that finished before it ([`Journal::shown_at`]).
//!
//! An [`Unpacker`] rebuilds an entry's application in a store of its own
//! from the journal, the library and the run's constants by name (a
//! [`HeldTable`]), whatever stage the run computed it at, and reduces it:
//! to its normal form, checked against the recorded result, or to any
//! beta-step, where the machine's shared form is read off within a limit
//! on nodes. It also writes the whole run as one term, the
//! [chain](Unpacker::chain) of the applications the run made bound one
//! after another, and that term [at any beta-step](Unpacker::chain_at) of
//! the run's own strategy.
//!
//! The term at a beta-step is reached by reducing the chain from its
//! start, every application before the step included, and kept going
//! from there for the frames after it. It cannot be reached by putting the
//! earlier applications' results in their bindings and reducing only the
//! application under way, because those results would not stand for the
//! session the run had. [`Unpacker::reduce_twice`] measures this. It
//! reduces every application again straight after itself, when it costs
//! only its own work. Whatever an application saves the second time, it
//! forced the first time into what the session keeps, and it *touched*
//! the session ([`ReducedTwice::touched`]). On the film's run of
//! stories260K (24 tokens), every step of the model touches it, by
//! thousands of beta-steps at the first and by 4 to 8 at most of the
//! others, and so do a few of the draws of a token. The appends that
//! write the page touch nothing, but each passes its page to the next as
//! a root held in the session
//! ([`Passing::Returned`](lambda_library::evaluation::Passing::Returned)),
//! and a held root is not its normal form entered as a term: the same normal
//! forms, other beta-steps on the way, other terms between. So a chain
//! filled with results is not the run's term at the same step, not equal
//! as a [`TermId`](lambda_term::TermId) and not at the same count of
//! beta-steps. It is off by what the skipped applications forced, which
//! the step after them forces instead. It may be off, too, where an
//! application took other instructions the second time with the same
//! beta-steps, as many did. Such an application forced or read back
//! something without a beta-step, which the shared form may show. A seek
//! that is exact would have to bind, in the filled chain, what the
//! touching applications forced, already forced, and every root a later
//! application reads as the root it was, not as its result.
//!
//! A journal grows with the number of applications and the values they
//! pass, never with the size of the terms: weights are named, a
//! component's term is never copied in, and a state made anew at every
//! application is replayed.

mod chain;
mod entry;
mod file;
mod held;
mod list;
mod record;
#[cfg(test)]
pub(crate) mod tests;
mod track;
mod twice;
mod unpack;
mod value;

use std::any::{Any, TypeId};
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU32;

use lambda_library::evaluation::{
    Application, Arguments as _, Component, ComponentIdentity, HeldName, Journaling, Observer,
    Output, Passed,
};
use lambda_library::typed::{Church, Float, List, Signed};
use lambda_library::{Encoding, Floating, Integer};
use lambda_syntax::graph::{ByteLimit, EncodingTooLong};
use lambda_term::{Digester, TermStore};

pub use self::chain::Chain;
pub use self::entry::{
    Argument, Arguments, ComponentId, Cost, DefinitionId, Entry, EntryIndex, KeptId, NameId, Source,
};
pub use self::file::JournalFileError;
pub use self::held::{HeldError, HeldTable};
use self::record::Recorder;
pub use self::track::{Interval, Part, Role, Tracked};
pub use self::twice::ReducedTwice;
pub use self::unpack::{Checked, Reached, Sources, UnpackError, Unpacker};
use self::value::{Packed, PackedFloats, PackedSigned, Values};
pub use self::value::{StoredValue, ValueId};
use super::inputs::RunInput;
use crate::model::Position;

/// Why a journal could not record an application.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RecordError {
    /// A value's canonical term is longer than the journal keeps.
    ValueTooLong {
        /// The application it was an argument or the result of.
        component: ComponentIdentity,
        /// How long it is, and the limit.
        error: EncodingTooLong,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ValueTooLong { component, error } => {
                write!(formatter, "a value of an application of {component}: {error}")
            }
        }
    }
}

impl std::error::Error for RecordError {}

/// The most applications a journal reduces to make a replayed result
/// again: the result of a [`Journaling::Replayed`] component that would
/// take more is kept as a value, and the replays after it begin there.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ReplayDepth(NonZeroU32);

impl ReplayDepth {
    /// Thirty-two applications: a page of text made again from at most
    /// thirty-two tokens' appends, while the journal keeps one page in
    /// thirty-three.
    pub const DEFAULT: Self = Self(NonZeroU32::new(32).expect("not zero"));

    /// No result of a replayed component kept: every one made again from
    /// the first.
    pub const UNLIMITED: Self = Self(NonZeroU32::MAX);

    /// At most `depth` applications.
    #[must_use]
    pub const fn new(depth: NonZeroU32) -> Self {
        Self(depth)
    }

    /// How many.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl Default for ReplayDepth {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One history of a kept list.
#[derive(Clone, Debug)]
struct KeptHistory {
    name: NameId,
    entries: Vec<ValueId>,
}

/// The applications of a run, in order, with the values they passed.
#[derive(Debug)]
pub struct Journal {
    entries: Vec<Entry>,
    arguments: Vec<Argument>,
    components: Vec<ComponentIdentity>,
    component_places: HashMap<ComponentIdentity, ComponentId>,
    names: Vec<HeldName>,
    name_places: HashMap<HeldName, NameId>,
    definitions: Vec<&'static str>,
    definition_places: HashMap<&'static str, DefinitionId>,
    kept: Vec<KeptHistory>,
    /// The current history of each kept list, by its name.
    current_kept: HashMap<NameId, KeptId>,
    values: Values,
    /// The applications begun and not yet finished, the innermost last.
    open: Vec<EntryIndex>,
    position: Cell<Position>,
    failure: Option<RecordError>,
    /// Where values are encoded before they are kept.
    store: TermStore,
    digester: Digester,
    /// Of each encoding, the value interned last and its place.
    last_values: HashMap<TypeId, (Box<dyn Any>, ValueId)>,
    /// Values encoded as terms: those found remembered or packed not among
    /// them.
    encodings: u64,
    limit: ByteLimit,
    /// The most applications making a replayed result again reduces.
    replay: ReplayDepth,
    /// The applications of components that show what the run writes, in
    /// the order they finished.
    shown: Vec<EntryIndex>,
    /// The calls the run was made with, once it has finished.
    inputs: Vec<RunInput>,
}

/// How large a journal is, in the things it holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct JournalSize {
    /// Entries: one an application.
    pub entries: usize,
    /// Arguments of all entries.
    pub arguments: usize,
    /// Components.
    pub components: usize,
    /// Names of constants and kept lists.
    pub names: usize,
    /// Values.
    pub values: usize,
    /// The bits of all values.
    pub value_bits: u64,
    /// Values encoded as terms as they were recorded: a value recorded
    /// again right after itself, or a list of signed numbers, which is kept
    /// packed, not among them.
    pub encodings: u64,
}

/// The store values are encoded in is started again past this many nodes,
/// so that its memory is that of the values of a few applications.
const STORE_NODES: usize = 1 << 22;

impl Journal {
    /// An empty journal that keeps values written in up to `limit` bytes,
    /// as trees or as graphs, and replays results as deep as the
    /// [default](ReplayDepth::DEFAULT).
    #[must_use]
    pub fn new(limit: ByteLimit) -> Self {
        Self::with_replay(limit, ReplayDepth::DEFAULT)
    }

    /// An empty journal that keeps values written in up to `limit` bytes,
    /// as trees or as graphs, and makes a replayed result again from at
    /// most `replay` applications.
    #[must_use]
    pub fn with_replay(limit: ByteLimit, replay: ReplayDepth) -> Self {
        Self {
            entries: Vec::new(),
            arguments: Vec::new(),
            components: Vec::new(),
            component_places: HashMap::new(),
            names: Vec::new(),
            name_places: HashMap::new(),
            definitions: Vec::new(),
            definition_places: HashMap::new(),
            kept: Vec::new(),
            current_kept: HashMap::new(),
            values: Values::default(),
            open: Vec::new(),
            position: Cell::new(Position::ZERO),
            failure: None,
            store: TermStore::new(),
            digester: Digester::new(),
            last_values: HashMap::new(),
            encodings: 0,
            limit,
            replay,
            shown: Vec::new(),
            inputs: Vec::new(),
        }
    }

    /// The calls the run was made with, in order, and what each gave, as
    /// the [`Runner`](super::Runner) that wrote the journal kept them:
    /// what a run with another policy [replays](super::Runner::replay).
    #[must_use]
    pub fn inputs(&self) -> &[RunInput] {
        &self.inputs
    }

    /// Keeps `inputs` as the run's.
    pub(crate) fn set_inputs(&mut self, inputs: Vec<RunInput>) {
        self.inputs = inputs;
    }

    /// Notes that the applications from now on belong to `position`.
    pub fn set_position(&self, position: Position) {
        self.position.set(position);
    }

    /// The position the applications from now on belong to.
    #[must_use]
    pub fn position(&self) -> Position {
        self.position.get()
    }

    /// The first application the journal could not record, if any: the
    /// journal is incomplete from it on.
    #[must_use]
    pub const fn failure(&self) -> Option<&RecordError> {
        self.failure.as_ref()
    }

    /// The entries, in the order the applications began.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The entry at `entry`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such entry.
    #[must_use]
    pub fn entry(&self, entry: EntryIndex) -> &Entry {
        &self.entries[entry.index()]
    }

    /// How many entries there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The applications of components [`Journaling::Shown`] that
    /// finished, in order: every page of the text the run wrote.
    #[must_use]
    pub fn shown(&self) -> &[EntryIndex] {
        &self.shown
    }

    /// The application whose result is what the run shows at `entry`: the
    /// last of [`shown`](Self::shown) that began no later than it, `entry`
    /// itself if it is one. Its result is the page; nothing is shown before
    /// the first.
    #[must_use]
    pub fn shown_at(&self, entry: EntryIndex) -> Option<EntryIndex> {
        let after = self.shown.partition_point(|&shown| shown <= entry);
        after.checked_sub(1).map(|last| self.shown[last])
    }

    /// The arguments of `entry`, in order.
    #[must_use]
    pub fn arguments(&self, entry: &Entry) -> &[Argument] {
        let first = entry.arguments.first as usize;
        &self.arguments[first..first + entry.arguments.count as usize]
    }

    /// The entries `entry` was descended into, in order: those whose
    /// parent it is.
    pub fn children(&self, entry: EntryIndex) -> impl Iterator<Item = EntryIndex> + '_ {
        // Children begin after their parent and before its next sibling.
        self.entries[entry.index() + 1..]
            .iter()
            .enumerate()
            .take_while(move |(_, later)| later.descents > self.entry(entry).descents)
            .filter(move |(_, later)| later.parent == Some(entry))
            .map(move |(offset, _)| EntryIndex::new(entry.index() + 1 + offset))
    }

    /// The identity of `component`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such component.
    #[must_use]
    pub fn component(&self, component: ComponentId) -> ComponentIdentity {
        self.components[component.index()]
    }

    /// The name at `name`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such name.
    #[must_use]
    pub fn name(&self, name: NameId) -> &HeldName {
        &self.names[name.index()]
    }

    /// The name of the definition `definition`, which a run applied to a
    /// value to prepare it.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such definition.
    #[must_use]
    pub fn definition(&self, definition: DefinitionId) -> &'static str {
        self.definitions[definition.index()]
    }

    /// The name of the kept list `list`, and the values of its entries.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such list.
    #[must_use]
    pub fn kept(&self, list: KeptId) -> (&HeldName, &[ValueId]) {
        let history = &self.kept[list.index()];
        (self.name(history.name), &history.entries)
    }

    /// The value at `value`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such value.
    #[must_use]
    pub fn value(&self, value: ValueId) -> &StoredValue {
        self.values.get(value)
    }

    /// What the journal holds.
    #[must_use]
    pub fn size(&self) -> JournalSize {
        JournalSize {
            entries: self.entries.len(),
            arguments: self.arguments.len(),
            components: self.components.len(),
            names: self.names.len(),
            values: self.values.len(),
            value_bits: self.values.bits(),
            encodings: self.encodings,
        }
    }

    /// Records what reducing `entry` alone costs, found by rebuilding it
    /// from the journal.
    ///
    /// Returns the cost recorded before, if there was one, and keeps it.
    pub fn record_cost_alone(&mut self, entry: EntryIndex, cost: Cost) -> Option<Cost> {
        let recorded = &mut self.entries[entry.index()].cost_alone;
        match *recorded {
            Some(before) => Some(before),
            None => {
                *recorded = Some(cost);
                None
            }
        }
    }

    /// The place of `component`, added if it is new.
    fn intern_component(&mut self, component: ComponentIdentity) -> ComponentId {
        if let Some(&place) = self.component_places.get(&component) {
            return place;
        }
        let place = ComponentId::new(self.components.len());
        self.components.push(component);
        self.component_places.insert(component, place);
        place
    }

    /// The place of `name`, added if it is new.
    fn intern_definition(&mut self, name: &'static str) -> DefinitionId {
        if let Some(&place) = self.definition_places.get(name) {
            return place;
        }
        let place = DefinitionId::new(self.definitions.len());
        self.definitions.push(name);
        self.definition_places.insert(name, place);
        place
    }

    fn intern_name(&mut self, name: &HeldName) -> NameId {
        if let Some(&place) = self.name_places.get(name) {
            return place;
        }
        let place = NameId::new(self.names.len());
        self.names.push(name.clone());
        self.name_places.insert(name.clone(), place);
        place
    }

    /// The place of the canonical term of `value`, added if it is new. The
    /// value interned last of each encoding is remembered with its place,
    /// so that a value passed to many applications in turn, as a product
    /// passes its vector to every row, is encoded once; a list of signed
    /// numbers is packed and not encoded at all.
    fn intern_value<M: Encoding>(&mut self, value: &M::Value) -> Result<ValueId, EncodingTooLong> {
        let encoding = TypeId::of::<M>();
        let remembered = self.last_values.get(&encoding).and_then(|(last, place)| {
            last.downcast_ref::<M::Value>().filter(|last| *last == value).map(|_| *place)
        });
        if let Some(place) = remembered {
            return Ok(place);
        }
        let most_bits = self.limit.get().saturating_mul(8);
        let numbers = packed::<M>(value).filter(|packed| packed.bits() <= most_bits);
        let place = match numbers {
            Some(packed) => self.values.intern_packed(packed),
            None => {
                if self.store.len() > STORE_NODES {
                    // The digester's table belongs to the store it was made on.
                    self.store = TermStore::new();
                    self.digester = Digester::new();
                }
                self.encodings += 1;
                let term = M::encode(value, &mut self.store).term();
                self.values.intern(&self.store, term, &mut self.digester, self.limit)?
            }
        };
        self.last_values.insert(encoding, (Box::new(value.clone()), place));
        Ok(place)
    }

    /// The place of `value`, a result made again by reducing `depth`
    /// applications, known by its digest and not kept if it is new.
    fn intern_replayed<M: Encoding>(&mut self, value: &M::Value, depth: u32) -> ValueId {
        let encoding = TypeId::of::<M>();
        let remembered = self.last_values.get(&encoding).and_then(|(last, place)| {
            last.downcast_ref::<M::Value>().filter(|last| *last == value).map(|_| *place)
        });
        if let Some(place) = remembered {
            return place;
        }
        if self.store.len() > STORE_NODES {
            self.store = TermStore::new();
            self.digester = Digester::new();
        }
        self.encodings += 1;
        let term = M::encode(value, &mut self.store).term();
        let place = self.values.intern_replayed(&self.store, term, &mut self.digester, depth);
        self.last_values.insert(encoding, (Box::new(value.clone()), place));
        place
    }

    /// How many applications making the arguments of `entry` again
    /// reduces: the most any of its values takes.
    fn argument_replays(&self, entry: EntryIndex) -> u32 {
        let replays = |value: Option<ValueId>| value.map_or(0, |value| self.value(value).replays());
        let result = |entry: EntryIndex| self.entries[entry.index()].result;
        self.arguments(&self.entries[entry.index()])
            .iter()
            .map(|argument| match *argument {
                Argument::Value(value) | Argument::Prepared { from: Source::Value(value), .. } => {
                    replays(Some(value))
                }
                Argument::Result(entry)
                | Argument::Prepared { from: Source::Result(entry), .. } => replays(result(entry)),
                Argument::Kept { list, length } => {
                    let entries = &self.kept[list.index()].entries[..length as usize];
                    entries.iter().map(|&value| replays(Some(value))).max().unwrap_or(0)
                }
                Argument::Entry { list, entry }
                | Argument::Prepared { from: Source::Entry { list, entry }, .. } => {
                    replays(Some(self.kept[list.index()].entries[entry as usize]))
                }
                Argument::Constant(_)
                | Argument::Built(_)
                | Argument::Row { .. }
                | Argument::Prepared { from: Source::Row { .. }, .. } => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// Notes the first failure.
    fn fail(&mut self, failure: RecordError) {
        self.failure.get_or_insert(failure);
    }
}

/// `value`, of the encoding `M`, packed if it is a list of signed numbers
/// within 64 bits each or of floating-point numbers of a packed format, a
/// Church numeral or a list of them.
fn packed<M: Encoding>(value: &M::Value) -> Option<Packed> {
    /// The floats of `value` packed, if it is a list of them in `P`, `W`.
    fn floats<const P: usize, const W: usize>(value: &dyn Any) -> Option<Packed> {
        let numbers = value.downcast_ref::<Vec<Floating<P, W>>>()?;
        Some(Packed::Floats(PackedFloats::new(numbers)))
    }
    let (encoding, value) = (TypeId::of::<M>(), value as &dyn Any);
    if encoding == TypeId::of::<List<Signed>>() {
        let numbers = value.downcast_ref::<Vec<Integer>>()?;
        PackedSigned::new(numbers).map(Packed::Signed)
    } else if encoding == TypeId::of::<List<Float<8, 8>>>() {
        floats::<8, 8>(value)
    } else if encoding == TypeId::of::<List<Float<24, 8>>>() {
        floats::<24, 8>(value)
    } else if encoding == TypeId::of::<List<Float<53, 11>>>() {
        floats::<53, 11>(value)
    } else if encoding == TypeId::of::<Church>() {
        value.downcast_ref::<u64>().map(|&count| Packed::Church(count))
    } else if encoding == TypeId::of::<List<Church>>() {
        value.downcast_ref::<Vec<u64>>().map(|counts| Packed::Churches(counts.clone()))
    } else {
        None
    }
}

/// Every application begins an entry, and its end gives the entry its
/// result and the cost of its reduction.
impl Observer for Journal {
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>) {
        let first = self.arguments.len();
        let mut recorder = Recorder::new(self);
        C::Arguments::visit(arguments, &mut recorder);
        let failure = recorder.into_failure();
        if let Some(error) = failure {
            self.fail(RecordError::ValueTooLong { component: application.component, error });
        }
        let count = self.arguments.len() - first;
        let entry = Entry {
            component: self.intern_component(application.component),
            stage: application.stage,
            descents: application.descents,
            parent: self.open.last().copied(),
            position: self.position(),
            arguments: Arguments {
                first: u32::try_from(first).expect("fewer than 2^32 arguments"),
                count: u32::try_from(count).expect("fewer than 2^32 arguments"),
            },
            result: None,
            passings: None,
            cost_in_run: None,
            cost_alone: None,
        };
        let place = EntryIndex::new(self.entries.len());
        self.entries.push(entry);
        self.open.push(place);
    }

    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>) {
        // An application that failed below it left entries open.
        let place = loop {
            let Some(place) = self.open.pop() else { return };
            if self.entries[place.index()].descents == application.descents {
                break place;
            }
        };
        let interned = match C::JOURNALING {
            Journaling::Kept => self.intern_value::<C::Result>(output),
            Journaling::Replayed | Journaling::Shown => {
                let depth = self.argument_replays(place).saturating_add(1);
                if depth > self.replay.get() {
                    self.intern_value::<C::Result>(output)
                } else {
                    Ok(self.intern_replayed::<C::Result>(output, depth))
                }
            }
        };
        match interned {
            Ok(result) => {
                if C::JOURNALING == Journaling::Shown {
                    self.shown.push(place);
                }
                self.values.produced(result, place);
                let entry = &mut self.entries[place.index()];
                entry.result = Some(result);
                entry.passings = application.passings;
                entry.cost_in_run = application.reduction.as_ref().map(Cost::of);
            }
            Err(error) => {
                self.fail(RecordError::ValueTooLong { component: application.component, error });
            }
        }
    }
}
