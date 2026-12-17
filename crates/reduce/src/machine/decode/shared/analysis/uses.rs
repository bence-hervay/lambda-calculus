//! The uses of each element: what the term of a thunk, a closure, code in
//! an environment or the frames of a computation are made of, as
//! elements of the graph, and the deepest level each refers to.

use lambda_term::{Depth, Node, TermId, TermStore};

use crate::machine::code::{CodeId, GlobalId, HeadKind, Instruction};
use crate::machine::frame::Frame;
use crate::machine::heap::{Binding, Environment, ThunkId, ThunkState, Value};
use crate::machine::{Control, Machine};

use super::super::copied::ClosedValue;

use super::{Analysis, CutId, Key, Uses};

impl Machine {
    /// The uses of the frames from `start` to `end` and of what is above
    /// them: the next cut, or the control.
    pub(super) fn region_uses(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        (start, depth): (usize, Depth),
        end: usize,
        next: usize,
    ) {
        let mut depth = depth;
        let mut values = std::mem::take(&mut uses.analysis.spine_values);
        let first = next.checked_sub(1);
        self.spine_values(uses.analysis, (start, end), first, &mut values);
        let mut values_left = values.iter().copied().peekable();
        for position in start..end {
            uses.analysis.effort += 1;
            match self.stack[position] {
                Frame::SpineFunction(_)
                    if values_left.peek().is_some_and(|&(at, _)| at == position) =>
                {
                    let (_, value) = values_left.next().expect("the value was peeked at");
                    self.value_uses(store, uses, value, true, true);
                }
                Frame::Argument(thunk) | Frame::SpineArgument(thunk) => {
                    self.thunk_use(store, uses, thunk, true, true);
                }
                Frame::Abstraction => {
                    uses.inside_binder = true;
                    depth = depth.inside_binder();
                }
                // Elsewhere, the first arguments with the variable, or the
                // arguments one by one, whose normal forms the heap
                // remembers as those of thunks are the thunks. The rest is
                // built, and the levels of the built terms of a computation
                // in progress are read from its thunk's value.
                Frame::SpineFunction(function) => {
                    let mut function = function;
                    loop {
                        uses.analysis.effort += 1;
                        if let Some(thunk) = uses.analysis.read_back_to(function, depth) {
                            self.thunk_use(store, uses, thunk, true, true);
                            break;
                        }
                        let Node::App(head, argument) = store.node(function) else { break };
                        if let Some(thunk) = uses.analysis.read_back_to(argument, depth) {
                            self.thunk_use(store, uses, thunk, true, true);
                        }
                        function = head;
                    }
                }
                Frame::Update(_) | Frame::CacheNormalForm(_) => {}
            }
        }
        uses.analysis.spine_values = values;
        if let Some(cut) = uses.analysis.cuts.get(next) {
            let thunk = cut.thunk;
            uses.element(Key::Thunk(thunk), true, true);
            return;
        }
        match self.control {
            Control::Evaluate { code, environment } => {
                self.code_use(store, uses, code, environment);
            }
            Control::Continue(value) | Control::Normalize(value) => {
                self.value_uses(store, uses, value, true, true);
            }
            Control::Rebuild(_) | Control::Halted(_) => {}
        }
    }

    /// The uses of a thunk's term.
    pub(super) fn thunk_uses(&mut self, store: &TermStore, uses: &mut Uses<'_>, thunk: ThunkId) {
        if let Some(cut) = uses.analysis.cut_of(thunk) {
            uses.computation = true;
            // What it stands for is the work in progress. Unless that is
            // evaluation, which refers to nothing its thunk did not, the
            // levels are those of the value being read back: the frames
            // above may be under binders of their own.
            let evaluating = uses.analysis.cuts[cut].evaluating;
            uses.element(Key::Region(CutId::from_position(cut)), true, evaluating);
            if !evaluating {
                let ThunkState::Evaluated(value) = self.heap.state(thunk) else {
                    unreachable!("a thunk is read back once it has been evaluated")
                };
                self.value_uses(store, uses, value, false, true);
            }
        } else if self.written_as_normal_form(thunk) {
            // Written as its normal form, which refers to no more levels
            // than the value it was read back from.
            match self.heap.state(thunk) {
                ThunkState::Evaluated(value) => self.value_uses(store, uses, value, false, true),
                ThunkState::Delayed { .. } => unreachable!("a normal form is read from a value"),
            }
        } else {
            match self.heap.state(thunk) {
                // A constant is no computation: evaluating it takes no
                // beta-step.
                ThunkState::Delayed { code, environment } => {
                    if self.constant(store, code).is_none() {
                        uses.computation = true;
                        self.code_use(store, uses, code, environment);
                    }
                }
                ThunkState::Evaluated(value) => self.value_uses(store, uses, value, true, true),
            }
        }
    }

    /// The uses of a value.
    fn value_uses(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        value: Value,
        counted: bool,
        scoped: bool,
    ) {
        match value {
            Value::Closure { body, environment } => {
                if self.constant_body(store, body).is_none() {
                    uses.element(Key::Closure(body, environment), counted, scoped);
                }
            }
            Value::Neutral { level, mut spine } => {
                uses.level(level);
                while let Some((thunk, before)) = self.heap.last_argument(spine) {
                    self.thunk_use(store, uses, thunk, counted, scoped);
                    spine = before;
                }
            }
        }
    }

    /// A use of a thunk: of its element, or of the level of the variable it
    /// holds.
    fn thunk_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        thunk: ThunkId,
        counted: bool,
        scoped: bool,
    ) {
        let thunk = self.heap.resolve(thunk);
        if uses.analysis.is_decoding_variable(self, thunk) {
            return;
        }
        if uses.analysis.cut_of(thunk).is_none() {
            if let Some(level) = self.is_bare_variable(thunk) {
                uses.level(level);
                return;
            }
            if let Some(value) = self.closed_value(store, uses.analysis, thunk)
                && uses.analysis.copies.measure(store, value)
            {
                return;
            }
        }
        uses.element(Key::Thunk(thunk), counted, scoped);
    }

    /// The closed value a thunk holds, if it is not a root of a session,
    /// which the decoding may write in every place the thunk is used: the
    /// thunk's code if that is a [constant](Self::constant), or the
    /// abstraction it evaluated to if its body is one.
    pub(in crate::machine::decode::shared) fn closed_value(
        &self,
        store: &TermStore,
        analysis: &Analysis,
        thunk: ThunkId,
    ) -> Option<ClosedValue> {
        if analysis.copies.is_root(thunk) {
            return None;
        }
        match self.heap.state(thunk) {
            ThunkState::Delayed { code, .. } => self.constant(store, code).map(ClosedValue::Term),
            ThunkState::Evaluated(Value::Closure { body, .. }) => {
                self.constant_body(store, body).map(ClosedValue::Abstraction)
            }
            ThunkState::Evaluated(Value::Neutral { .. }) => None,
        }
    }

    /// The uses of code in an environment.
    pub(super) fn code_uses(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        code: CodeId,
        environment: Environment,
    ) {
        let head =
            |machine: &mut Self, uses: &mut Uses<'_>, head: crate::machine::code::Head| match head
                .kind()
            {
                HeadKind::Code(function) => machine.code_use(store, uses, function, environment),
                HeadKind::Variable(index) => machine.variable_use(store, uses, environment, index),
            };
        match self.code.instruction(code) {
            Instruction::Variable(index) => self.variable_use(store, uses, environment, index),
            Instruction::Global(global) => self.global_use(store, uses, global),
            Instruction::Abstraction { body } => self.closure_use(store, uses, body, environment),
            Instruction::ClosedAbstraction { body } => {
                self.closure_use(store, uses, body, Environment::EMPTY);
            }
            Instruction::Apply { function, argument } => {
                head(self, uses, function);
                self.code_use(store, uses, argument, environment);
            }
            Instruction::ApplyVariable { function, argument } => {
                head(self, uses, function);
                self.variable_use(store, uses, environment, argument);
            }
            Instruction::ApplyGlobal { function, argument } => {
                head(self, uses, function);
                self.global_use(store, uses, argument);
            }
            Instruction::ApplyAbstraction { function, body } => {
                head(self, uses, function);
                self.closure_use(store, uses, body, environment);
            }
        }
    }

    fn variable_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        environment: Environment,
        index: lambda_term::Index,
    ) {
        match self.heap.find(environment, index) {
            Binding::Bound(thunk) => self.thunk_use(store, uses, thunk, true, true),
            Binding::Outside(index) => {
                let Value::Neutral { level, .. } = self.free_variable(index) else {
                    unreachable!("a free variable is neutral")
                };
                uses.level(level);
            }
        }
    }

    /// A use of code in an environment: of its element, or of nothing if
    /// it is a constant, which is written as it is.
    pub(super) fn code_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        code: CodeId,
        environment: Environment,
    ) {
        if self.constant(store, code).is_none() {
            let key = self.code_key(store, code, environment);
            uses.element(key, true, true);
        }
    }

    /// A use of an abstraction: of its element, or of nothing if it is a
    /// constant.
    fn closure_use(
        &mut self,
        store: &TermStore,
        uses: &mut Uses<'_>,
        body: CodeId,
        environment: Environment,
    ) {
        if self.constant_body(store, body).is_none() {
            uses.element(Key::Closure(body, environment), true, true);
        }
    }

    fn global_use(&mut self, store: &TermStore, uses: &mut Uses<'_>, global: GlobalId) {
        if self.constant(store, self.code.global_body(global)).is_some() {
            return;
        }
        match self.globals[global.position()] {
            Some(thunk) => self.thunk_use(store, uses, thunk, true, true),
            None => uses.element(Key::Global(global), true, true),
        }
    }

    /// The term of code that is a constant, closed and in normal form,
    /// which the decoding writes as it is.
    ///
    /// No state of the machine is anything but such a term: its
    /// abstractions are made again wherever they are applied, its shared
    /// closed subterms are constants too, and a normal form read back from
    /// it is itself. So it is written as its source, which the store holds
    /// already, and nothing in it is analysed, walked or bound: a model's
    /// weights cost the decoding nothing, and every form of a run holds
    /// them as the same terms.
    pub(in crate::machine::decode::shared) fn constant(
        &self,
        store: &TermStore,
        code: CodeId,
    ) -> Option<TermId> {
        let source = self.code.source(code);
        (store.is_closed(source) && store.is_normal(source)).then_some(source)
    }

    /// The body of an abstraction that is a [constant](Self::constant),
    /// whatever its environment: one that refers to no variable but its
    /// own, and is in normal form.
    pub(in crate::machine::decode::shared) fn constant_body(
        &self,
        store: &TermStore,
        body: CodeId,
    ) -> Option<TermId> {
        let source = self.code.source(body);
        (store.free_depth(source).get() <= 1 && store.is_normal(source)).then_some(source)
    }

    /// The key of code in an environment: closed code means the same in
    /// every environment.
    pub(in crate::machine::decode::shared) fn code_key(
        &self,
        store: &TermStore,
        code: CodeId,
        environment: Environment,
    ) -> Key {
        if store.is_closed(self.code.source(code)) {
            Key::Code(code, Environment::EMPTY)
        } else {
            Key::Code(code, environment)
        }
    }
}
