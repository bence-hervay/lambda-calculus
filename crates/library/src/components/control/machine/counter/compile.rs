//! A counter program as a term, in either form.

use lambda_term::{TermId, TermStore};

use super::super::Machines;
use super::super::form::{CompileOptions, Form, list_of};
use super::super::table::Table;
use super::listed::{self, ListedProgram};
use super::syntax::{Instruction, Program};
use crate::components::ComponentGroup;
use crate::components::control::state::store::{Store, StoreLayout, Variable};
use crate::encoding::Encoding;
use crate::library::{Library, LoadError};
use crate::reference::Specified;
use crate::typed::control::Statement;
use crate::typed::{Church, Typed, Unary};

/// The registers of a program of layout `L`.
type Registers<L> = Store<Unary, L>;

/// The getter and the setter of a register.
type Accessors<L> = (Specified<listed::Get<Registers<L>>>, Specified<listed::Set<Registers<L>>>);

/// The program as a statement on its registers, in the
/// [threaded](Form::Threaded) form.
///
/// # Errors
///
/// Fails if `library` lacks the components of the machine; a library that
/// has loaded every definition of the standard library has them all.
pub fn compile<L: StoreLayout>(
    program: &Program<L>,
    library: &mut Library,
) -> Result<Typed<Statement<Registers<L>>>, LoadError> {
    compile_with(program, library, CompileOptions::DEFAULT)
}

/// The program as a statement on its registers, in the form `options`
/// choose.
///
/// The [threaded](Form::Threaded) form is a closure for every
/// instruction, handed the code at the instructions it goes on with
/// through a table of them all. The [listed](Form::Listed) form is
/// `counter_run program 0`, with the program as [`list`] makes it.
///
/// # Errors
///
/// Fails if `library` lacks the components of the machine; a library that
/// has loaded every definition of the standard library has them all.
pub fn compile_with<L: StoreLayout>(
    program: &Program<L>,
    library: &mut Library,
    options: CompileOptions,
) -> Result<Typed<Statement<Registers<L>>>, LoadError> {
    let machines = Machines::bind(library)?;
    let term = match options.form {
        Form::Threaded => threaded(program, &machines, library.store_mut()),
        Form::Listed => {
            let run = machines.counter_run::<Registers<L>>().term().term();
            let store = library.store_mut();
            let listed = list(program, store).term().term();
            let start = Church::encode(&0, store).term();
            store.app_many(run, [listed, start])
        }
    };
    Ok(Typed::assume(term))
}

/// The program as data: the list of its instructions, each built of the
/// constructors of a [`ListedInstruction`](super::ListedInstruction) with the getter and the setter of
/// its register.
pub fn list<L: StoreLayout>(
    program: &Program<L>,
    store: &mut TermStore,
) -> Specified<ListedProgram<Registers<L>>> {
    let layout = program.layout();
    let instructions: Vec<_> = program
        .instructions()
        .iter()
        .map(|instruction| match *instruction {
            Instruction::Increment { register, next } => {
                let (get, set) = accessors(layout, register, store);
                listed::increment(&get, &set, next.position().into(), store)
            }
            Instruction::Decrement { register, next, otherwise } => {
                let (get, set) = accessors(layout, register, store);
                let (next, otherwise) = (next.position().into(), otherwise.position().into());
                listed::decrement(&get, &set, next, otherwise, store)
            }
            Instruction::Halt => listed::halt(store),
        })
        .collect();
    list_of(&instructions, store)
}

/// The getter and the setter of a register of the program.
fn accessors<L: StoreLayout>(
    layout: &L,
    register: Variable,
    store: &mut TermStore,
) -> Accessors<L> {
    let get = layout.get::<Unary>(register, store).expect("a register of the program");
    let set = layout.set::<Unary>(register, store).expect("a register of the program");
    (get, set)
}

/// The threaded form: a block for every instruction.
fn threaded<L: StoreLayout>(
    program: &Program<L>,
    machines: &Machines,
    store: &mut TermStore,
) -> TermId {
    let increment = machines.counter_increment::<Registers<L>>().term().term();
    let decrement = machines.counter_decrement::<Registers<L>>().term().term();
    let halt = machines.counter_halt::<Registers<L>>().term().term();
    let layout = program.layout();
    let table = Table::new(program.instructions().len());
    let bodies: Vec<TermId> = program
        .instructions()
        .iter()
        .map(|instruction| match *instruction {
            Instruction::Increment { register, next } => {
                let (get, set) = accessors(layout, register, store);
                let next = table.jump(next.position(), 1, store);
                store.app_many(increment, [get.term().term(), set.term().term(), next])
            }
            Instruction::Decrement { register, next, otherwise } => {
                let (get, set) = accessors(layout, register, store);
                let next = table.jump(next.position(), 1, store);
                let otherwise = table.jump(otherwise.position(), 1, store);
                store.app_many(decrement, [get.term().term(), set.term().term(), next, otherwise])
            }
            Instruction::Halt => halt,
        })
        .collect();
    table.enter(&bodies, 0, store)
}
