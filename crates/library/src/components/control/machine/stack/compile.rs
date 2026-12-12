//! A stack program as a term, in either form.

use lambda_term::TermId;

use super::super::Machines;
use super::super::form::{CompileOptions, Form, list_of};
use super::super::table::Table;
use super::listed::{Constructor, ListedProgram, ListedValue, construct};
use super::syntax::{Instruction, Program};
use crate::components::control::imperative::{Arithmetic, Operations};
use crate::components::control::state::store::{Store, StoreLayout};
use crate::components::{ComponentGroup, Lists};
use crate::encoding::Encoding;
use crate::library::{Library, LoadError};
use crate::reference::Specified;
use crate::typed::control::Statement;
use crate::typed::{Church, Typed};

/// The memory of a program over numbers `N` and the layout `L`.
type Memory<N, L> = Store<N, L>;

/// A program over numbers `N` and the layout `L` in the listed form.
type Listed<N, L> = ListedProgram<N, Memory<N, L>>;

/// The program as a statement on its memory, in the
/// [threaded](Form::Threaded) form.
///
/// # Errors
///
/// Fails if `library` lacks the components of the machine or of the
/// arithmetic; a library that has loaded every definition of the standard
/// library has them all.
pub fn compile<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
) -> Result<Typed<Statement<Memory<N, L>>>, LoadError> {
    compile_with(program, library, CompileOptions::DEFAULT)
}

/// The program as a statement on its memory, in the form `options` choose:
/// the run from its first instruction with an empty stack.
///
/// The [threaded](Form::Threaded) form is a closure for every instruction,
/// handed the code that follows it; only the code at a target is reached
/// through the table. The [listed](Form::Listed) form is `stack_run program
/// program nil`, with the program as [`list`] makes it.
///
/// # Errors
///
/// Fails if `library` lacks the components of the machine or of the
/// arithmetic; a library that has loaded every definition of the standard
/// library has them all.
pub fn compile_with<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    options: CompileOptions,
) -> Result<Typed<Statement<Memory<N, L>>>, LoadError> {
    let machines = Machines::bind(library)?;
    let empty = Lists::bind(library)?.nil::<N>().term().term();
    let code = match options.form {
        Form::Threaded => threaded(program, &machines, library)?,
        Form::Listed => {
            let run = machines.stack_run::<N, Memory<N, L>>().term().term();
            let listed = list(program, library)?.term().term();
            library.store_mut().app_many(run, [listed, listed])
        }
    };
    Ok(Typed::assume(library.store_mut().app(code, empty)))
}

/// The program as data: the list of its instructions, each built of the
/// constructors of a [`ListedInstruction`](super::ListedInstruction) with the terms it needs: the
/// number it pushes, the getter or the setter of its variable, the
/// component of its operation, and the zero test of the arithmetic for a
/// conditional jump.
///
/// # Errors
///
/// Fails if `library` lacks the components of the arithmetic.
pub fn list<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
) -> Result<Specified<Listed<N, L>>, LoadError> {
    let operations = N::operations(library)?;
    let store = library.store_mut();
    let layout = program.layout();
    let instructions: Vec<_> = program
        .instructions()
        .iter()
        .map(|instruction| match instruction {
            Instruction::Push(value) => {
                let number = N::encode(value, store).term();
                construct(Constructor::Push, &[number], Ok(ListedValue::Push(value.clone())), store)
            }
            Instruction::Load(variable) => {
                let get = layout.get::<N>(*variable, store).expect("a variable of the program");
                let meaning = get.reference().cloned().map(ListedValue::Load);
                construct(Constructor::Load, &[get.term().term()], meaning, store)
            }
            Instruction::Store(variable) => {
                let set = layout.set::<N>(*variable, store).expect("a variable of the program");
                let meaning = set.reference().cloned().map(ListedValue::Store);
                construct(Constructor::Store, &[set.term().term()], meaning, store)
            }
            Instruction::Operate(operator) => {
                let operation = operations.operation(*operator);
                let meaning = operation.reference().cloned().map(ListedValue::Operate);
                construct(Constructor::Operate, &[operation.term().term()], meaning, store)
            }
            Instruction::Apply(operator) => {
                let operation = operations.unary(*operator);
                let meaning = operation.reference().cloned().map(ListedValue::Apply);
                construct(Constructor::Apply, &[operation.term().term()], meaning, store)
            }
            Instruction::JumpIfZero(target) => {
                let test = &operations.is_zero;
                let target = u64::from(target.position());
                let address = Church::encode(&target, store).term();
                let meaning =
                    test.reference().cloned().map(|test| ListedValue::JumpIf { test, target });
                construct(Constructor::JumpIf, &[test.term().term(), address], meaning, store)
            }
            Instruction::Jump(target) => {
                let target = u64::from(target.position());
                let address = Church::encode(&target, store).term();
                construct(Constructor::Jump, &[address], Ok(ListedValue::Jump(target)), store)
            }
            Instruction::Halt => construct(Constructor::Halt, &[], Ok(ListedValue::Halt), store),
        })
        .collect();
    Ok(list_of(&instructions, store))
}

/// The threaded form: a block for the start and for every target, each
/// the code of its instructions up to the next block, a jump or a halt.
fn threaded<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    machines: &Machines,
    library: &mut Library,
) -> Result<TermId, LoadError> {
    type M<N, L> = Memory<N, L>;
    let operations: Operations<N> = N::operations(library)?;
    let push = machines.stack_push::<N, M<N, L>>().term().term();
    let load = machines.stack_load::<N, M<N, L>>().term().term();
    let store_value = machines.stack_store::<N, M<N, L>>().term().term();
    let operate = machines.stack_operate::<N, M<N, L>>().term().term();
    let apply = machines.stack_apply::<N, M<N, L>>().term().term();
    let jump_if = machines.stack_jump_if::<N, M<N, L>>().term().term();
    let halt = machines.stack_halt::<N, M<N, L>>().term().term();
    let is_zero = operations.is_zero.term().term();
    let store = library.store_mut();
    let layout = program.layout();
    let instructions = program.instructions();
    // The block that starts at each address, if one does: the first
    // instruction and every target.
    let mut blocks: Vec<Option<u32>> = vec![None; instructions.len()];
    blocks[0] = Some(0);
    for instruction in instructions {
        if let Instruction::JumpIfZero(target) | Instruction::Jump(target) = instruction {
            blocks[target.index()] = Some(0);
        }
    }
    let mut count = 0;
    for block in blocks.iter_mut().flatten() {
        *block = count;
        count += 1;
    }
    let table = Table::new(count as usize);
    let block_at = |address: usize| blocks[address].expect("a target starts a block");
    let mut bodies = Vec::with_capacity(count as usize);
    for start in (0..instructions.len()).filter(|&address| blocks[address].is_some()) {
        // The block runs to a halt or a jump, or to where the next block
        // starts or the program ends.
        let mut end = start;
        loop {
            let instruction = &instructions[end];
            end += 1;
            let falls_through = !matches!(instruction, Instruction::Halt | Instruction::Jump(_));
            if !falls_through || end == instructions.len() || blocks[end].is_some() {
                break;
            }
        }
        let mut code = if end == instructions.len() {
            halt
        } else {
            match blocks[end] {
                Some(block) => table.jump(block, 2, store),
                None => halt,
            }
        };
        for instruction in instructions[start..end].iter().rev() {
            code = match instruction {
                Instruction::Push(value) => {
                    let number = N::encode(value, store).term();
                    store.app_many(push, [number, code])
                }
                Instruction::Load(variable) => {
                    let get = layout.getter(*variable, store).expect("a variable of the program");
                    store.app_many(load, [get, code])
                }
                Instruction::Store(variable) => {
                    let set = layout.setter(*variable, store).expect("a variable of the program");
                    store.app_many(store_value, [set, code])
                }
                Instruction::Operate(operator) => {
                    let operation = operations.operation(*operator).term().term();
                    store.app_many(operate, [operation, code])
                }
                Instruction::Apply(operator) => {
                    let operation = operations.unary(*operator).term().term();
                    store.app_many(apply, [operation, code])
                }
                Instruction::JumpIfZero(target) => {
                    let target = table.jump(block_at(target.index()), 2, store);
                    store.app_many(jump_if, [is_zero, target, code])
                }
                Instruction::Jump(target) => table.jump(block_at(target.index()), 2, store),
                Instruction::Halt => halt,
            };
        }
        bodies.push(code);
    }
    Ok(table.enter(&bodies, 0, store))
}
