//! Control: loops, the forces that keep their memory flat, the statements
//! and stores programs are made of, and a language to write them in.
//!
//! [`iteration`] has the loops: while a condition holds, a number of times
//! known when the term is written, over the indices below a binary numeral
//! and over the elements of a list, each with a strict form. [`force`] has
//! the forces the strict forms take, one for each data type. [`state`] has
//! statements, functions from a state to the next, and the stores of
//! variables they change; [`escape`] has statements that can leave early.
//! [`imperative`] is a small imperative language over such stores, whose
//! programs are compiled to those statements and run natively as well.
//! [`machine`] has a counter machine and a stack machine, whose programs
//! are compiled to closures or run as data by one term. [`random`] has a
//! seeded generator of uniform numbers, whose steps a strict loop takes
//! beside the rest of its state, and [`sample`] draws by weights: an
//! index of a list of weights, and a token from a model's integer logits
//! at a temperature. [`generate`] has the loop of a language model, one
//! term whose reduction is a whole run, and the component of a staged run
//! that steps and chooses through its evaluator; and the same
//! loop in a rolling window, which keeps the model's state as a log of
//! what every position added, clears it when the positions are taken and
//! feeds its last tokens again, and draws its tokens with a generator
//! that goes on across the rolls if it is given one.
//!
//! The imperative language shows that the library is Turing-complete in
//! the way a programmer would: any program of structured commands and
//! unbounded `while` loops over the natural numbers, a language that
//! computes every computable function, becomes a term that ends with the
//! store the native interpreter ends with. The counter machine shows it
//! with the least that suffices: Minsky's increment and
//! decrement-or-jump are enough for every computable function, and
//! `counter_run` is one term that runs any such program handed to it as
//! data, as far as memory allows.
//!
//! # What programs cost
//!
//! [`ProgramCosts`] runs the programs of [`imperative`] and of [`machine`],
//! and the loop of [`generate`] on made-up models, natively and as terms.
//! A term's beta-steps are counted on the default machine, and the memory
//! it keeps is the most objects that survive a collection on a machine
//! that collects whenever its heap has doubled.
//! A program with arrays reads them out of its end store as a term, and
//! both counts include that reading. The tables are measured, and a test
//! holds them to what the library measures:
//!
#![doc = include_str!("costs.md")]
//!
//! The arithmetic is most of what a program costs, and the number of steps
//! says little about it. Lazy assignment takes fewer beta-steps on every
//! program, and keeps memory that grows with the run wherever a value is
//! only read at the end, as the sum of the squares and the counts of the
//! Collatz steps are; strict assignment keeps it flat, but for the array
//! of the sieve, which grows with its bound either way. Integers cost a
//! little more than natural numbers, and most where a program halves and
//! asks for parity, which is cheap on a binary numeral and dearer on its
//! sign and magnitude. Of the machines, the countdown keeps the same
//! memory however long it runs, and the counter machine's unary registers
//! grow with the sum. Of the loops, the tiny model's state, the token
//! before, is the token the run has just put out, so that forcing it
//! changes nothing; a flag that only the end would read is a chain of
//! negations unless it is forced. Either keeps a few objects a token while
//! the tokens are read back, the output's own size.
//!
//! After a change to the machine, the arithmetic or a definition that moves
//! the tables, regenerate them and say why they moved:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table control-programs \
//!     > crates/library/src/components/control/costs.md
//! ```

mod costs;
pub mod escape;
pub mod force;
pub mod generate;
pub mod imperative;
pub mod iteration;
pub mod machine;
mod memory;
pub mod random;
pub mod sample;
pub mod state;

pub use self::costs::{GenerationCost, MachineCost, ProgramCost, ProgramCosts, RunCost};

crate::component_family! {
    /// The groups of the control family.
    pub struct ControlFamily in "control" {
        /// Evaluating a value before going on.
        force: force::Forces,
        /// Loops.
        iteration: iteration::Loops,
        /// Statements and their sequence.
        state: state::Statements,
        /// Statements that can leave early.
        escape: escape::Escapes,
        /// The combinators of a small imperative language.
        imperative: imperative::Imperatives,
        /// A counter machine and a stack machine.
        machine: machine::Machines,
        /// A seeded generator of uniform numbers.
        random: random::Randoms,
        /// Drawing an index by weights, and a token from logits.
        sample: sample::Samples,
        /// The loop of a language model.
        generate: generate::Generations,
    }
}
