//! Running a test on a small host stack.

use std::panic;
use std::thread;

/// The size in bytes of the stack that [`with_small_stack`] runs a test on.
///
/// A term a hundred thousand nodes deep overflows it many times over if
/// anything recurses once per node, and the loops and explicit stacks that
/// the workspace uses instead need only a fraction of it.
pub const SMALL_STACK: usize = 256 * 1024;

/// Runs `test` on a thread with a stack of [`SMALL_STACK`] bytes and returns
/// what it returns, so that recursion on the host stack in proportion to
/// the size of a term fails loudly instead of passing by luck.
///
/// # Panics
///
/// Panics as `test` does, with the same message, and if the thread cannot
/// be started. A stack that overflows ends the whole test process.
pub fn with_small_stack<Outcome: Send + 'static>(
    test: impl FnOnce() -> Outcome + Send + 'static,
) -> Outcome {
    let running =
        thread::Builder::new().stack_size(SMALL_STACK).spawn(test).expect("the thread starts");
    running.join().unwrap_or_else(|panicked| panic::resume_unwind(panicked))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::measure;
    use crate::store::TermStore;
    use crate::testing::church_numeral;

    #[test]
    fn a_test_on_a_small_stack_runs_and_hands_back_its_result() {
        assert_eq!(with_small_stack(|| 6 * 7), 42);
        let thread = with_small_stack(|| thread::current().id());
        assert_ne!(thread, thread::current().id(), "the test runs on a thread of its own");
        // Deep terms are no trouble for code that does not recurse.
        with_small_stack(|| {
            let mut store = TermStore::new();
            let numeral = church_numeral(&mut store, 300_000);
            assert_eq!(measure(&store, numeral).height, 300_002);
        });
    }

    #[test]
    #[should_panic(expected = "the failure of the test itself")]
    fn a_test_that_fails_on_a_small_stack_fails_with_its_own_message() {
        with_small_stack(|| panic!("the failure of the test itself"));
    }
}
