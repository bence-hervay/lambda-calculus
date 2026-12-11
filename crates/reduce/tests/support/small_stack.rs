//! Running a test where host recursion fails loudly.

/// Runs `test` on a thread with a deliberately small stack, so that any
/// recursion proportional to the size of a term overflows it.
pub fn with_small_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(test)
        .expect("thread spawns")
        .join()
        .expect("test passes on a small stack");
}
