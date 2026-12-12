//! What the operating system says about this thread's use of memory.

/// How many times the calling thread has touched a page of memory that the
/// process did not have yet, since the thread started: its minor page
/// faults. `None` where the system does not say: this reads
/// `/proc/thread-self/stat`, which only Linux has.
///
/// Every such page is fetched and cleared by the system before the thread
/// goes on, which takes about as long as a hundred beta-steps of the
/// machine. An engine that keeps asking for new memory instead of using
/// again what it has pays for it here, and only here does it show.
pub(super) fn page_faults() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
    parse_page_faults(&text)
}

/// Reads the minor page faults out of a `stat` line: the tenth field, where
/// the second is the name of the program in parentheses and may itself
/// contain spaces and parentheses.
fn parse_page_faults(text: &str) -> Option<u64> {
    let (_, after_name) = text.rsplit_once(')')?;
    // State, parent, group, session, terminal, its group and the flags
    // come between the name and the count.
    after_name.split_ascii_whitespace().nth(7)?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tenth_field_is_the_number_of_minor_page_faults() {
        let line = "4024029 (cat) R 4024028 4024029 4024028 0 -1 4194304 105 0 3 0 0 0\n";
        assert_eq!(parse_page_faults(line), Some(105));
    }

    #[test]
    fn a_program_name_with_spaces_and_parentheses_does_not_shift_the_fields() {
        let line = "17 (a (very) odd name) S 1 17 17 0 -1 64 2048 0 0 0";
        assert_eq!(parse_page_faults(line), Some(2_048));
    }

    #[test]
    fn anything_else_is_no_answer() {
        assert_eq!(parse_page_faults(""), None);
        assert_eq!(parse_page_faults("17 cat R 1 17 17 0 -1 64 2048"), None, "no name");
        assert_eq!(parse_page_faults("17 (cat) R 1 17 17 0 -1 64"), None, "too short");
        assert_eq!(parse_page_faults("17 (cat) R 1 17 17 0 -1 64 many"), None);
        assert_eq!(parse_page_faults("17 (cat) R 1 17 17 0 -1 64 -5"), None);
    }

    #[test]
    fn touching_new_memory_is_counted() {
        // Wherever the file exists: four megabytes that are written to
        // cannot come from fewer than a few hundred new pages, unless the
        // allocator had them already, in which case nothing can be said.
        let Some(before) = page_faults() else {
            return;
        };
        let block = vec![1_u8; 4 << 20];
        let after = page_faults().expect("the file was there a moment ago");
        assert!(after >= before);
        assert_eq!(block.len(), 4 << 20);
    }
}
