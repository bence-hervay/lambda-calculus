use super::super::{Shortcut, Start};

#[test]
fn the_choices_read_back_their_names() {
    for start in Start::ALL {
        assert_eq!(start.to_string().parse(), Ok(start));
    }
    for shortcut in Shortcut::ALL {
        assert_eq!(shortcut.to_string().parse(), Ok(shortcut));
    }
    assert_eq!(Start::NAMES, ["bytes", "known-bytes", "characters"]);
    assert_eq!(Shortcut::NAMES, ["never", "whole-piece"]);
    let error = "words".parse::<Start>().unwrap_err();
    assert_eq!(
        error.to_string(),
        "unknown start \"words\": expected bytes, known-bytes or characters"
    );
}
