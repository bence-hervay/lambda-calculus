//! The vendored files: that they read, that they are what they claim to be,
//! and that they agree with what Rust's own tables say.

use super::*;

fn range(first: u32, last: u32) -> CodePointRange {
    CodePointRange::new(CodePoint::new(first), CodePoint::new(last)).unwrap()
}

/// The version Rust's `char` methods follow, as a [`Version`].
fn rust_version() -> Version {
    let (major, minor, update) = char::UNICODE_VERSION;
    Version { major, minor, update }
}

#[test]
fn every_vendored_file_reads_and_names_its_own_version_in_its_first_line() {
    for file in CategoryFile::ALL {
        let first = file.text().lines().next().unwrap_or_default();
        assert_eq!(first, format!("# DerivedGeneralCategory-{}.txt", file.version()));
        for line in file.ranges() {
            line.unwrap_or_else(|error| {
                panic!("{} {}: {error}", CategoryFile::NAME, file.version())
            });
        }
    }
    for file in PropertyFile::ALL {
        let first = file.text().lines().next().unwrap_or_default();
        assert_eq!(first, format!("# PropList-{}.txt", file.version()));
        for property in BinaryProperty::ALL {
            for line in file.ranges(property) {
                line.unwrap_or_else(|error| {
                    panic!("{} {}: {error}", PropertyFile::NAME, file.version())
                });
            }
        }
    }
}

#[test]
fn every_code_point_has_exactly_one_category_in_every_version() {
    for file in CategoryFile::ALL {
        let mut ranges: Vec<CodePointRange> =
            file.ranges().map(|line| line.expect("the file reads").range).collect();
        ranges.sort_unstable();
        let mut next = 0;
        for range in ranges {
            assert_eq!(
                range.first().get(),
                next,
                "{}: a gap or an overlap at {range}",
                file.version()
            );
            next = range.last().get() + 1;
        }
        assert_eq!(next, CodePoint::MAX.get() + 1, "{}", file.version());
    }
}

#[test]
fn the_classes_tokenizers_use_have_the_sizes_of_their_versions() {
    let sizes = |file: CategoryFile| {
        let letters = file.code_points_in(CategoryGroup::Letter).expect("the file reads");
        let numbers = file.code_points_in(CategoryGroup::Number).expect("the file reads");
        (letters.len(), numbers.len())
    };
    assert_eq!(sizes(CategoryFile::UNICODE_16_0_0), (141_028, 1_911));
    assert_eq!(sizes(CategoryFile::UNICODE_17_0_0), (145_672, 1_924));
    let white_space = PropertyFile::UNICODE_16_0_0
        .code_points_with(BinaryProperty::WhiteSpace)
        .expect("the file reads");
    assert_eq!(white_space.len(), 25);
    // Eleven lines, of which two are neighbours: U+2028 and U+2029.
    let lines = PropertyFile::UNICODE_16_0_0.ranges(BinaryProperty::WhiteSpace).count();
    assert_eq!((lines, white_space.ranges().len()), (11, 10));
}

#[test]
fn version_17_adds_thirteen_numbers_and_takes_none_away() {
    let numbers = |file: CategoryFile| file.code_points_in(CategoryGroup::Number).unwrap();
    let (old, new) = (numbers(CategoryFile::UNICODE_16_0_0), numbers(CategoryFile::UNICODE_17_0_0));
    let added: CodePointSet = new
        .ranges()
        .iter()
        .flat_map(|range| range.first().get()..=range.last().get())
        .map(CodePoint::new)
        .filter(|&code_point| !old.contains(code_point))
        .map(CodePointRange::single)
        .collect();
    assert_eq!(added.ranges(), [range(0x11DE0, 0x11DE9), range(0x16FF4, 0x16FF6)]);
    assert!(
        old.ranges().iter().all(|range| new.contains(range.first()) && new.contains(range.last()))
    );
    assert_eq!(new.len() - old.len(), added.len());
}

#[test]
fn white_space_is_what_rust_calls_whitespace() {
    // `White_Space` has not changed since Unicode 6.3, so any Rust agrees.
    let white_space =
        PropertyFile::UNICODE_16_0_0.code_points_with(BinaryProperty::WhiteSpace).unwrap();
    for character in '\0'..=char::MAX {
        assert_eq!(
            white_space.contains(character.into()),
            character.is_whitespace(),
            "{character:?}"
        );
    }
}

#[test]
fn numbers_and_controls_are_what_rust_says_at_its_own_version() {
    // Rust's tables follow one version, which depends on the compiler that
    // runs the test: the comparison is made with the vendored file of that
    // version, if there is one. Controls have not changed in any version.
    for file in CategoryFile::ALL {
        let controls: CodePointSet = file
            .ranges()
            .map(|line| line.unwrap())
            .filter(|line| line.category == GeneralCategory::Control)
            .map(|line| line.range)
            .collect();
        for character in '\0'..=char::MAX {
            assert_eq!(
                controls.contains(character.into()),
                character.is_control(),
                "{character:?}"
            );
        }
        if file.version() == rust_version() {
            let numbers = file.code_points_in(CategoryGroup::Number).unwrap();
            for character in '\0'..=char::MAX {
                assert_eq!(
                    numbers.contains(character.into()),
                    character.is_numeric(),
                    "{character:?}"
                );
            }
        }
    }
}

#[test]
fn versions_are_written_with_three_numbers() {
    assert_eq!(CategoryFile::UNICODE_17_0_0.version().to_string(), "17.0.0");
    assert!(CategoryFile::UNICODE_16_0_0.version() < CategoryFile::UNICODE_17_0_0.version());
    assert_eq!(PropertyFile::UNICODE_16_0_0.version(), CategoryFile::UNICODE_16_0_0.version());
}
