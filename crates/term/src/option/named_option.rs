//! The macro that gives the variants of an enum their names.

/// Gives the variants of an enum names: `ALL`, `NAMES`, `name`, `Display`
/// and `FromStr`, all from one table.
///
/// ```
/// use lambda_term::option::named_option;
///
/// #[derive(Clone, Copy, PartialEq, Eq, Debug)]
/// enum Answer {
///     Yes,
///     No,
/// }
///
/// named_option! {
///     Answer: "answer" {
///         Yes => "yes",
///         No => "no",
///     }
/// }
///
/// assert_eq!(Answer::ALL, [Answer::Yes, Answer::No]);
/// assert_eq!(Answer::No.to_string(), "no");
/// assert_eq!("yes".parse(), Ok(Answer::Yes));
/// assert!("maybe".parse::<Answer>().is_err());
/// ```
///
/// The [module](crate::option) has the grammar, the expansion written out,
/// and what the compiler checks about the table.
#[doc(hidden)]
#[macro_export]
macro_rules! __named_option {
    (
        $type:ty : $kind:literal {
            $first_variant:ident => $first_name:literal
            $(, $variant:ident => $name:literal)*
            $(,)?
        }
    ) => {
        impl $type {
            #[doc = concat!("Every ", $kind, ", each once, in the order of its table of names.")]
            pub const ALL: [Self; { [$first_name $(, $name)*].len() }] =
                [Self::$first_variant $(, Self::$variant)*];

            #[doc = concat!("The name of every ", $kind, ", in the order of [`ALL`](Self::ALL).")]
            pub const NAMES: [&'static str; Self::ALL.len()] = [$first_name $(, $name)*];

            #[doc = concat!(
                "The stable, machine-readable name of the ", $kind, ": `", $first_name, "`"
                $(, ", `", $name, "`")*, "."
            )]
            ///
            /// It is what `Display` writes and what `FromStr` reads.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    Self::$first_variant => $first_name,
                    $(Self::$variant => $name,)*
                }
            }
        }

        const _: () = {
            let variants = [<$type>::$first_variant as usize $(, <$type>::$variant as usize)*];
            assert!(
                $crate::option::are_distinct(&variants),
                "a variant is listed twice in the table of names"
            );
            assert!(
                $crate::option::names_are_distinct(&<$type>::NAMES),
                "two variants have the same name"
            );
        };

        /// Writes the [name](Self::name).
        impl ::std::fmt::Display for $type {
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                formatter.pad(self.name())
            }
        }

        /// Reads exactly the [names](Self::NAMES).
        impl ::std::str::FromStr for $type {
            type Err = $crate::option::UnknownName;

            fn from_str(name: &str) -> ::std::result::Result<Self, Self::Err> {
                match Self::NAMES.iter().position(|known| *known == name) {
                    ::std::option::Option::Some(position) => {
                        ::std::result::Result::Ok(Self::ALL[position])
                    }
                    ::std::option::Option::None => {
                        ::std::result::Result::Err($crate::option::UnknownName {
                            kind: $kind,
                            given: ::std::borrow::ToOwned::to_owned(name),
                            expected: &Self::NAMES,
                        })
                    }
                }
            }
        }
    };
}

/// Whether no number occurs twice. For [`named_option!`](macro@super::named_option),
/// which calls it on the discriminants of the variants it was given.
#[doc(hidden)]
#[must_use]
pub const fn are_distinct(numbers: &[usize]) -> bool {
    let mut later = 1;
    while later < numbers.len() {
        let mut earlier = 0;
        while earlier < later {
            if numbers[earlier] == numbers[later] {
                return false;
            }
            earlier += 1;
        }
        later += 1;
    }
    true
}

/// Whether no name occurs twice. For [`named_option!`](macro@super::named_option).
#[doc(hidden)]
#[must_use]
pub const fn names_are_distinct(names: &[&str]) -> bool {
    let mut later = 1;
    while later < names.len() {
        let mut earlier = 0;
        while earlier < later {
            if are_equal(names[earlier].as_bytes(), names[later].as_bytes()) {
                return false;
            }
            earlier += 1;
        }
        later += 1;
    }
    true
}

/// Equality of byte strings, for a `const fn`.
const fn are_equal(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut position = 0;
    while position < left.len() {
        if left[position] != right[position] {
            return false;
        }
        position += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::fmt::{Debug, Display};
    use std::hash::Hash;
    use std::str::FromStr;

    use super::*;
    use crate::option::{UnknownName, named_option};

    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum Shape {
        Round,
        Square,
        VeryFlat,
    }

    named_option! {
        Shape: "shape" {
            Round => "round",
            Square => "square",
            VeryFlat => "very-flat",
        }
    }

    /// One variant, a kind of two words, no comma after the last entry,
    /// discriminants of its own, and a path for a type.
    mod lonely {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[repr(u8)]
        pub(super) enum Only {
            One = 200,
        }
    }

    named_option! { lonely::Only: "only choice" { One => "one" } }
    use lonely::Only;

    /// A table in another order than the declaration.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum Direction {
        Up,
        Down,
    }

    named_option! { Direction: "direction" { Down => "down", Up => "up" } }

    /// Everything the macro promises of one enum.
    fn assert_is_a_named_option<T>(all: &[T], names: &'static [&'static str], kind: &'static str)
    where
        T: Copy + Eq + Hash + Debug + Display + FromStr<Err = UnknownName>,
    {
        // `ALL` lists every variant once, and `NAMES` a name for each.
        assert_eq!(all.len(), names.len());
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), all.len(), "a variant twice");
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len(), "a name twice");
        // Every name round-trips through `Display` and `FromStr`.
        for (option, name) in all.iter().zip(names) {
            assert_eq!(option.to_string(), *name);
            assert_eq!(name.parse::<T>().as_ref(), Ok(option));
            assert_eq!(option.to_string().parse::<T>().as_ref(), Ok(option));
        }
        // An unknown name is reported with the kind and the accepted names.
        for unknown in ["", "no-such-name", "Round", " round", "round "] {
            if names.contains(&unknown) {
                continue;
            }
            let error = unknown.parse::<T>().unwrap_err();
            assert_eq!(error, UnknownName { kind, given: unknown.to_owned(), expected: names });
        }
    }

    #[test]
    fn every_name_round_trips_and_unknown_names_are_reported() {
        assert_is_a_named_option(&Shape::ALL, &Shape::NAMES, "shape");
        assert_is_a_named_option(&Only::ALL, &Only::NAMES, "only choice");
        assert_is_a_named_option(&Direction::ALL, &Direction::NAMES, "direction");
    }

    #[test]
    fn all_lists_every_variant_once_in_the_order_of_the_table() {
        assert_eq!(Shape::ALL, [Shape::Round, Shape::Square, Shape::VeryFlat]);
        assert_eq!(Shape::NAMES, ["round", "square", "very-flat"]);
        assert_eq!(Only::ALL, [Only::One]);
        assert_eq!(Direction::ALL, [Direction::Down, Direction::Up]);
        assert_eq!(Direction::NAMES, ["down", "up"]);
        for shape in Shape::ALL {
            // A new variant that is missing from the table does not compile;
            // one that is missing from `ALL` would break this match first.
            match shape {
                Shape::Round | Shape::Square | Shape::VeryFlat => {}
            }
        }
    }

    #[test]
    fn the_name_is_known_at_compile_time() {
        const NAME: &str = Shape::VeryFlat.name();
        assert_eq!(NAME, "very-flat");
        assert_eq!(Shape::ALL.map(Shape::name), Shape::NAMES);
        assert_eq!(Direction::Up.name(), "up");
    }

    #[test]
    fn display_honours_width_and_alignment() {
        assert_eq!(format!("{}", Shape::Round), "round");
        assert_eq!(format!("[{:>8}]", Shape::Round), "[   round]");
        assert_eq!(format!("[{:<8}]", Shape::Square), "[square  ]");
        assert_eq!(format!("[{:^9}]", Only::One), "[   one   ]");
    }

    #[test]
    fn an_unknown_name_says_what_was_asked_for_and_what_there_is() {
        let error = "triangular".parse::<Shape>().unwrap_err();
        assert_eq!(error.kind, "shape");
        assert_eq!(error.given, "triangular");
        assert_eq!(error.expected, ["round", "square", "very-flat"]);
        assert_eq!(
            error.to_string(),
            "unknown shape \"triangular\": expected round, square or very-flat"
        );
        assert_eq!(
            "two".parse::<Only>().unwrap_err().to_string(),
            "unknown only choice \"two\": expected one"
        );
    }

    #[test]
    fn the_checks_of_the_table_tell_distinct_from_repeated() {
        assert!(are_distinct(&[]));
        assert!(are_distinct(&[7]));
        assert!(are_distinct(&[0, 1, 2, 200]));
        assert!(!are_distinct(&[0, 1, 0]));
        assert!(!are_distinct(&[3, 3]));

        assert!(names_are_distinct(&[]));
        assert!(names_are_distinct(&["a"]));
        assert!(names_are_distinct(&["a", "ab", "b", ""]));
        assert!(!names_are_distinct(&["a", "b", "a"]));
        assert!(!names_are_distinct(&["", ""]));
        // A prefix is another name.
        assert!(names_are_distinct(&["plain", "plain-pbm"]));
    }
}
