//! The definitions every family builds on.

use super::Definition;

/// Booleans, Church numerals and their arithmetic, and a fixed-point
/// combinator. [`Builder::new`](super::Builder::new) starts with these.
pub const PRELUDE: &[Definition] = &[
    ("true", "λa b. a"),
    ("false", "λa b. b"),
    ("zero", "λf x. x"),
    ("one", "λf x. f x"),
    ("two", "λf x. f (f x)"),
    ("three", "λf x. f (f (f x))"),
    ("four", "λf x. f (f (f (f x)))"),
    ("five", "λf x. f (f (f (f (f x))))"),
    ("six", "λf x. f (f (f (f (f (f x)))))"),
    ("seven", "λf x. f (f (f (f (f (f (f x))))))"),
    ("eight", "λf x. f (f (f (f (f (f (f (f x)))))))"),
    ("nine", "λf x. f (f (f (f (f (f (f (f (f x))))))))"),
    ("ten", "λf x. f (f (f (f (f (f (f (f (f (f x)))))))))"),
    ("add", "λm n f x. m f (n f x)"),
    ("mul", "λm n f. m (n f)"),
    ("pow", "λb e. e b"),
    ("pred", "λn f x. n (λg h. h (g f)) (λu. x) (λu. u)"),
    ("iszero", "λn. n (λx. false) true"),
    ("Y", "λf. (λx. f (x x)) (λx. f (x x))"),
];
