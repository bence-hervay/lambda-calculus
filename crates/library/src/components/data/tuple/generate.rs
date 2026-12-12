//! Writing the definitions of tuples of a given number of fields.

use std::fmt::Write as _;

/// The name of the constructor of tuples of `fields` fields: `tuple3`.
#[must_use]
pub fn constructor_name(fields: usize) -> String {
    format!("tuple{fields}")
}

/// The name of the component that reads the field at `position`:
/// `tuple3_get_0`.
#[must_use]
pub fn getter_name(fields: usize, position: usize) -> String {
    format!("tuple{fields}_get_{position}")
}

/// The name of the component that replaces the field at `position`:
/// `tuple3_set_0`.
#[must_use]
pub fn setter_name(fields: usize, position: usize) -> String {
    format!("tuple{fields}_set_{position}")
}

/// The name of the component that applies a function to every field:
/// `tuple3_map`.
#[must_use]
pub fn map_name(fields: usize) -> String {
    format!("tuple{fields}_map")
}

/// The definitions of the tuples of `fields` fields, as the text of a
/// [definition file](crate::library::file).
///
/// For three fields:
///
/// ```
/// use lambda_library::components::data::tuple::definitions;
///
/// assert_eq!(
///     definitions(3),
///     "\
/// -- Tuples of 3 field(s). Generated: do not edit, change the generator.
///
/// tuple3 = λx0 x1 x2 s. s x0 x1 x2
///
/// tuple3_get_0 = λt. t (λx0 x1 x2. x0)
/// tuple3_get_1 = λt. t (λx0 x1 x2. x1)
/// tuple3_get_2 = λt. t (λx0 x1 x2. x2)
///
/// tuple3_set_0 = λv t. t (λx0 x1 x2. tuple3 v x1 x2)
/// tuple3_set_1 = λv t. t (λx0 x1 x2. tuple3 x0 v x2)
/// tuple3_set_2 = λv t. t (λx0 x1 x2. tuple3 x0 x1 v)
///
/// tuple3_map = λf t. t (λx0 x1 x2. tuple3 (f x0) (f x1) (f x2))
/// "
/// );
/// ```
///
/// A setter and the map hand the new fields to the constructor instead of
/// writing the tuple out under its binder: the result is then built once,
/// whoever reads it and however often.
///
/// The text has `2 × fields + 2` definitions of about `5 × fields`
/// characters each, so it grows with the square of the number of fields;
/// [`Tuples`](super::Tuples) accepts up to
/// [`MAXIMUM_FIELDS`](super::Tuples::MAXIMUM_FIELDS).
#[must_use]
pub fn definitions(fields: usize) -> String {
    let field = |position: usize| format!("x{position}");
    // What follows a handler's `λ`: nothing at all if there are no fields.
    let taking = |body: &str| {
        if fields == 0 {
            body.to_owned()
        } else {
            let binders: Vec<String> = (0..fields).map(field).collect();
            format!("(λ{}. {body})", binders.join(" "))
        }
    };
    // The constructor applied to the fields, with `replaced` in place of
    // each.
    let rebuilt = |replaced: &dyn Fn(usize) -> String| {
        let mut application = constructor_name(fields);
        for position in 0..fields {
            application.push(' ');
            application.push_str(&replaced(position));
        }
        application
    };

    let mut text = String::new();
    // Writing to a string cannot fail.
    let _ = writeln!(
        text,
        "-- Tuples of {fields} field(s). Generated: do not edit, change the generator.\n"
    );
    let all_fields: String = (0..fields).map(|position| format!("{} ", field(position))).collect();
    let applied: String = (0..fields).map(|position| format!(" {}", field(position))).collect();
    let _ = writeln!(text, "{} = λ{all_fields}s. s{applied}", constructor_name(fields));
    if fields > 0 {
        text.push('\n');
    }
    for position in 0..fields {
        let _ = writeln!(
            text,
            "{} = λt. t {}",
            getter_name(fields, position),
            taking(&field(position))
        );
    }
    if fields > 0 {
        text.push('\n');
    }
    for position in 0..fields {
        let with_value =
            rebuilt(&|other| if other == position { "v".to_owned() } else { field(other) });
        let _ =
            writeln!(text, "{} = λv t. t {}", setter_name(fields, position), taking(&with_value));
    }
    let mapped = rebuilt(&|position| format!("(f {})", field(position)));
    let _ = writeln!(text, "\n{} = λf t. t {}", map_name(fields), taking(&mapped));
    text
}
