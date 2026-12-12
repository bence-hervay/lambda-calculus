use super::*;

#[test]
fn values_are_their_own_normal_forms() {
    assert_normalizes("λx. x", "λx. x");
    assert_normalizes("λx y. x", "λx y. x");
    assert_normalizes("λf x. f (f x)", "λf x. f (f x)");
}

#[test]
fn redexes_are_contracted_wherever_they_are() {
    assert_normalizes("(λx. x) (λy. y)", "λy. y");
    assert_normalizes("λz. (λx. x) z", "λz. z");
    assert_normalizes("λz. z ((λx. x) z)", "λz. z z");
    assert_normalizes("λz. (λx. λy. x) z", "λz y. z");
    assert_normalizes("(λx y z. x z (y z)) (λx y. x) (λx y. x)", "λz. z");
}

#[test]
fn an_unused_diverging_argument_is_never_evaluated() {
    assert_normalizes(&format!("(λx y. y) {OMEGA}"), "λy. y");
    assert_normalizes(&format!("(λx. λy. y) {OMEGA} {IDENTITY}"), "λx. x");
}

#[test]
fn free_variables_pass_through_unchanged() {
    assert_normalizes("p", "p");
    assert_normalizes("p q", "p q");
    assert_normalizes("(λx. x q) p", "p q");
    assert_normalizes("(λx. λy. x y p) q", "λy. q y p");
    assert_normalizes("p ((λx. x) q) (λz. (λx. x) (q z))", "p q (λz. q z)");
}

#[test]
fn variables_bound_at_different_depths_are_renumbered_correctly() {
    // The same shared argument lands under zero, one and two extra binders.
    assert_normalizes("λa. (λx. a x (λb. x) (λb c. x)) (a a)", "λa. a (a a) (λb. a a) (λb c. a a)");
    assert_normalizes(
        "λa. (λx. λb. b x (λc. c x)) (λd. a d)",
        "λa b. b (λd. a d) (λc. c (λd. a d))",
    );
}

#[test]
fn church_arithmetic_computes() {
    let add = "(λm n f x. m f (n f x))";
    let multiply = "(λm n f. m (n f))";
    let power = "(λm n. n m)";
    assert_normalizes(&format!("{add} {} {}", church(2), church(3)), &church(5));
    assert_normalizes(&format!("{multiply} {} {}", church(3), church(4)), &church(12));
    assert_normalizes(&format!("{power} {} {}", church(2), church(5)), &church(32));
    assert_normalizes(&format!("{add} {} {}", church(0), church(0)), &church(0));
}

#[test]
fn recursion_through_a_fixed_point_combinator_terminates_when_the_function_does() {
    let y = "(λf. (λx. f (x x)) (λx. f (x x)))";
    let is_zero = "(λn. n (λx. λa b. b) (λa b. a))";
    let predecessor = "(λn f x. n (λg h. h (g f)) (λu. x) (λu. u))";
    let multiply = "(λm n f. m (n f))";
    // factorial n = if n = 0 then 1 else n * factorial (n - 1)
    let factorial = format!(
        "({y} (λself n. {is_zero} n {one} ({multiply} n (self ({predecessor} n)))))",
        one = church(1)
    );
    assert_normalizes(&format!("{factorial} {}", church(4)), &church(24));
}
