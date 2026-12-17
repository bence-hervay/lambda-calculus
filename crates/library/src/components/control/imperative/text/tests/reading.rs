use super::*;

#[test]
fn a_program_reads_as_the_program_it_spells() {
    let source = "variables x, y\n\
                  x := 1 + 2 * y - 3   # the products first\n\
                  if x < y and not odd(x) or y = 0 { y := halve(x) } else { y := double(x) }\n\
                  while 0 < x { x := x - 1; y := y % 2 }\n";
    let (x, y) = (0, 1);
    let test = Test::or(
        Test::and(Test::less(read(x), read(y)), Test::Not(Box::new(Test::odd(read(x))))),
        Test::equal(read(y), number(0)),
    );
    let expected = Command::sequence([
        Command::assign(variable(x), number(1) + number(2) * read(y) - number(3)),
        Command::if_else(
            test,
            Command::assign(variable(y), read(x).halve()),
            Command::assign(variable(y), read(x).double()),
        ),
        Command::while_loop(
            Test::less(number(0), read(x)),
            Command::sequence([
                Command::assign(variable(x), read(x) - number(1)),
                Command::assign(variable(y), read(y) % number(2)),
            ]),
        ),
    ]);
    let program = parse::<Binary>(source).unwrap();
    assert_eq!(program.program().body(), &expected);
    assert_eq!(program.names().iter().collect::<Vec<_>>(), ["x", "y"]);
    assert_eq!(program.program().layout(), &TupleTree::new(2));
}

#[test]
fn the_derived_tests_are_held_as_the_library_builds_them() {
    let source = "variables a, b\n\
                  if a != b and even(a) and a > b and a >= b { skip }";
    let (a, b) = (0, 1);
    let test = Test::and(
        Test::and(
            Test::and(Test::not_equal(read(a), read(b)), Test::even(read(a))),
            Test::greater(read(a), read(b)),
        ),
        Test::greater_or_equal(read(a), read(b)),
    );
    assert_eq!(body(source), Command::when(test, Command::Skip));
}

#[test]
fn operators_group_to_the_left_and_products_bind_first() {
    let source = "variables a\na := 10 - 3 - 2 / 1 % 4 + a * a";
    let expected = number(10) - number(3) - number(2) / number(1) % number(4) + read(0) * read(0);
    assert_eq!(body(source), Command::assign(variable(0), expected));
    let source = "variables a\na := 10 - (3 - 2) * (a + 1)";
    let expected = number(10) - (number(3) - number(2)) * (read(0) + number(1));
    assert_eq!(body(source), Command::assign(variable(0), expected));
}

#[test]
fn not_binds_before_and_and_and_before_or() {
    let source = "variables a\nif not a = 0 or a = 1 and a = 2 { }";
    let test = Test::or(
        Test::Not(Box::new(Test::equal(read(0), number(0)))),
        Test::and(Test::equal(read(0), number(1)), Test::equal(read(0), number(2))),
    );
    assert_eq!(body(source), Command::when(test, Command::Skip));
    let source = "variables a\nif not (a = 0 or a = 1) and (a = 2) { }";
    let test = Test::and(
        Test::Not(Box::new(Test::or(
            Test::equal(read(0), number(0)),
            Test::equal(read(0), number(1)),
        ))),
        Test::equal(read(0), number(2)),
    );
    assert_eq!(body(source), Command::when(test, Command::Skip));
}

#[test]
fn a_parenthesis_opens_a_test_only_if_it_holds_one() {
    // `(a + 1)` is an expression and `(a < 1)` a test, at the same
    // place.
    let compared = "variables a\nif (a + 1) * 2 < 3 { }";
    let test = Test::less((read(0) + number(1)) * number(2), number(3));
    assert_eq!(body(compared), Command::when(test, Command::Skip));
    let grouped = "variables a\nif ((a < 1)) { }";
    let test = Test::less(read(0), number(1));
    assert_eq!(body(grouped), Command::when(test, Command::Skip));
    let nested = "variables a\nif ((a) < (1)) or (odd((a))) { }";
    let test = Test::or(Test::less(read(0), number(1)), Test::odd(read(0)));
    assert_eq!(body(nested), Command::when(test, Command::Skip));
}

#[test]
fn the_symbols_of_mathematics_stand_for_their_ascii_forms() {
    let unicode = "variables a\nif a ≠ 1 and a ≤ 2 and a ≥ 3 { a := a − 1 · 2 × 3 }";
    let ascii = "variables a\nif a != 1 and a <= 2 and a >= 3 { a := a - 1 * 2 * 3 }";
    assert_eq!(body(unicode), body(ascii));
}

#[test]
fn semicolons_comments_and_line_breaks_only_separate() {
    let spaced = "# a program\nvariables a, b;\na := 1; b := 2;  # two\n# and done\n";
    let dense = "variables a,b a:=1 b:=2";
    assert_eq!(body(spaced), body(dense));
    assert_eq!(
        body(dense),
        Command::sequence([
            Command::assign(variable(0), number(1)),
            Command::assign(variable(1), number(2)),
        ])
    );
}

#[test]
fn braces_of_one_command_are_that_command_and_of_none_skip() {
    let source = "variables a\nwhile a < 1 { { a := 1 } }\nif a = 0 {} else {}\n{}";
    let expected = Command::sequence([
        Command::while_loop(
            Test::less(read(0), number(1)),
            Command::assign(variable(0), number(1)),
        ),
        Command::when(Test::equal(read(0), number(0)), Command::Skip),
        Command::Skip,
    ]);
    assert_eq!(body(source), expected);
    let source = "variables a\n{ a := 1; a := 2 } a := 3";
    let expected = Command::sequence([
        Command::sequence([
            Command::assign(variable(0), number(1)),
            Command::assign(variable(0), number(2)),
        ]),
        Command::assign(variable(0), number(3)),
    ]);
    assert_eq!(body(source), expected);
}

#[test]
fn else_if_nests_a_conditional_in_the_otherwise() {
    let source = "variables a\nif a = 0 { a := 1 } else if a = 1 { a := 2 } else { a := 3 }";
    let expected = Command::if_else(
        Test::equal(read(0), number(0)),
        Command::assign(variable(0), number(1)),
        Command::if_else(
            Test::equal(read(0), number(1)),
            Command::assign(variable(0), number(2)),
            Command::assign(variable(0), number(3)),
        ),
    );
    assert_eq!(body(source), expected);
}

#[test]
fn leave_names_a_block_counting_outward_from_zero() {
    let source = "block { block { leave; leave 0; leave 1 } }";
    let leaves = Command::sequence([
        Command::leave(BlockIndex::INNERMOST),
        Command::leave(BlockIndex::INNERMOST),
        Command::leave(BlockIndex::new(1)),
    ]);
    assert_eq!(body(source), Command::block(Command::block(leaves)));
}

#[test]
fn arrays_are_declared_beside_the_variables_and_indexed_in_brackets() {
    let source = "variables n\narrays a, b\nvariables m\na[n] := b[a[1]] + m; m := a[0]";
    let program = parse::<Binary>(source).unwrap();
    let kinds = [Kind::Number, Kind::Array, Kind::Array, Kind::Number];
    assert_eq!(program.program().kinds(), kinds);
    let element = |array, index| Expression::element(variable(array), index);
    let expected = Command::sequence([
        Command::assign_element(variable(1), read(0), element(2, element(1, number(1))) + read(3)),
        Command::assign(variable(3), element(1, number(0))),
    ]);
    assert_eq!(program.program().body(), &expected);
    // The declarations are written a line for every run of one kind.
    assert_eq!(
        print(&program),
        "variables n\narrays a, b\nvariables m\n\na[n] := b[a[1]] + m\nm := a[0]\n"
    );
    // A program of arrays alone, and an element in a test.
    let program = parse::<Binary>("arrays a; if a[0] < a[1] { a[0] := a[1] }").unwrap();
    assert_eq!(program.program().kinds(), [Kind::Array]);
}

#[test]
fn a_program_may_have_no_variables_and_no_commands() {
    for source in ["", "  # nothing\n", "skip", "variables a"] {
        let program = parse::<Binary>(source).unwrap();
        assert_eq!(program.program().body(), &Command::Skip, "{source:?}");
    }
    assert_eq!(parse::<Binary>("").unwrap().names().len(), 0);
    let program = parse::<Binary>("").unwrap();
    let start = program.start::<Natural>([]).unwrap();
    assert_eq!(interpret(program.program(), &start, StepLimit::DEFAULT).unwrap().store, start);
}

#[test]
fn negative_numbers_are_integers() {
    let source = "variables a\na := -3 - -4 * a";
    let program = parse::<Signed>(source).unwrap();
    let minus = |value: i64| Expression::<Signed>::Constant(Integer::from(value));
    let expected = minus(-3) - minus(-4) * Expression::read(variable(0));
    assert_eq!(program.program().body(), &Command::assign(variable(0), expected));
    assert_eq!(failure(source), (ParseErrorKind::NegativeNatural, "-3"));
    assert_eq!(failure("variables a\na := - 7"), (ParseErrorKind::NegativeNatural, "- 7"));
}

#[test]
fn a_number_may_have_the_most_digits_and_no_more() {
    let longest = "9".repeat(MAXIMUM_DIGITS);
    let program = parse::<Binary>(&format!("variables a\na := {longest}")).unwrap();
    let value: Natural = longest.parse().unwrap();
    assert_eq!(program.program().body(), &Command::assign(variable(0), Expression::natural(value)));
    let source = format!("variables a\na := 1{longest}");
    let error = parse::<Binary>(&source).unwrap_err();
    let kind =
        ParseErrorKind::NumberTooLong { digits: MAXIMUM_DIGITS + 1, maximum: MAXIMUM_DIGITS };
    assert_eq!(error, ParseError::new(kind, Span::new(17, 17 + 1001)));
}
