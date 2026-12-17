//! The nesting limit, as the parser and [`Program::new`] see it.

use super::*;

fn too_deep() -> ParseErrorKind {
    ParseErrorKind::TooDeep { maximum: MAXIMUM_NESTING }
}

/// `a := 1 + 1 + …` with `operators` additions: an assignment above
/// an expression `operators + 1` deep.
fn sum(operators: usize) -> String {
    format!("variables a\na := 1{}", " + 1".repeat(operators))
}

#[test]
fn a_program_as_deep_as_the_limit_is_read_and_one_deeper_is_not() {
    let deepest = MAXIMUM_NESTING - 2;
    let program = parse::<Binary>(&sum(deepest)).unwrap();
    // The same body is a program when built, one level deeper is not.
    let body = program.program().body().clone();
    assert!(Program::new(TupleTree::new(1), body.clone()).is_ok());
    let source = sum(deepest + 1);
    let (kind, text) = failure(&source);
    assert_eq!((kind, text), (too_deep(), ":="));
    let Command::Assign(_, expression) = body else { panic!("an assignment") };
    let deeper = Command::assign(variable(0), expression + number(1));
    assert_eq!(
        Program::new(TupleTree::new(1), deeper),
        Err(ProgramError::TooDeep { depth: MAXIMUM_NESTING + 1, maximum: MAXIMUM_NESTING })
    );
    // A chain far too long stops at the operator that goes too deep.
    let source = sum(10 * MAXIMUM_NESTING);
    let refused = error(&source);
    assert_eq!(refused.kind, too_deep());
    assert_eq!(refused.span.text(&source), "+");
    let operators_before = source[..refused.span.start as usize].matches('+').count();
    assert_eq!(operators_before, MAXIMUM_NESTING - 1);
}

#[test]
fn brackets_and_nots_are_bounded_even_where_the_program_is_not_deep() {
    let parenthesised =
        |depth: usize| format!("variables a\na := {}a{}", "(".repeat(depth), ")".repeat(depth));
    let program = parse::<Binary>(&parenthesised(MAXIMUM_NESTING)).unwrap();
    assert_eq!(program.program().body(), &Command::assign(variable(0), read(0)));
    let source = parenthesised(MAXIMUM_NESTING + 1);
    let refused = error(&source);
    assert_eq!(refused.kind, too_deep());
    assert_eq!(refused.span.start as usize, "variables a\na := ".len() + MAXIMUM_NESTING);
    let braces = |depth: usize| format!("{}skip{}", "{".repeat(depth), "}".repeat(depth));
    assert_eq!(body(&braces(MAXIMUM_NESTING)), Command::Skip);
    assert_eq!(failure(&braces(MAXIMUM_NESTING + 1)), (too_deep(), "{"));
    let tests = |depth: usize| {
        format!("variables a\nif {}a = 0) {{}}", "(".repeat(depth)).replacen(
            ')',
            &")".repeat(depth),
            1,
        )
    };
    assert!(parse::<Binary>(&tests(MAXIMUM_NESTING)).is_ok());
    assert_eq!(failure(&tests(MAXIMUM_NESTING + 1)).0, too_deep());
    // A million brackets are refused, not overflowed.
    let source = parenthesised(1_000_000);
    assert_eq!(error(&source).kind, too_deep());
    let nots = |count: usize| format!("variables a\nif {}a = 0 {{}}", "not ".repeat(count));
    let source = nots(MAXIMUM_NESTING - 3);
    assert!(parse::<Binary>(&source).is_ok());
    // The `if` above the `not`s is one level too deep.
    assert_eq!(failure(&nots(MAXIMUM_NESTING - 2)), (too_deep(), "if"));
    // The parser stops at a `not`, before it builds what it would refuse.
    assert_eq!(failure(&nots(1_000_000)), (too_deep(), "not"));
}

#[test]
fn a_long_chain_of_else_ifs_is_bounded() {
    let chain = |count: usize| {
        let mut source = String::from("variables a\nif a = 0 { }");
        for _ in 0..count {
            source.push_str(" else if a = 0 { }");
        }
        source
    };
    let longest = MAXIMUM_NESTING - 3;
    assert!(parse::<Binary>(&chain(longest)).is_ok());
    assert_eq!(failure(&chain(longest + 1)).0, too_deep());
    assert_eq!(failure(&chain(1_000_000)).0, too_deep());
}

#[test]
fn the_deepest_programs_of_every_kind_survive_the_round_trip() {
    // Blocks in blocks, each a sequence, to the limit.
    let mut command = Command::<Binary>::leave(BlockIndex::new(0));
    let mut depth = 1;
    while depth + 2 <= MAXIMUM_NESTING {
        command = Command::block(Command::sequence([command, Command::Skip]));
        depth += 2;
    }
    let program = NamedProgram::numbered(Program::new(TupleTree::new(0), command).unwrap());
    assert_eq!(parse::<Binary>(&print(&program)).unwrap(), program);
    // Negations, parenthesised conjunctions and products to the limit.
    let mut test = Test::<Binary>::equal(read(0), number(0));
    let mut depth = 3;
    while depth + 2 <= MAXIMUM_NESTING {
        test = Test::Not(Box::new(Test::and(test, Test::odd(read(0)))));
        depth += 2;
    }
    let program = Program::new(TupleTree::new(1), Command::when(test, Command::Skip)).unwrap();
    let program = NamedProgram::numbered(program);
    assert_eq!(parse::<Binary>(&print(&program)).unwrap(), program);
    let mut expression = read(0);
    let mut depth = 2;
    while depth + 2 <= MAXIMUM_NESTING {
        expression = number(2) * (expression + number(1));
        depth += 2;
    }
    let program = Program::new(TupleTree::new(1), Command::assign(variable(0), expression));
    let program = NamedProgram::numbered(program.unwrap());
    assert_eq!(parse::<Binary>(&print(&program)).unwrap(), program);
}
