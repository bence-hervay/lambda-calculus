use super::*;

/// The texts of the programs, beside the group, and the programs the
/// library builds.
fn programs<N: Arithmetic>() -> [(&'static str, Program<N, TupleTree>); 7] {
    [
        (include_str!("../../programs/factorial.imp"), programs::factorial()),
        (
            include_str!("../../programs/greatest_common_divisor.imp"),
            programs::greatest_common_divisor(),
        ),
        (include_str!("../../programs/collatz_steps.imp"), programs::collatz_steps()),
        (
            include_str!("../../programs/collatz_steps_by_division.imp"),
            programs::collatz_steps_by_division(),
        ),
        (include_str!("../../programs/sum_of_squares.imp"), programs::sum_of_squares()),
        (include_str!("../../programs/primes_below.imp"), programs::primes_below()),
        (include_str!("../../programs/sieve.imp"), programs::sieve()),
    ]
}

/// The text without the comment at its head.
fn uncommented(text: &str) -> &str {
    let mut rest = text;
    while rest.starts_with('#') {
        rest = rest.split_once('\n').map_or("", |(_, rest)| rest);
    }
    rest
}

fn texts_are_the_programs<N: Arithmetic>() {
    for (text, built) in programs::<N>() {
        let read = parse::<N>(text).unwrap();
        assert_eq!(read.program(), &built, "{text}");
        let named = NamedProgram::new(built, read.names().clone()).unwrap();
        assert_eq!(print(&named), uncommented(text));
    }
}

#[test]
fn the_texts_of_the_programs_are_the_programs_the_library_builds() {
    texts_are_the_programs::<Binary>();
    texts_are_the_programs::<Signed>();
}

#[test]
fn a_program_is_written_a_command_a_line_with_only_the_needed_parentheses() {
    let source = "variables x, y\n\
                  if not (x = 0 or y = 1) and not odd(x) { x := (x - (y - 1)) * (2 * y) }\n\
                  else if (x < 1 and y < 1) or 0 < x { block { leave } } else { y := halve(x + 1) }";
    let printed = print(&parse::<Binary>(source).unwrap());
    assert_eq!(
        printed,
        "variables x, y\n\
         \n\
         if not (x = 0 or y = 1) and even(x) {\n    x := (x - (y - 1)) * (2 * y)\n} \
         else if x < 1 and y < 1 or 0 < x {\n    block {\n        leave\n    }\n} \
         else {\n    y := halve(x + 1)\n}\n"
    );
}

#[test]
fn sequences_of_fewer_than_two_commands_read_back_as_what_they_mean() {
    let assign = Command::<Binary>::assign(variable(0), number(1));
    let nested = Command::sequence([
        Command::sequence([assign.clone(), assign.clone()]),
        Command::Skip,
        Command::sequence([]),
        Command::sequence([assign.clone()]),
    ]);
    let program = NamedProgram::numbered(Program::new(TupleTree::new(1), nested).unwrap());
    let printed = print(&program);
    assert_eq!(
        printed,
        "variables v0\n\n{\n    v0 := 1\n    v0 := 1\n}\nskip\n{}\n{\n    v0 := 1\n}\n"
    );
    let expected = Command::sequence([
        Command::sequence([assign.clone(), assign.clone()]),
        Command::Skip,
        Command::Skip,
        assign.clone(),
    ]);
    assert_eq!(parse::<Binary>(&printed).unwrap().program().body(), &expected);
    for body in [Command::<Binary>::sequence([]), Command::Skip] {
        let program = NamedProgram::numbered(Program::new(TupleTree::new(0), body).unwrap());
        assert_eq!(print(&program), "");
    }
    let lonely = Command::sequence([assign.clone()]);
    let program = NamedProgram::numbered(Program::new(TupleTree::new(1), lonely).unwrap());
    assert_eq!(print(&program), "variables v0\n\nv0 := 1\n");
}

#[test]
fn negative_constants_are_written_with_their_sign() {
    let minus = |value: i64| Expression::<Signed>::Constant(Integer::from(value));
    let body = Command::assign(variable(0), minus(-3) - minus(-4) * minus(5));
    let program = NamedProgram::numbered(Program::new(TupleTree::new(1), body).unwrap());
    assert_eq!(print(&program), "variables v0\n\nv0 := -3 - -4 * 5\n");
    assert_eq!(parse::<Signed>(&print(&program)).unwrap(), program);
}

#[test]
fn writing_onto_a_writer_and_displaying_agree_with_print() {
    let program = parse::<Binary>(include_str!("../../programs/primes_below.imp")).unwrap();
    let mut written = String::new();
    write(&program, &mut written).unwrap();
    assert_eq!(written, print(&program));
    assert_eq!(program.to_string(), print(&program));
}

/// The positions of the variables of `kinds` that hold `kind`.
fn positions(kinds: &[Kind], kind: Kind) -> Vec<usize> {
    (0..kinds.len()).filter(|&position| kinds[position] == kind).collect()
}

/// Any expression over variables of `kinds`, of which the first holds a
/// number, `depth` deep at most.
fn expressions<N: Arithmetic>(
    kinds: &[Kind],
    constants: BoxedStrategy<N::Value>,
) -> BoxedStrategy<Expression<N>> {
    let numbers = positions(kinds, Kind::Number);
    let arrays = positions(kinds, Kind::Array);
    let leaf = prop_oneof![
        constants.prop_map(Expression::Constant),
        prop::sample::select(numbers)
            .prop_map(|position| Expression::read(Variable::new(position))),
    ];
    leaf.prop_recursive(5, 32, 2, move |inner| {
        let operations = prop_oneof![
            (0..5_usize, inner.clone(), inner.clone()).prop_map(|(operator, left, right)| {
                match operator {
                    0 => left + right,
                    1 => left - right,
                    2 => left * right,
                    3 => left / right,
                    _ => left % right,
                }
            }),
            (any::<bool>(), inner.clone()).prop_map(|(halve, operand)| {
                if halve { operand.halve() } else { operand.double() }
            }),
        ];
        if arrays.is_empty() {
            return operations.boxed();
        }
        let elements = (prop::sample::select(arrays.clone()), inner)
            .prop_map(|(array, index)| Expression::element(Variable::new(array), index));
        prop_oneof![operations, elements].boxed()
    })
    .boxed()
}

fn tests<N: Arithmetic>(expressions: BoxedStrategy<Expression<N>>) -> BoxedStrategy<Test<N>> {
    let leaf = prop_oneof![
        (0..3_usize, expressions.clone(), expressions.clone()).prop_map(
            |(relation, left, right)| match relation {
                0 => Test::equal(left, right),
                1 => Test::less(left, right),
                _ => Test::less_or_equal(left, right),
            }
        ),
        expressions.prop_map(Test::odd),
    ];
    leaf.prop_recursive(4, 16, 2, |inner| {
        prop_oneof![
            inner.clone().prop_map(|test| Test::Not(Box::new(test))),
            (inner.clone(), inner.clone()).prop_map(|(first, second)| Test::and(first, second)),
            (inner.clone(), inner).prop_map(|(first, second)| Test::or(first, second)),
        ]
    })
    .boxed()
}

fn commands<N: Arithmetic>(
    kinds: &[Kind],
    expressions: BoxedStrategy<Expression<N>>,
    tests: BoxedStrategy<Test<N>>,
) -> BoxedStrategy<Command<N>> {
    let assignments = (prop::sample::select(positions(kinds, Kind::Number)), expressions.clone())
        .prop_map(|(position, value)| Command::assign(Variable::new(position), value));
    let arrays = positions(kinds, Kind::Array);
    let assignments = if arrays.is_empty() {
        assignments.boxed()
    } else {
        let writes = (prop::sample::select(arrays), expressions.clone(), expressions).prop_map(
            |(array, index, value)| Command::assign_element(Variable::new(array), index, value),
        );
        prop_oneof![assignments, writes].boxed()
    };
    let leaf = prop_oneof![
        Just(Command::Skip),
        assignments,
        (0..3_u32).prop_map(|block| Command::leave(BlockIndex::new(block))),
    ];
    leaf.prop_recursive(4, 24, 4, move |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 2..4).prop_map(Command::sequence),
            (tests.clone(), inner.clone(), inner.clone())
                .prop_map(|(test, then, otherwise)| Command::if_else(test, then, otherwise)),
            (tests.clone(), inner.clone()).prop_map(|(test, body)| Command::while_loop(test, body)),
            inner.prop_map(Command::block),
        ]
    })
    .boxed()
}

/// `command` with every leave of a block it is not in made `skip`.
fn leaving_only_blocks_around<N: Arithmetic>(command: Command<N>, blocks: u32) -> Command<N> {
    let within =
        |command: Box<Command<N>>, blocks| Box::new(leaving_only_blocks_around(*command, blocks));
    match command {
        Command::Leave(block) if block.get() >= blocks => Command::Skip,
        Command::Sequence(commands) => Command::Sequence(
            commands
                .into_iter()
                .map(|command| leaving_only_blocks_around(command, blocks))
                .collect(),
        ),
        Command::If(test, then, otherwise) => {
            Command::If(test, within(then, blocks), within(otherwise, blocks))
        }
        Command::While(test, body) => Command::While(test, within(body, blocks)),
        Command::Block(body) => Command::Block(within(body, blocks + 1)),
        command @ (Command::Skip
        | Command::Assign(..)
        | Command::AssignElement(..)
        | Command::Leave(_)) => command,
    }
}

fn named_programs<N: Arithmetic>(
    constants: fn() -> BoxedStrategy<N::Value>,
) -> impl Strategy<Value = NamedProgram<N>> {
    let names = prop::sample::subsequence(vec!["a", "b2", "_c", "élan", "x_y", "Z"], 1..=6);
    let declared = names.prop_flat_map(|names| {
        // The first variable holds a number, and any other may hold an
        // array.
        let arrays = prop::collection::vec(any::<bool>(), names.len() - 1);
        (Just(names), arrays)
    });
    declared.prop_flat_map(move |(names, arrays)| {
        let kinds: Vec<Kind> = std::iter::once(Kind::Number)
            .chain(arrays.iter().map(|&array| if array { Kind::Array } else { Kind::Number }))
            .collect();
        let variables = names.len();
        let expressions = expressions::<N>(&kinds, constants());
        let tests = tests(expressions.clone());
        let arrays: Vec<Variable> =
            positions(&kinds, Kind::Array).into_iter().map(Variable::new).collect();
        commands(&kinds, expressions, tests).prop_map(move |body| {
            let body = leaving_only_blocks_around(body, 0);
            let layout = TupleTree::new(variables);
            let program = Program::with_arrays(layout, arrays.clone(), body).unwrap();
            let names = Names::new(names.iter().map(|&name| name.to_owned()).collect());
            NamedProgram::new(program, names.unwrap()).unwrap()
        })
    })
}

/// Words to make texts of, most of them the language's.
const WORDS: [&str; 37] = [
    "variables",
    "arrays",
    "[",
    "]",
    "a",
    "b",
    ",",
    ":=",
    "1",
    "-",
    "+",
    "*",
    "/",
    "%",
    "(",
    ")",
    "{",
    "}",
    "if",
    "else",
    "while",
    "block",
    "leave",
    "skip",
    "not",
    "and",
    "or",
    "odd",
    "even",
    "<",
    "=",
    "!=",
    ">=",
    ";",
    "\n",
    "# x\n",
    "halve",
];

fn naturals() -> BoxedStrategy<Natural> {
    prop_oneof![0..20_u64, any::<u64>()].prop_map(Natural::from).boxed()
}

fn integers() -> BoxedStrategy<Integer> {
    prop_oneof![-20..20_i64, any::<i64>()].prop_map(Integer::from).boxed()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn a_printed_program_reads_back_as_itself(program in named_programs::<Binary>(naturals)) {
        let printed = print(&program);
        let read = parse::<Binary>(&printed);
        prop_assert_eq!(read.as_ref(), Ok(&program), "{}", printed);
    }

    #[test]
    fn any_string_of_words_is_a_program_or_an_error_in_it(
        words in prop::collection::vec(prop::sample::select(WORDS.to_vec()), 0..40),
    ) {
        let source = words.join(" ");
        match parse::<Signed>(&source) {
            Ok(program) => {
                let (checked, body) = (program.program(), program.program().body().clone());
                let arrays = checked.arrays();
                prop_assert!(Program::with_arrays(*checked.layout(), arrays, body).is_ok());
                let printed = print(&program);
                let again = parse::<Signed>(&printed).unwrap();
                prop_assert_eq!(print(&again), printed);
            }
            Err(error) => {
                prop_assert!(error.span.end as usize <= source.len());
                prop_assert!(error.span.start <= error.span.end);
                prop_assert!(!error.render(&source).is_empty());
            }
        }
    }

    #[test]
    fn a_printed_integer_program_reads_back_as_itself(program in named_programs::<Signed>(integers)) {
        let printed = print(&program);
        let read = parse::<Signed>(&printed);
        prop_assert_eq!(read.as_ref(), Ok(&program), "{}", printed);
    }
}
