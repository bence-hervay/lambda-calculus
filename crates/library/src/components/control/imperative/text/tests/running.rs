use super::*;

#[test]
fn a_program_starts_on_the_values_named_and_zero_elsewhere() {
    let program = parse::<Binary>(include_str!("../../programs/factorial.imp")).unwrap();
    let start = program.start([("n", Natural::from(5_u64))]).unwrap();
    assert_eq!(start.values(), [Natural::from(5_u64).into(), Natural::zero().into()]);
    assert_eq!(
        program.start([("m", Natural::zero())]),
        Err(InputError::NoSuchVariable("m".to_owned()))
    );
    assert_eq!(
        program.start([("n", Natural::zero()), ("n", Natural::zero())]),
        Err(InputError::Twice("n".to_owned()))
    );
    let end = interpret(program.program(), &start, StepLimit::DEFAULT).unwrap();
    assert_eq!(end.store.values()[1].number(), Some(&Natural::from(120_u64)));
}

#[test]
fn every_program_runs_as_a_term_to_the_store_it_runs_to_natively() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let inputs: [(&str, &[(&str, u64)]); 7] = [
        ("factorial", &[("n", 6)]),
        ("greatest_common_divisor", &[("a", 84), ("b", 36)]),
        ("collatz_steps", &[("n", 7)]),
        ("collatz_steps_by_division", &[("n", 7)]),
        ("sum_of_squares", &[("n", 5)]),
        ("primes_below", &[("n", 20)]),
        ("sieve", &[("n", 30)]),
    ];
    let texts = [
        include_str!("../../programs/factorial.imp"),
        include_str!("../../programs/greatest_common_divisor.imp"),
        include_str!("../../programs/collatz_steps.imp"),
        include_str!("../../programs/collatz_steps_by_division.imp"),
        include_str!("../../programs/sum_of_squares.imp"),
        include_str!("../../programs/primes_below.imp"),
        include_str!("../../programs/sieve.imp"),
    ];
    for ((name, inputs), text) in inputs.into_iter().zip(texts) {
        let program = parse::<Binary>(text).unwrap();
        let values = inputs.iter().map(|&(name, value)| (name, Natural::from(value)));
        let start = program.start(values).unwrap();
        let native = interpret(program.program(), &start, StepLimit::DEFAULT).unwrap();
        let run = execute(program.program(), &mut library, &start, Fuel::DEFAULT).unwrap();
        assert_eq!(run.store, native.store, "{name}");
        assert!(run.metrics.beta_steps > 0);
    }
}

#[test]
fn a_run_as_a_term_fails_without_its_components_or_its_fuel() {
    let program = parse::<Binary>(include_str!("../../programs/factorial.imp")).unwrap();
    let start = program.start([("n", Natural::from(5_u64))]).unwrap();
    let mut empty = Library::new();
    let error = execute(program.program(), &mut empty, &start, Fuel::DEFAULT).unwrap_err();
    assert!(matches!(error, ExecuteError::Load(_)), "{error}");
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let fuel = Fuel::steps(100);
    let error = execute(program.program(), &mut library, &start, fuel).unwrap_err();
    assert!(matches!(error, ExecuteError::Run(NormalizeError::OutOfFuel(_))), "{error}");
}

#[test]
fn an_array_is_given_to_a_program_by_name_and_starts_empty_otherwise() {
    let program = parse::<Binary>(include_str!("../../programs/sieve.imp")).unwrap();
    let start = program.start([("n", SlotValue::Number(Natural::from(9_u64)))]).unwrap();
    assert_eq!(start.values()[4], SlotValue::Array(ArrayValue::new()));
    let given = ArrayValue::from_elements([Natural::from(1_u64)]);
    let start = program.start([("composite", SlotValue::Array(given.clone()))]).unwrap();
    assert_eq!(start.values()[4], SlotValue::Array(given.clone()));
    assert_eq!(
        program.start([("composite", SlotValue::Number(Natural::zero()))]),
        Err(InputError::WrongKind {
            name: "composite".to_owned(),
            holds: Kind::Array,
            given: Kind::Number
        })
    );
    let error = program.start([("n", SlotValue::Array(given))]).unwrap_err();
    assert_eq!(error.to_string(), "`n` holds a number, and is given an array");
}

#[test]
fn an_array_is_read_as_a_program_writes_one() {
    let array =
        |values: &[u64]| ArrayValue::from_elements(values.iter().map(|&v| Natural::from(v)));
    assert_eq!(parse_array::<Binary>("[3, 1, 2]"), Ok(array(&[3, 1, 2])));
    assert_eq!(parse_array::<Binary>(" [ 3,1 ,2 ] "), Ok(array(&[3, 1, 2])));
    assert_eq!(parse_array::<Binary>("[]"), Ok(array(&[])));
    assert_eq!(parse_array::<Binary>("[ ]"), Ok(array(&[])));
    for text in ["", "3", "[3", "3]", "[3,]", "[,]", "[-1]", "[a]", "[[1]]"] {
        let error = parse_array::<Binary>(text).unwrap_err();
        assert_eq!(error, NotAnArray { numbers: "natural numbers", given: text.to_owned() });
    }
    assert_eq!(
        parse_array::<Signed>("[1, -2]").map(|array| print_array::<Signed>(&array)),
        Ok("[1, -2]".to_owned())
    );
    assert_eq!(parse_array::<Signed>("[x]").unwrap_err().numbers, "whole numbers");
    assert_eq!(
        NotAnArray { numbers: "natural numbers", given: "3".to_owned() }.to_string(),
        "\"3\" is not an array of natural numbers: they stand in brackets, separated by \
         commas, as in [3, 1, 2]"
    );
    // An array is written as long as it is, its zeros included.
    let mut sparse = array(&[]);
    sparse.set(Natural::from(3_u64), Natural::from(5_u64));
    assert_eq!(print_array::<Binary>(&sparse), "[0, 0, 0, 5]");
    let mut text = String::new();
    write_array::<Binary>(&array(&[7]), &mut text).unwrap();
    assert_eq!(text, "[7]");
}

#[test]
fn a_value_is_read_as_a_program_writes_a_number() {
    assert_eq!(parse_value::<Binary>("120"), Ok(Natural::from(120_u64)));
    assert_eq!(parse_value::<Signed>("-120"), Ok(Integer::from(-120)));
    assert_eq!(parse_value::<Signed>("-0"), Ok(Integer::from(0)));
    for text in ["", "-", "1a", " 1", "+1", "--1"] {
        let error = parse_value::<Signed>(text).unwrap_err();
        assert_eq!((error.expected, error.given.as_str()), ("whole number", text));
    }
    let error = parse_value::<Binary>("-1").unwrap_err();
    assert_eq!((error.expected, error.given.as_str()), ("natural number", "-1"));
    for text in ["0", "120", "-120", "123456789012345678901234567890"] {
        let value = parse_value::<Signed>(text).unwrap();
        assert_eq!(print_value::<Signed>(&value), text);
    }
    assert_eq!(print_value::<Signed>(&Integer::from(0)), "0");
    assert_eq!(print_value::<Binary>(&Natural::from(7_u64)), "7");
}

#[test]
fn names_are_names_once_each_and_one_for_every_variable() {
    let names = |names: &[&str]| Names::new(names.iter().map(|&name| name.to_owned()).collect());
    assert!(names(&["a", "_b", "c3", "δ"]).is_ok());
    assert_eq!(names(&[""]), Err(NameError::NotAName(String::new())));
    assert_eq!(names(&["3a"]), Err(NameError::NotAName("3a".to_owned())));
    assert_eq!(names(&["a-b"]), Err(NameError::NotAName("a-b".to_owned())));
    assert_eq!(names(&["while"]), Err(NameError::Keyword("while".to_owned())));
    assert_eq!(names(&["a", "b", "a"]), Err(NameError::Twice("a".to_owned())));
    let program = programs::factorial::<Binary>();
    assert_eq!(
        NamedProgram::new(program.clone(), Names::numbered(3)),
        Err(WrongNumberOfNames { names: 3, variables: 2 })
    );
    let numbered = NamedProgram::numbered(program);
    assert_eq!(numbered.names().iter().collect::<Vec<_>>(), ["v0", "v1"]);
    assert_eq!(numbered.names().name(variable(1)), Some("v1"));
    assert_eq!(numbered.names().name(variable(2)), None);
    for error in [
        NameError::NotAName("3a".to_owned()).to_string(),
        WrongNumberOfNames { names: 3, variables: 2 }.to_string(),
        InputError::Twice("n".to_owned()).to_string(),
    ] {
        assert!(!error.is_empty());
    }
}
