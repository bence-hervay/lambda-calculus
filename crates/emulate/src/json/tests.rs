use super::*;

/// The error of reading `text` with the default limits.
fn failure(text: &str) -> JsonError {
    parse(text.as_bytes()).expect_err("not JSON the reader takes")
}

/// The offset and kind of the error of reading `text`.
fn fails_at(text: &str) -> (u64, JsonErrorKind) {
    let error = failure(text);
    (error.offset, error.kind)
}

fn read(text: &str) -> Value {
    parse(text.as_bytes()).expect("JSON")
}

fn unexpected(found: char, expected: Expected) -> JsonErrorKind {
    JsonErrorKind::Unexpected { found, expected }
}

fn end(expected: Expected) -> JsonErrorKind {
    JsonErrorKind::UnexpectedEnd { expected }
}

#[test]
fn every_kind_of_value_is_read_with_the_offset_where_it_starts() {
    let value = read(r#" {"a": [1, -2.5e3, "x", true, false, null], "b": {}} "#);
    assert_eq!(value.offset, 1);
    let object = value.as_object().expect("an object");
    assert_eq!(object.len(), 2);
    let a = object.member("a").expect("a");
    assert_eq!(a.key_offset, 2);
    assert_eq!(a.value.offset, 7);
    let elements = a.value.as_array().expect("an array");
    let kinds: Vec<Kind> = elements.iter().map(Value::kind).collect();
    assert_eq!(
        kinds,
        [Kind::Number, Kind::Number, Kind::String, Kind::Bool, Kind::Bool, Kind::Null]
    );
    let offsets: Vec<u64> = elements.iter().map(|element| element.offset).collect();
    assert_eq!(offsets, [8, 11, 19, 24, 30, 37]);
    assert_eq!(elements[1].as_number().map(Number::text), Some("-2.5e3"));
    assert_eq!(elements[2].as_str(), Some("x"));
    assert_eq!(elements[3].as_bool(), Some(true));
    assert_eq!(elements[4].as_bool(), Some(false));
    assert!(elements[5].is_null());
    assert!(object.get("b").and_then(Value::as_object).is_some_and(Object::is_empty));
    assert!(object.get("c").is_none());
}

#[test]
fn white_space_is_the_four_characters_of_json_and_no_others() {
    assert_eq!(read(" \t\n\r[ \t\n\r1 \t\n\r] \t\n\r").to_string(), "[1]");
    assert_eq!(fails_at("\u{a0}1"), (0, unexpected('\u{a0}', Expected::Value)));
    assert_eq!(fails_at("[1,\u{c}2]"), (3, unexpected('\u{c}', Expected::Value)));
}

#[test]
fn a_member_keeps_the_order_of_the_text() {
    let value = read(r#"{"z": 1, "a": 2, "m": 3}"#);
    let keys: Vec<&str> =
        value.as_object().expect("object").members().iter().map(|m| m.key.as_str()).collect();
    assert_eq!(keys, ["z", "a", "m"]);
}

#[test]
fn equal_values_are_equal_wherever_they_stand() {
    assert_eq!(read(r#"{"a":[1,{"b":null}]}"#), read(r#"  { "a" : [ 1 , { "b" : null } ] }"#));
    assert_ne!(read("[1]"), read("[1.0]"));
    assert_ne!(read(r#"{"a":1,"b":2}"#), read(r#"{"b":2,"a":1}"#));
    assert_ne!(read("[1,2]"), read("[1]"));
    assert_ne!(read(r#"{"a":1}"#), read(r#"{"b":1}"#));
}

#[test]
fn the_text_must_hold_one_value_and_nothing_after_it() {
    assert_eq!(fails_at(""), (0, end(Expected::Value)));
    assert_eq!(fails_at("   "), (3, end(Expected::Value)));
    assert_eq!(fails_at("1 2"), (2, unexpected('2', Expected::End)));
    assert_eq!(fails_at("{} {}"), (3, unexpected('{', Expected::End)));
    assert_eq!(fails_at("truex"), (4, unexpected('x', Expected::End)));
    assert_eq!(fails_at("nullé"), (4, unexpected('é', Expected::End)));
}

#[test]
fn what_json_does_not_allow_is_refused_where_it_stands() {
    assert_eq!(fails_at("[1,]"), (3, unexpected(']', Expected::Value)));
    assert_eq!(fails_at(r#"{"a":1,}"#), (7, unexpected('}', Expected::Key)));
    assert_eq!(fails_at("[1 2]"), (3, unexpected('2', Expected::CommaOrArrayEnd)));
    assert_eq!(fails_at(r#"{"a":1 "b":2}"#), (7, unexpected('"', Expected::CommaOrObjectEnd)));
    assert_eq!(fails_at(r#"{"a" 1}"#), (5, unexpected('1', Expected::Colon)));
    assert_eq!(fails_at("{a:1}"), (1, unexpected('a', Expected::Key)));
    assert_eq!(fails_at("{1:1}"), (1, unexpected('1', Expected::Key)));
    assert_eq!(fails_at("['a']"), (1, unexpected('\'', Expected::Value)));
    assert_eq!(fails_at("[NaN]"), (1, unexpected('N', Expected::Value)));
    assert_eq!(fails_at("+1"), (0, unexpected('+', Expected::Value)));
    assert_eq!(fails_at(".5"), (0, unexpected('.', Expected::Value)));
    assert_eq!(fails_at("[1] // note"), (4, unexpected('/', Expected::End)));
    assert_eq!(fails_at("[}"), (1, unexpected('}', Expected::Value)));
    assert_eq!(fails_at("{]"), (1, unexpected(']', Expected::Key)));
    assert_eq!(fails_at("[1}"), (2, unexpected('}', Expected::CommaOrArrayEnd)));
    assert_eq!(fails_at(r#"{"a":1]"#), (6, unexpected(']', Expected::CommaOrObjectEnd)));
    assert_eq!(fails_at("]"), (0, unexpected(']', Expected::Value)));
}

#[test]
fn a_text_that_ends_too_soon_says_what_must_come() {
    assert_eq!(fails_at("["), (1, end(Expected::Value)));
    assert_eq!(fails_at("[1"), (2, end(Expected::CommaOrArrayEnd)));
    assert_eq!(fails_at("[1,"), (3, end(Expected::Value)));
    assert_eq!(fails_at("{"), (1, end(Expected::Key)));
    assert_eq!(fails_at(r#"{"a""#), (4, end(Expected::Colon)));
    assert_eq!(fails_at(r#"{"a":"#), (5, end(Expected::Value)));
    assert_eq!(fails_at(r#"{"a":1"#), (6, end(Expected::CommaOrObjectEnd)));
    assert_eq!(fails_at(r#"{"a":1,"#), (7, end(Expected::Key)));
    assert_eq!(fails_at(r#""abc"#), (4, end(Expected::StringEnd)));
    assert_eq!(fails_at(r#""ab\"#), (4, end(Expected::StringEnd)));
}

#[test]
fn a_misspelt_word_is_refused_at_its_first_wrong_letter() {
    assert_eq!(fails_at("tru"), (3, end(Expected::Literal(Literal::True))));
    assert_eq!(fails_at("trUe"), (2, unexpected('U', Expected::Literal(Literal::True))));
    assert_eq!(fails_at("[fals]"), (5, unexpected(']', Expected::Literal(Literal::False))));
    assert_eq!(fails_at("nul"), (3, end(Expected::Literal(Literal::Null))));
    assert_eq!(fails_at("None"), (0, unexpected('N', Expected::Value)));
    assert_eq!(fails_at("nill"), (1, unexpected('i', Expected::Literal(Literal::Null))));
}

#[test]
fn a_number_must_follow_the_grammar_of_json() {
    assert_eq!(fails_at("01"), (0, JsonErrorKind::LeadingZero));
    assert_eq!(fails_at("-01"), (1, JsonErrorKind::LeadingZero));
    assert_eq!(fails_at("[00]"), (1, JsonErrorKind::LeadingZero));
    let missing = |part| JsonErrorKind::MissingDigits { part };
    assert_eq!(fails_at("-"), (1, missing(NumberPart::Integer)));
    assert_eq!(fails_at("-a"), (1, missing(NumberPart::Integer)));
    assert_eq!(fails_at("1."), (2, missing(NumberPart::Fraction)));
    assert_eq!(fails_at("1.e5"), (2, missing(NumberPart::Fraction)));
    assert_eq!(fails_at("1e"), (2, missing(NumberPart::Exponent)));
    assert_eq!(fails_at("1e+"), (3, missing(NumberPart::Exponent)));
    assert_eq!(fails_at("[1E-]"), (4, missing(NumberPart::Exponent)));
    for text in ["0", "-0", "10", "0.5", "-0.0e0", "1E+2", "1e-2", "123456789012345678901234567890"]
    {
        assert_eq!(read(text).as_number().map(Number::text), Some(text));
    }
}

#[test]
fn an_integer_is_given_only_when_the_number_is_exactly_one_in_range() {
    let number = |text: &str| read(text).as_number().expect("a number").clone();
    assert_eq!(number("0").as_u64(), Some(0));
    assert_eq!(number("-0").as_u64(), Some(0));
    assert_eq!(number("-0.0").as_i64(), Some(0));
    assert_eq!(number("1.0").as_u64(), Some(1));
    assert_eq!(number("1e2").as_u64(), Some(100));
    assert_eq!(number("100e-2").as_u64(), Some(1));
    assert_eq!(number("0.0012e4").as_u64(), Some(12));
    assert_eq!(number("0e99999999999999999999").as_u64(), Some(0));
    assert_eq!(number("1.5").as_u64(), None);
    assert_eq!(number("1e-1").as_u64(), None);
    assert_eq!(number("-1").as_u64(), None);
    assert_eq!(number("-1").as_i64(), Some(-1));
    assert_eq!(number("18446744073709551615").as_u64(), Some(u64::MAX));
    assert_eq!(number("18446744073709551616").as_u64(), None);
    assert_eq!(number("1.8446744073709551615e19").as_u64(), Some(u64::MAX));
    assert_eq!(number("9223372036854775807").as_i64(), Some(i64::MAX));
    assert_eq!(number("9223372036854775808").as_i64(), None);
    assert_eq!(number("-9223372036854775808").as_i64(), Some(i64::MIN));
    assert_eq!(number("-9223372036854775809").as_i64(), None);
    assert_eq!(number("1e400").as_u64(), None);
    assert_eq!(number("1e99999999999999999999").as_i64(), None);
    assert_eq!(number("1e-99999999999999999999").as_u64(), None);
    assert_eq!(number("123456789012345678901234567890123456789012").as_u64(), None);
}

#[test]
fn a_float_is_the_decimal_rounded_once_to_its_own_width() {
    let number = |text: &str| read(text).as_number().expect("a number").clone();
    assert_eq!(number("1e-05").as_f32(), Some(1e-5));
    assert_eq!(number("100000.0").as_f32(), Some(100_000.0));
    assert_eq!(number("0.1").as_f64(), Some(0.1));
    assert_eq!(number("16777217").as_f32(), Some(16_777_216.0));
    // Just below the midpoint of 1 + 2^-23 and 1 + 2^-22: rounded once it
    // is the lower; rounded to f64 first it would be the midpoint, then the
    // even upper one.
    let below_midpoint = number("1.000000178813934326171874999");
    assert_eq!(below_midpoint.as_f32().map(f32::to_bits), Some(0x3f80_0001));
    assert_eq!(
        below_midpoint.as_f64().map(|value| value as f32).map(f32::to_bits),
        Some(0x3f80_0002)
    );
    assert_eq!(number("1e400").as_f64(), None);
    assert_eq!(number("1e39").as_f32(), None);
    assert_eq!(number("-1e39").as_f32(), None);
    assert_eq!(number("1e-400").as_f64(), Some(0.0));
    assert_eq!(number("-0").as_f32().map(f32::to_bits), Some((-0.0_f32).to_bits()));
}

#[test]
fn every_escape_of_json_is_resolved() {
    let value = read(r#""\" \\ \/ \b \f \n \r \t é € 😀""#);
    assert_eq!(value.as_str(), Some("\" \\ / \u{8} \u{c} \n \r \t é € 😀"));
    assert_eq!(read("\"π and 😀 as they are\"").as_str(), Some("π and 😀 as they are"));
    assert_eq!(read(r#""\u0000""#).as_str(), Some("\0"));
}

#[test]
fn a_bad_escape_is_refused_at_its_backslash() {
    assert_eq!(fails_at(r#""a\x""#), (2, JsonErrorKind::InvalidEscape { found: 'x' }));
    assert_eq!(fails_at(r#""\'""#), (1, JsonErrorKind::InvalidEscape { found: '\'' }));
    assert_eq!(fails_at(r#""\é""#), (1, JsonErrorKind::InvalidEscape { found: 'é' }));
    assert_eq!(fails_at(r#""\u12""#), (1, JsonErrorKind::InvalidUnicodeEscape));
    assert_eq!(fails_at(r#""\u12g4""#), (1, JsonErrorKind::InvalidUnicodeEscape));
    assert_eq!(fails_at(r#""\u+123""#), (1, JsonErrorKind::InvalidUnicodeEscape));
    assert_eq!(fails_at(r#""\u"#), (1, JsonErrorKind::InvalidUnicodeEscape));
}

#[test]
fn half_a_surrogate_pair_is_no_character() {
    let lone = |unit| JsonErrorKind::LoneSurrogate { unit };
    assert_eq!(fails_at(r#""\ud83d""#), (1, lone(0xd83d)));
    assert_eq!(fails_at(r#""x\ude00""#), (2, lone(0xde00)));
    assert_eq!(fails_at(r#""\ud83dA""#), (1, lone(0xd83d)));
    assert_eq!(fails_at(r#""\ud83d\ud83d""#), (1, lone(0xd83d)));
    assert_eq!(fails_at(r#""\ud83dx""#), (1, lone(0xd83d)));
    assert_eq!(fails_at(r#""\ud83d\n""#), (1, lone(0xd83d)));
    assert_eq!(fails_at(r#""\ud83d\u12""#), (7, JsonErrorKind::InvalidUnicodeEscape));
}

#[test]
fn a_control_character_in_a_string_must_be_escaped() {
    assert_eq!(fails_at("\"a\nb\""), (2, JsonErrorKind::ControlCharacter { code: b'\n' }));
    assert_eq!(fails_at("\"\t\""), (1, JsonErrorKind::ControlCharacter { code: b'\t' }));
    assert_eq!(fails_at("{\"\u{1}\":1}"), (2, JsonErrorKind::ControlCharacter { code: 1 }));
    // Delete is not a control character to JSON.
    assert_eq!(read("\"\u{7f}\"").as_str(), Some("\u{7f}"));
}

#[test]
fn the_text_must_be_utf8_without_a_byte_order_mark() {
    let error = parse(b"[\"ab\xff\"]").expect_err("not UTF-8");
    assert_eq!((error.offset, error.kind), (4, JsonErrorKind::InvalidUtf8));
    let error = parse(b"\"\xe2\x82\"").expect_err("a character cut short");
    assert_eq!((error.offset, error.kind), (1, JsonErrorKind::InvalidUtf8));
    let error = parse(b"\xef\xbb\xbf{}").expect_err("a byte order mark");
    assert_eq!((error.offset, error.kind), (0, JsonErrorKind::ByteOrderMark));
}

#[test]
fn a_key_twice_in_one_object_is_refused_at_its_second_occurrence() {
    let duplicate = |key: &str| JsonErrorKind::DuplicateKey { key: key.to_owned() };
    assert_eq!(fails_at(r#"{"a":1,"a":2}"#), (7, duplicate("a")));
    assert_eq!(fails_at(r#"{"b":1,"a":2,"b":3,"a":4}"#), (13, duplicate("b")));
    assert_eq!(fails_at(r#"{"a":1,"a":2}"#), (7, duplicate("a")));
    assert_eq!(fails_at(r#"[{"x":{"k":1,"k":1}}]"#), (13, duplicate("k")));
    // The same key in different objects is no duplicate.
    assert_eq!(
        read(r#"{"a":{"a":{"a":1}},"b":{"a":2}}"#).to_string(),
        r#"{"a":{"a":{"a":1}},"b":{"a":2}}"#
    );
}

#[test]
fn nesting_up_to_the_limit_is_read_and_one_level_more_is_refused() {
    let options =
        |levels| ParseOptions { nesting: NestingLimit::levels(levels), ..ParseOptions::default() };
    let nested = |levels: usize| format!("{}{}", "[".repeat(levels), "]".repeat(levels));
    assert!(parse_with(nested(3).as_bytes(), options(3)).is_ok());
    let error = parse_with(nested(4).as_bytes(), options(3)).expect_err("too deep");
    assert_eq!(
        (error.offset, error.kind),
        (3, JsonErrorKind::TooDeep { limit: NestingLimit::levels(3) })
    );
    let error = parse_with(br#"{"a":{"b":[{}]}}"#, options(3)).expect_err("too deep");
    assert_eq!(
        (error.offset, error.kind),
        (11, JsonErrorKind::TooDeep { limit: NestingLimit::levels(3) })
    );
    // No levels: only a value that is neither array nor object.
    assert!(parse_with(b"\"flat\"", options(0)).is_ok());
    assert_eq!(parse_with(b"[]", options(0)).expect_err("too deep").offset, 0);
}

#[test]
fn a_text_up_to_the_limit_is_read_and_one_byte_more_is_refused_unread() {
    let options =
        |bytes| ParseOptions { length: LengthLimit::bytes(bytes), ..ParseOptions::default() };
    assert!(parse_with(b"[1, 2]", options(6)).is_ok());
    let error = parse_with(b"[1, 2] ", options(6)).expect_err("too long");
    assert_eq!(
        (error.offset, error.kind),
        (6, JsonErrorKind::TooLong { length: 7, limit: LengthLimit::bytes(6) })
    );
    // Refused before reading: the text need not even be JSON.
    let error = parse_with(b"\xff\xff\xff", options(2)).expect_err("too long");
    assert!(matches!(error.kind, JsonErrorKind::TooLong { length: 3, .. }));
}

#[test]
fn a_million_levels_are_read_compared_printed_and_dropped_without_the_hosts_stack() {
    // The default stack of a test thread is 2 MiB: a million frames of
    // recursion would overflow it many times over.
    const LEVELS: usize = 1_000_000;
    let text = format!("{}{}", "[".repeat(LEVELS), "]".repeat(LEVELS));
    let options = ParseOptions { nesting: NestingLimit::UNLIMITED, length: LengthLimit::UNLIMITED };
    let value = parse_with(text.as_bytes(), options).expect("deep but valid");
    let again = parse_with(text.as_bytes(), options).expect("deep but valid");
    assert!(value == again);
    assert_eq!(value.to_string().len(), text.len());
    drop(value);
    // A text that stops a million levels down drops what it built.
    let error = parse_with(&text.as_bytes()[..LEVELS], options).expect_err("unclosed");
    assert_eq!((error.offset, error.kind), (LEVELS as u64, end(Expected::Value)));
}

#[test]
fn a_value_written_out_reads_back_as_the_same_value() {
    let text = r#"{"name":"a\"b\\c\u0001\u001f/é😀","list":[1,-2.5E+3,true,false,null,[],{}],"nested":{"x":[{"y":"\n\r\t\b\f"}]}}"#;
    let value = read(text);
    let written = value.to_string();
    assert_eq!(read(&written), value);
    assert_eq!(
        written,
        r#"{"name":"a\"b\\c\u0001\u001f/é😀","list":[1,-2.5E+3,true,false,null,[],{}],"nested":{"x":[{"y":"\n\r\t\b\f"}]}}"#
    );
    assert_eq!(format!("{:?}", read(" [1]")), "@1 [1]");
}

#[test]
fn a_value_gives_up_its_parts_without_copying() {
    let mut value = read(r#"{"a":"text","b":[1]}"#);
    let Data::Object(object) = &mut value.data else { panic!("an object") };
    let mut members = object.take_members();
    assert!(object.is_empty());
    let text = std::mem::take(&mut members[0].value.data);
    assert!(matches!(text, Data::String(ref string) if string == "text"));
    assert!(members[0].value.is_null());
}

#[test]
fn a_kind_of_value_has_a_name_that_reads_back() {
    for kind in Kind::ALL {
        assert_eq!(kind.name().parse::<Kind>(), Ok(kind));
    }
    assert_eq!(Kind::Bool.to_string(), "boolean");
}

#[test]
fn every_error_says_what_and_where_in_words() {
    assert_eq!(failure("[1,]").to_string(), "at byte 3, ']' stands where a value must");
    assert_eq!(
        failure("[1").to_string(),
        "at byte 2, the text ends where a comma or ']' must come"
    );
    assert_eq!(
        failure("012").to_string(),
        "at byte 0, a number has a zero before its other digits"
    );
    assert_eq!(failure("1.").to_string(), "at byte 2, the fraction of a number has no digits");
    assert_eq!(
        failure("\"\u{1}\"").to_string(),
        "at byte 1, a string holds the control character 0x01 unescaped"
    );
    assert_eq!(failure(r#""\q""#).to_string(), "at byte 1, '\\q' is not an escape");
    assert_eq!(
        failure(r#""\u00""#).to_string(),
        "at byte 1, '\\u' is not followed by four hexadecimal digits"
    );
    assert_eq!(
        failure(r#""\udc00""#).to_string(),
        "at byte 1, the escape of 0xdc00 is half of a surrogate pair without the other half"
    );
    assert_eq!(
        failure(r#"{"k":1,"k":2}"#).to_string(),
        "at byte 7, the key \"k\" appears a second time in its object"
    );
    assert_eq!(
        failure("nul").to_string(),
        "at byte 3, the text ends where the word null must come"
    );
    assert_eq!(
        parse(b"\xef\xbb\xbf1").expect_err("mark").to_string(),
        "at byte 0, the text starts with a byte order mark, which JSON does not allow"
    );
    assert_eq!(parse(b"1\xff").expect_err("UTF-8").to_string(), "at byte 1, the text is not UTF-8");
    let options = ParseOptions { nesting: NestingLimit::levels(1), length: LengthLimit::bytes(4) };
    assert_eq!(
        parse_with(b"[[]]", options).expect_err("deep").to_string(),
        "at byte 1, arrays and objects nest deeper than the limit of 1 levels"
    );
    assert_eq!(
        parse_with(b"[1, 2]", options).expect_err("long").to_string(),
        "at byte 4, the text has 6 bytes, more than the limit of 4"
    );
    assert_eq!(failure("[1 x").to_string(), "at byte 3, 'x' stands where a comma or ']' must");
    assert_eq!(
        failure("{\"a\":1 x").to_string(),
        "at byte 7, 'x' stands where a comma or '}' must"
    );
    assert_eq!(failure("{x").to_string(), "at byte 1, 'x' stands where a key in quotes must");
    assert_eq!(failure("{\"a\"x").to_string(), "at byte 4, 'x' stands where a colon must");
    assert_eq!(failure("1x").to_string(), "at byte 1, 'x' stands where the end of the text must");
    assert_eq!(
        failure("\"a").to_string(),
        "at byte 2, the text ends where the end of the string must come"
    );
}

#[test]
fn random_texts_are_read_or_refused_and_what_is_read_writes_back_the_same() {
    // Short texts over an alphabet that reaches every rule of the grammar.
    const ALPHABET: [&str; 32] = [
        "[", "]", "{", "}", "\"", ",", ":", " ", "0", "1", "9", "-", "+", ".", "e", "E", "\\", "u",
        "d83d", "de00", "00e9", "n", "t", "r", "ue", "ull", "alse", "f", "é", "\n", "\u{1}",
        "\"a\"",
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut accepted = 0;
    for _ in 0..20_000 {
        let length = next() % 12;
        let text: String =
            (0..length).map(|_| ALPHABET[(next() % ALPHABET.len() as u64) as usize]).collect();
        match parse(text.as_bytes()) {
            Ok(value) => {
                accepted += 1;
                assert_eq!(read(&value.to_string()), value, "{text:?}");
            }
            Err(error) => assert!(error.offset <= text.len() as u64, "{text:?}: {error}"),
        }
    }
    assert!(accepted > 100, "only {accepted} texts were JSON");
}
