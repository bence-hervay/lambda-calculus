use super::*;
use crate::json::{Expected, JsonErrorKind, Kind, LengthLimit, NestingLimit};

/// A file of `header`, given its length in the first eight bytes, then
/// `data`.
fn file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(data);
    file
}

/// The offset and kind of the error of reading `header` and `data`.
fn fails(header: &str, data: &[u8]) -> (u64, SafetensorsErrorKind) {
    let error = read(&file(header, data)).expect_err("not a file the reader takes");
    (error.offset, error.kind)
}

/// A header of one tensor named `t`, whose entry is `entry`.
fn one(entry: &str) -> String {
    format!(r#"{{"t":{entry}}}"#)
}

/// Where in the file of `header` the first `needle` of the header stands.
fn at(header: &str, needle: &str) -> u64 {
    8 + header.find(needle).expect("in the header") as u64
}

fn name(text: &str) -> String {
    text.to_owned()
}

const BF16_PAIR: [u8; 4] = [0x80, 0x3f, 0x00, 0xc0];

#[test]
fn tensors_are_read_by_name_with_type_shape_and_their_own_bytes() {
    let embedding: Vec<u8> = (0..24).collect();
    let norm = [0x00, 0x3c, 0x00, 0xc0];
    let written = write_safetensors(
        &[("format", "pt")],
        &[
            TensorToWrite { name: "embed", dtype: Dtype::F32, shape: &[3, 2], bytes: &embedding },
            TensorToWrite { name: "norm", dtype: Dtype::F16, shape: &[2], bytes: &norm },
            TensorToWrite { name: "gate", dtype: Dtype::BF16, shape: &[1, 2], bytes: &BF16_PAIR },
        ],
    );
    let file = read(&written).expect("well formed");
    assert_eq!(file.metadata(), [(name("format"), name("pt"))]);
    assert_eq!(file.header_length() % 8, 0);
    let names: Vec<&str> = file.tensors().iter().map(TensorView::name).collect();
    assert_eq!(names, ["embed", "norm", "gate"]);
    let embed = file.get("embed").expect("embed");
    assert_eq!((embed.dtype(), embed.shape()), (Dtype::F32, &[3, 2][..]));
    assert_eq!((embed.rows(), embed.columns(), embed.elements()), (3, 2, 6));
    assert_eq!(embed.bytes(), &embedding[..]);
    assert_eq!(embed.row_bytes(1), &embedding[8..16]);
    let data_start = 8 + file.header_length();
    assert_eq!(embed.offset(), data_start);
    // A view, not a copy: the bytes are the file's own.
    let range = written.as_ptr_range();
    assert!(range.contains(&embed.bytes().as_ptr()));
    let norm_view = file.get("norm").expect("norm");
    assert_eq!(norm_view.offset(), data_start + 24);
    let mut decoded = [0.0_f32; 2];
    let format = norm_view.dtype().float_format().expect("a float");
    format.decode(norm_view.bytes(), &mut decoded);
    assert_eq!(decoded, [1.0, -2.0]);
    let gate = file.get("gate").expect("gate");
    gate.dtype().float_format().expect("a float").decode(gate.row_bytes(0), &mut decoded);
    assert_eq!(decoded, [1.0, -2.0]);
    assert!(file.get("absent").is_none());
}

#[test]
fn tensors_come_in_the_order_of_their_bytes_whatever_the_header_says() {
    let header = r#"{"b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]},"a":{"shape":[1],"data_offsets":[0,1],"dtype":"I8"}}"#;
    let bytes = file(header, &[7, 9]);
    let file = read(&bytes).expect("well formed");
    let names: Vec<&str> = file.tensors().iter().map(TensorView::name).collect();
    assert_eq!(names, ["a", "b"]);
    assert_eq!(file.get("b").map(TensorView::bytes), Some(&[9][..]));
    assert!(file.metadata().is_empty());
}

#[test]
fn a_scalar_has_one_element_and_an_empty_tensor_none() {
    let header = r#"{"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"e":{"dtype":"F32","shape":[0,5],"data_offsets":[4,4]}}"#;
    let bytes = file(header, &1.5_f32.to_le_bytes());
    let file = read(&bytes).expect("well formed");
    let scalar = file.get("s").expect("s");
    assert_eq!((scalar.rows(), scalar.columns(), scalar.elements()), (1, 1, 1));
    let empty = file.get("e").expect("e");
    assert_eq!((empty.rows(), empty.columns(), empty.elements()), (0, 5, 0));
    assert!(read(&self::file("{}", &[])).expect("no tensors").tensors().is_empty());
}

#[test]
fn a_file_too_short_for_the_length_of_its_header_is_refused() {
    for length in 0..8 {
        let error = read(&vec![0; length]).expect_err("short");
        assert_eq!(
            (error.offset, error.kind),
            (0, SafetensorsErrorKind::ShortFile { length: length as u64 })
        );
    }
}

#[test]
fn a_header_up_to_the_limit_is_read_and_one_byte_more_is_refused_unread() {
    let bytes = file("{}      ", &[]);
    assert!(read_with(&bytes, LengthLimit::bytes(8)).is_ok());
    let error = read_with(&bytes, LengthLimit::bytes(7)).expect_err("too long");
    assert_eq!(
        (error.offset, error.kind),
        (0, SafetensorsErrorKind::HeaderTooLong { length: 8, limit: LengthLimit::bytes(7) })
    );
    let mut huge = u64::MAX.to_le_bytes().to_vec();
    huge.extend_from_slice(b"{}");
    let error = read(&huge).expect_err("too long");
    assert!(matches!(error.kind, SafetensorsErrorKind::HeaderTooLong { length: u64::MAX, .. }));
}

#[test]
fn a_header_longer_than_the_file_is_refused() {
    let mut bytes = 10_u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    let error = read(&bytes).expect_err("past the end");
    assert_eq!(
        (error.offset, error.kind),
        (0, SafetensorsErrorKind::HeaderPastEnd { length: 10, available: 2 })
    );
}

#[test]
fn a_header_must_begin_with_a_brace_and_be_padded_only_with_spaces() {
    assert_eq!(fails("", &[]), (8, SafetensorsErrorKind::HeaderStart { found: None }));
    assert_eq!(fails(" {}", &[]), (8, SafetensorsErrorKind::HeaderStart { found: Some(b' ') }));
    assert_eq!(fails("[]", &[]), (8, SafetensorsErrorKind::HeaderStart { found: Some(b'[') }));
    assert_eq!(fails("{}\n", &[]), (10, SafetensorsErrorKind::Padding { found: b'\n' }));
    assert_eq!(fails("{}\t  ", &[]), (10, SafetensorsErrorKind::Padding { found: b'\t' }));
    assert!(read(&file("{ }   ", &[])).is_ok());
}

#[test]
fn a_header_that_is_not_json_is_refused_at_its_byte_in_the_file() {
    let (offset, kind) = fails(r#"{"t":}"#, &[]);
    assert_eq!(offset, 8 + 5);
    assert_eq!(
        kind,
        SafetensorsErrorKind::Json(JsonErrorKind::Unexpected {
            found: '}',
            expected: Expected::Value
        })
    );
    let (offset, kind) = fails(r#"{"t":1,"t":2}"#, &[]);
    assert_eq!(offset, 8 + 7);
    assert_eq!(kind, SafetensorsErrorKind::Json(JsonErrorKind::DuplicateKey { key: name("t") }));
    let (offset, kind) = fails(r#"{} x"#, &[]);
    assert_eq!(offset, 8 + 3);
    assert!(matches!(
        kind,
        SafetensorsErrorKind::Json(JsonErrorKind::Unexpected { found: 'x', .. })
    ));
}

#[test]
fn a_header_nested_deeper_than_the_format_is_refused() {
    let (offset, kind) = fails(&one(r#"{"dtype":"U8","shape":[[1]],"data_offsets":[0,1]}"#), &[0]);
    assert_eq!(offset, 8 + 28);
    assert_eq!(
        kind,
        SafetensorsErrorKind::Json(JsonErrorKind::TooDeep { limit: NestingLimit::levels(3) })
    );
}

#[test]
fn metadata_must_be_an_object_of_strings() {
    let (offset, kind) = fails(r#"{"__metadata__":[]}"#, &[]);
    assert_eq!(offset, 8 + 16);
    assert_eq!(
        kind,
        SafetensorsErrorKind::WrongKind {
            what: Place::Metadata,
            expected: Kind::Object,
            found: Kind::Array
        }
    );
    let (offset, kind) = fails(r#"{"__metadata__":{"format":"pt","step":3}}"#, &[]);
    assert_eq!(offset, 8 + 38);
    assert_eq!(
        kind,
        SafetensorsErrorKind::WrongKind {
            what: Place::MetadataField(name("step")),
            expected: Kind::String,
            found: Kind::Number
        }
    );
}

#[test]
fn a_tensors_entry_must_have_the_three_fields_and_no_others() {
    let (offset, kind) = fails(r#"{"t":[0]}"#, &[]);
    assert_eq!(offset, 8 + 5);
    assert_eq!(
        kind,
        SafetensorsErrorKind::WrongKind {
            what: Place::Tensor(name("t")),
            expected: Kind::Object,
            found: Kind::Array
        }
    );
    let missing = |field| SafetensorsErrorKind::MissingField { tensor: name("t"), field };
    assert_eq!(
        fails(&one(r#"{"shape":[1],"data_offsets":[0,1]}"#), &[0]),
        (13, missing(TensorField::Dtype))
    );
    assert_eq!(
        fails(&one(r#"{"dtype":"U8","data_offsets":[0,1]}"#), &[0]),
        (13, missing(TensorField::Shape))
    );
    assert_eq!(
        fails(&one(r#"{"dtype":"U8","shape":[1]}"#), &[0]),
        (13, missing(TensorField::DataOffsets))
    );
    let header = one(r#"{"dtype":"U8","shape":[1],"data_offsets":[0,1],"stride":[1]}"#);
    let (offset, kind) = fails(&header, &[0]);
    assert_eq!(offset, at(&header, r#""stride""#));
    assert_eq!(
        kind,
        SafetensorsErrorKind::UnknownField { tensor: name("t"), field: name("stride") }
    );
}

#[test]
fn a_dtype_must_be_a_name_the_reader_knows() {
    let (offset, kind) = fails(&one(r#"{"dtype":"F4","shape":[1],"data_offsets":[0,1]}"#), &[0]);
    assert_eq!(offset, 8 + 14);
    assert_eq!(kind, SafetensorsErrorKind::UnknownDtype { tensor: name("t"), name: name("F4") });
    let (offset, kind) = fails(&one(r#"{"dtype":2,"shape":[1],"data_offsets":[0,1]}"#), &[0]);
    assert_eq!(offset, 8 + 14);
    assert_eq!(
        kind,
        SafetensorsErrorKind::WrongKind {
            what: Place::Field { tensor: name("t"), field: TensorField::Dtype },
            expected: Kind::String,
            found: Kind::Number
        }
    );
}

#[test]
fn a_shape_and_offsets_must_be_arrays_of_whole_numbers() {
    let not_a_count =
        |field, index| SafetensorsErrorKind::NotACount { tensor: name("t"), field, index };
    let entry = |shape: &str, offsets: &str| {
        one(&format!(r#"{{"dtype":"U8","shape":{shape},"data_offsets":{offsets}}}"#))
    };
    let header = entry("[1,-1]", "[0,1]");
    assert_eq!(fails(&header, &[0]), (at(&header, "-1"), not_a_count(TensorField::Shape, 1)));
    let header = entry("[1.5]", "[0,1]");
    assert_eq!(fails(&header, &[0]), (at(&header, "1.5"), not_a_count(TensorField::Shape, 0)));
    let header = entry(r#"["1"]"#, "[0,1]");
    assert_eq!(fails(&header, &[0]), (at(&header, r#""1""#), not_a_count(TensorField::Shape, 0)));
    let header = entry("[1]", "[0,18446744073709551616]");
    assert_eq!(
        fails(&header, &[0]),
        (at(&header, "184"), not_a_count(TensorField::DataOffsets, 1))
    );
    let header = entry("1", "[0,1]");
    let (offset, kind) = fails(&header, &[0]);
    assert_eq!(offset, at(&header, "1,"));
    assert_eq!(
        kind,
        SafetensorsErrorKind::WrongKind {
            what: Place::Field { tensor: name("t"), field: TensorField::Shape },
            expected: Kind::Array,
            found: Kind::Number
        }
    );
    let count = |count| SafetensorsErrorKind::OffsetCount { tensor: name("t"), count };
    let header = entry("[1]", "[1]");
    assert_eq!(fails(&header, &[0]), (at(&header, "[1]}"), count(1)));
    let header = entry("[1]", "[0,1,2]");
    assert_eq!(fails(&header, &[0]), (at(&header, "[0,1,2]"), count(3)));
}

#[test]
fn a_count_must_be_written_as_digits_even_when_its_value_is_whole() {
    let not_a_count =
        |field, index| SafetensorsErrorKind::NotACount { tensor: name("t"), field, index };
    let header = one(r#"{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}"#);
    assert_eq!(fails(&header, &[5]), (at(&header, "1.0"), not_a_count(TensorField::Shape, 0)));
    let header = one(r#"{"dtype":"U8","shape":[1],"data_offsets":[0,1e0]}"#);
    assert_eq!(
        fails(&header, &[5]),
        (at(&header, "1e0"), not_a_count(TensorField::DataOffsets, 1))
    );
    let header = one(r#"{"dtype":"U8","shape":[1],"data_offsets":[-0,1]}"#);
    assert_eq!(fails(&header, &[5]), (at(&header, "-0"), not_a_count(TensorField::DataOffsets, 0)));
}

#[test]
fn offsets_that_end_before_they_begin_are_refused() {
    let header = r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[2,1]}}"#;
    assert_eq!(
        fails(header, &[0, 0]),
        (
            at(header, "[2,1]"),
            SafetensorsErrorKind::ReversedOffsets { tensor: name("a"), begin: 2, end: 1 }
        )
    );
}

#[test]
fn bytes_that_do_not_fit_the_shape_and_type_are_refused() {
    let header = one(r#"{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}"#);
    assert_eq!(
        fails(&header, &BF16_PAIR),
        (
            at(&header, "[0,4]"),
            SafetensorsErrorKind::WrongLength {
                tensor: name("t"),
                dtype: Dtype::BF16,
                elements: 3,
                expected: 6,
                found: 4
            }
        )
    );
}

#[test]
fn a_shape_with_more_elements_than_can_be_counted_is_refused() {
    let header = one(r#"{"dtype":"U8","shape":[4294967296,4294967296,2],"data_offsets":[0,0]}"#);
    assert_eq!(fails(&header, &[]).1, SafetensorsErrorKind::TooManyElements { tensor: name("t") });
    // The elements fit in a u64, their bytes do not.
    let header = one(r#"{"dtype":"U64","shape":[4294967296,1073741824],"data_offsets":[0,0]}"#);
    assert_eq!(fails(&header, &[]).1, SafetensorsErrorKind::TooManyElements { tensor: name("t") });
}

#[test]
fn bytes_past_the_end_of_the_file_are_refused() {
    let header = one(r#"{"dtype":"U8","shape":[2],"data_offsets":[1,3]}"#);
    assert_eq!(
        fails(&header, &[0, 0]),
        (
            at(&header, "[1,3]"),
            SafetensorsErrorKind::OutOfRange { tensor: name("t"), end: 3, available: 2 }
        )
    );
}

#[test]
fn two_tensors_that_share_a_byte_are_refused() {
    let header = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#;
    let (offset, kind) = fails(header, &[0; 3]);
    assert_eq!(offset, at(header, "[1,3]"));
    assert_eq!(
        kind,
        SafetensorsErrorKind::Overlap { first: name("a"), second: name("b"), begin: 1, end: 2 }
    );
    // A tensor of no bytes inside another shares its place.
    let header = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"z":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}}"#;
    assert!(matches!(
        fails(header, &[0; 2]).1,
        SafetensorsErrorKind::Overlap { begin: 1, end: 2, .. }
    ));
    // The same bytes twice are shared too.
    let header = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}}"#;
    assert!(matches!(
        fails(header, &[0; 2]).1,
        SafetensorsErrorKind::Overlap { begin: 0, end: 2, .. }
    ));
}

#[test]
fn a_byte_that_belongs_to_no_tensor_is_refused() {
    let header = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#;
    let data_start = 8 + header.len() as u64;
    assert_eq!(
        fails(header, &[0; 3]),
        (data_start + 1, SafetensorsErrorKind::Unclaimed { begin: 1, end: 2 })
    );
    let header = one(r#"{"dtype":"U8","shape":[1],"data_offsets":[0,1]}"#);
    let data_start = 8 + header.len() as u64;
    assert_eq!(
        fails(&header, &[0; 4]),
        (data_start + 1, SafetensorsErrorKind::Unclaimed { begin: 1, end: 4 })
    );
    assert_eq!(fails("{}", &[0]), (10, SafetensorsErrorKind::Unclaimed { begin: 0, end: 1 }));
    // Tensors of no bytes between others leave nothing unclaimed.
    let header = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"z":{"dtype":"U8","shape":[0],"data_offsets":[1,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
    assert!(read(&file(header, &[0; 2])).is_ok());
}

#[test]
fn every_error_says_what_and_where_in_words() {
    let message =
        |header: &str, data: &[u8]| read(&file(header, data)).expect_err("refused").to_string();
    assert_eq!(
        read(&[0; 3]).expect_err("short").to_string(),
        "at byte 0, the file ends: it has 3 bytes, fewer than the 8 that give the header's length"
    );
    assert_eq!(message("", &[]), "at byte 8, the header is empty, not an object");
    assert_eq!(message("[]", &[]), "at byte 8, the header begins with 0x5b, not '{'");
    assert_eq!(
        message("{}\n", &[]),
        "at byte 10, the header is padded with 0x0a, where only spaces may pad it"
    );
    assert_eq!(
        message(r#"{"t":}"#, &[]),
        "at byte 13, the header is not JSON the reader takes: '}' stands where a value must"
    );
    assert_eq!(
        message(r#"{"__metadata__":{"n":1}}"#, &[]),
        "at byte 29, the metadata's field \"n\" is a number, where it must be a string"
    );
    assert_eq!(
        message(&one(r#"{"dtype":"U8","shape":[1]}"#), &[0]),
        "at byte 13, tensor \"t\" has no field data_offsets"
    );
    assert_eq!(
        message(&one(r#"{"dtype":"Q8","shape":[1],"data_offsets":[0,1]}"#), &[0]),
        "at byte 22, tensor \"t\" has elements of type \"Q8\", which is unknown"
    );
    assert_eq!(
        message(&one(r#"{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}"#), &BF16_PAIR),
        "at byte 56, tensor \"t\" has 4 bytes, but its 3 elements of type BF16 need 6"
    );
    assert_eq!(
        message(&one(r#"{"dtype":"U8","shape":[2],"data_offsets":[1,3]}"#), &[0, 0]),
        "at byte 54, the data of tensor \"t\" ends at 3, past the 2 bytes after the header"
    );
    assert_eq!(
        message("{}", &[0, 0]),
        "at byte 10, the bytes from 0 to 2 after the header belong to no tensor"
    );
    let mut long = 9_u64.to_le_bytes().to_vec();
    long.extend_from_slice(b"{}");
    assert_eq!(
        read(&long).expect_err("past").to_string(),
        "at byte 0, the header is said to have 9 bytes, but only 2 follow"
    );
}

#[test]
fn a_tensor_field_has_a_name_that_reads_back() {
    for field in TensorField::ALL {
        assert_eq!(field.name().parse::<TensorField>(), Ok(field));
    }
}
