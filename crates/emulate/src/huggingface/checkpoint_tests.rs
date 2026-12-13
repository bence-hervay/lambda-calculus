//! A checkpoint split into several files by an index: read, checked
//! against its index, and read into the same model as the one file.

use super::tests::{SIZES, Written, config, config_text, file_of, tensors};
use super::*;
use crate::json::{JsonErrorKind, LengthLimit, ParseOptions, write_string};
use crate::safetensors::{Dtype, Safetensors, read as read_safetensors};

/// The text of an index that puts each tensor of `written` in the file of
/// its number in `files`, as `place` picks, and states `total_size`.
fn index_text(
    written: &[Written],
    files: &[&str],
    place: impl Fn(usize) -> usize,
    total_size: u64,
    extra: &str,
) -> String {
    let quoted = |text: &str| {
        let mut out = String::new();
        write_string(&mut out, text).expect("writes");
        out
    };
    let map: Vec<String> = written
        .iter()
        .enumerate()
        .map(|(index, tensor)| format!("{}: {}", quoted(&tensor.name), quoted(files[place(index)])))
        .collect();
    format!(
        "{{\"metadata\": {{\"total_size\": {total_size}{extra}}}, \"weight_map\": {{{}}}}}",
        map.join(", ")
    )
}

/// The bytes of the files that hold the tensors of `written`, each tensor
/// in the file of its number as `place` picks.
fn shard_bytes(
    written: Vec<Written>,
    files: usize,
    place: impl Fn(usize) -> usize,
) -> Vec<Vec<u8>> {
    let mut shards: Vec<Vec<Written>> = (0..files).map(|_| Vec::new()).collect();
    for (index, tensor) in written.into_iter().enumerate() {
        shards[place(index)].push(tensor);
    }
    shards.iter().map(|shard| file_of(shard)).collect()
}

const FILES: [&str; 3] = [
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
];

/// Three files, the tensors dealt round them in turn.
fn dealt(index: usize) -> usize {
    index % 3
}

/// The bytes of all the tensors of a model of [`SIZES`] in `dtype`.
fn total_bytes(tied: bool, dtype: Dtype) -> u64 {
    tensors(SIZES, tied, dtype)
        .iter()
        .map(|tensor| tensor.values.len() as u64 * dtype.size() as u64)
        .sum()
}

fn read_all(bytes: &[Vec<u8>]) -> Vec<Safetensors<'_>> {
    bytes.iter().map(|file| read_safetensors(file).expect("well formed")).collect()
}

#[test]
fn a_sharded_checkpoint_reads_into_the_model_of_the_single_file() {
    for tied in [true, false] {
        let config = config(&config_text(SIZES, tied, ""));
        let single_bytes = file_of(&tensors(SIZES, tied, Dtype::BF16));
        let single = read_safetensors(&single_bytes).expect("well formed");
        let expected = LlamaTensors::new(&config, &Checkpoint::single(&single))
            .expect("accounted for")
            .float_model(&config)
            .expect("finite");

        let written = tensors(SIZES, tied, Dtype::BF16);
        let total = total_bytes(tied, Dtype::BF16);
        let index = read_index(index_text(&written, &FILES, dealt, total, "").as_bytes())
            .expect("an index");
        // The files are numbered in the order the index first names them.
        assert_eq!(index.files(), FILES);
        let names: Vec<String> = written.iter().map(|tensor| tensor.name.clone()).collect();
        let shards = shard_bytes(written, 3, dealt);
        let files = read_all(&shards);
        let checkpoint = Checkpoint::sharded(&index, &files).expect("the files agree");
        assert_eq!(checkpoint.files(), FILES);
        for (number, name) in names.iter().enumerate() {
            assert_eq!(checkpoint.file_of(name), Some(FILES[dealt(number)]));
            assert_eq!(index.file_of(name), Some(dealt(number)));
        }
        assert_eq!(checkpoint.file_of("lm_head.nothing"), None);
        assert_eq!(index.file_of("lm_head.nothing"), None);
        assert_eq!(checkpoint.tensors().count(), index.tensors().count());
        let tensors = LlamaTensors::new(&config, &checkpoint).expect("accounted for");
        assert_eq!(tensors.float_model(&config).expect("finite"), expected);
    }
}

#[test]
fn an_element_that_is_not_finite_is_refused_in_the_file_it_stands_in() {
    let config = config(&config_text(SIZES, true, ""));
    let mut written = tensors(SIZES, true, Dtype::BF16);
    let name = "model.layers.1.mlp.gate_proj.weight";
    let number = written.iter().position(|tensor| tensor.name == name).expect("gate");
    written[number].values[2 * 8 + 3] = f32::NAN;
    let total = total_bytes(true, Dtype::BF16);
    let index =
        read_index(index_text(&written, &FILES, dealt, total, "").as_bytes()).expect("an index");
    let shards = shard_bytes(written, 3, dealt);
    let files = read_all(&shards);
    let offset = files[dealt(number)].get(name).expect("gate").offset() + (2 * 8 + 3) * 2;
    let checkpoint = Checkpoint::sharded(&index, &files).expect("the files agree");
    let tensors = LlamaTensors::new(&config, &checkpoint).expect("accounted for");
    assert_eq!(
        tensors.float_model(&config).expect_err("not finite"),
        TensorsError::NotFinite {
            name: name.into(),
            row: 2,
            column: 3,
            file: FILES[dealt(number)].into(),
            offset,
        }
    );
}

#[test]
fn the_totals_an_index_states_are_checked() {
    let written = tensors(SIZES, true, Dtype::F16);
    let total = total_bytes(true, Dtype::F16);
    let parameters: usize = written.iter().map(|tensor| tensor.values.len()).sum();
    let shards = shard_bytes(tensors(SIZES, true, Dtype::F16), 3, dealt);
    let files = read_all(&shards);
    let check = |total_size: u64, extra: &str| {
        let index = read_index(index_text(&written, &FILES, dealt, total_size, extra).as_bytes())
            .expect("an index");
        Checkpoint::sharded(&index, &files).map(|_| ())
    };
    assert_eq!(check(total, ""), Ok(()));
    assert_eq!(check(total, &format!(", \"total_parameters\": {parameters}")), Ok(()));
    assert_eq!(
        check(total + 2, ""),
        Err(ShardError::TotalSize { stated: total + 2, found: total })
    );
    let stated = parameters as u64 - 1;
    assert_eq!(
        check(total, &format!(", \"total_parameters\": {stated}")),
        Err(ShardError::TotalParameters { stated, found: parameters as u64 })
    );
}

#[test]
fn every_tensor_must_be_in_the_file_its_index_names() {
    let written = tensors(SIZES, true, Dtype::BF16);
    let names: Vec<String> = written.iter().map(|tensor| tensor.name.clone()).collect();
    let total = total_bytes(true, Dtype::BF16);
    // The files deal the tensors in turn; the index says otherwise for the
    // first tensor, and so names the second file first.
    let moved = |index: usize| if index == 0 { 1 } else { dealt(index) };
    let shards = shard_bytes(tensors(SIZES, true, Dtype::BF16), 3, dealt);
    let files = read_all(&shards);
    let index =
        read_index(index_text(&written, &FILES, moved, total, "").as_bytes()).expect("an index");
    assert_eq!(index.files(), [FILES[1], FILES[2], FILES[0]]);
    let reordered: Vec<Safetensors<'_>> =
        [1, 2, 0].iter().map(|&number| files[number].clone()).collect();
    assert_eq!(
        Checkpoint::sharded(&index, &reordered),
        Err(ShardError::InAnotherFile {
            tensor: names[0].clone(),
            file: FILES[0].into(),
            indexed: FILES[1].into(),
        })
    );

    // An index that leaves a tensor out.
    let fewer: Vec<Written> = tensors(SIZES, true, Dtype::BF16).into_iter().skip(1).collect();
    let index =
        read_index(index_text(&fewer, &FILES, |index| dealt(index + 1), total, "").as_bytes())
            .expect("an index");
    let reordered: Vec<Safetensors<'_>> =
        [1, 2, 0].iter().map(|&number| files[number].clone()).collect();
    assert_eq!(
        Checkpoint::sharded(&index, &reordered),
        Err(ShardError::NotIndexed { tensor: names[0].clone(), file: FILES[0].into() })
    );

    // A file that lacks a tensor its index names in it.
    let lacking = shard_bytes(fewer, 3, |index| dealt(index + 1));
    let lacking_files = read_all(&lacking);
    let index =
        read_index(index_text(&written, &FILES, dealt, total, "").as_bytes()).expect("an index");
    assert_eq!(
        Checkpoint::sharded(&index, &lacking_files),
        Err(ShardError::NotInItsFile { tensor: names[0].clone(), file: FILES[0].into() })
    );
}

#[test]
fn an_index_must_name_plain_safetensors_files_beside_it() {
    let written = tensors(SIZES, true, Dtype::BF16);
    for name in [
        "../model.safetensors",
        "weights/model.safetensors",
        "C:model.safetensors",
        "back\\slash.safetensors",
        ".hidden.safetensors",
        ".safetensors",
        "model.bin",
        "model\n.safetensors",
    ] {
        let text = index_text(&written, &[name], |_| 0, 0, "");
        let error = read_index(text.as_bytes()).expect_err("refused");
        let IndexError::FileName { offset, name: found } = &error else {
            panic!("{error:?} for {name:?}");
        };
        assert_eq!(found, name);
        assert_eq!(text.as_bytes()[*offset as usize], b'"', "the offset points at the name");
    }
}

#[test]
fn an_index_with_a_field_the_reader_does_not_know_is_refused() {
    let written = tensors(SIZES, true, Dtype::BF16);
    let text = index_text(&written, &FILES, dealt, 0, ", \"format\": \"pt\"");
    let error = read_index(text.as_bytes()).expect_err("refused");
    assert!(
        matches!(&error, IndexError::Field(FieldError { field, kind: FieldErrorKind::Unknown, .. }) if field == "metadata.format"),
        "{error:?}"
    );
    for (text, field) in [
        ("{\"weight_map\": {}}", "metadata"),
        ("{\"metadata\": {}, \"weight_map\": {}}", "metadata.total_size"),
        ("{\"metadata\": {\"total_size\": 0}}", "weight_map"),
        ("{\"metadata\": {\"total_size\": -1}, \"weight_map\": {}}", "metadata.total_size"),
        ("{\"metadata\": {\"total_size\": 0}, \"weight_map\": []}", "weight_map"),
        ("{\"metadata\": {\"total_size\": 0}, \"weight_map\": {\"a\": 1}}", "weight_map.a"),
        ("{\"metadata\": {\"total_size\": 0}, \"weight_map\": {}, \"more\": 1}", "more"),
    ] {
        let error = read_index(text.as_bytes()).expect_err("refused");
        assert!(
            matches!(&error, IndexError::Field(FieldError { field: found, .. }) if found == field),
            "{error:?} for {text}"
        );
    }
    assert!(matches!(read_index(b"{\"metadata\": "), Err(IndexError::Json(_))));
    let short = ParseOptions {
        length: LengthLimit::bytes(text.len() as u64 - 1),
        ..ParseOptions::default()
    };
    let error = read_index_with(text.as_bytes(), short).expect_err("too long");
    assert!(
        matches!(&error, IndexError::Json(error) if matches!(error.kind, JsonErrorKind::TooLong { .. })),
        "{error:?}"
    );
    let long_enough = ParseOptions { length: LengthLimit::bytes(text.len() as u64), ..short };
    assert!(matches!(read_index_with(text.as_bytes(), long_enough), Err(IndexError::Field(_))));
    let twice = "{\"metadata\": {\"total_size\": 0}, \"weight_map\": {\"a\": \"x.safetensors\", \"a\": \"y.safetensors\"}}";
    assert!(matches!(read_index(twice.as_bytes()), Err(IndexError::Json(_))));
}

#[test]
fn checkpoint_and_index_errors_say_what_in_words() {
    let cases: [(Box<dyn std::error::Error>, &str); 4] = [
        (
            Box::new(ShardError::InAnotherFile {
                tensor: "t".into(),
                file: "a.safetensors".into(),
                indexed: "b.safetensors".into(),
            }),
            "a.safetensors holds the tensor \"t\", which the index names in b.safetensors",
        ),
        (
            Box::new(ShardError::NotInItsFile { tensor: "t".into(), file: "a.safetensors".into() }),
            "the index names the tensor \"t\" in a.safetensors, which lacks it",
        ),
        (
            Box::new(ShardError::TotalSize { stated: 10, found: 8 }),
            "the index states 10 bytes of tensors, and the files hold 8",
        ),
        (
            Box::new(IndexError::FileName { offset: 7, name: "../x.safetensors".into() }),
            "the index, at byte 7: \"../x.safetensors\" is not the name of a .safetensors file beside it",
        ),
    ];
    for (error, words) in cases {
        assert_eq!(error.to_string(), words);
    }
}
