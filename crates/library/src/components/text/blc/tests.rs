use lambda_reduce::Fuel;
use lambda_syntax::blc::stream;

use super::*;
use crate::StandardLibrary;
use crate::components::group::ComponentGroup;
use crate::encoding::{Encoding, Found};
use crate::typed::Typed;

#[test]
fn the_types_are_written_as_binary_lambda_calculus_writes_them() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let bytes = b"\0A\xFF".to_vec();
    assert_eq!(BlcStream::encode(&bytes, store).term(), stream::encode(&bytes, store));
    assert_eq!(BlcByte::encode(&b'A', store).term(), stream::encode_byte(b'A', store));
}

#[test]
fn a_term_that_is_no_stream_is_refused_with_what_was_found() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let identity = lambda_syntax::named::parse("λx. x", store).unwrap();
    assert_eq!(BlcStream::decode(store, identity).unwrap_err().found, Found::Body);
    // A byte of seven bits.
    let mut byte = stream::nil(store);
    for _ in 0..7 {
        let zero = stream::bit(false, store);
        byte = stream::pair(zero, byte, store);
    }
    let error = BlcByte::decode(store, byte).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 8, found: 7 });
    let end = stream::nil(store);
    let short_stream = stream::pair(byte, end, store);
    let error = BlcStream::decode(store, short_stream).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 8, found: 7 });
}

#[test]
fn a_stream_goes_through_the_library_and_back() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let blcs = &components.text.blc;
    let bytes = (0..=u8::MAX).collect::<Vec<u8>>();
    let store = library.store_mut();
    let input = BlcStream::encode(&bytes, store).term();
    let to_bytes = blcs.to_bytes().term().term();
    let from_bytes = blcs.from_bytes().term().term();
    let listed = store.app(to_bytes, input);
    let round = store.app(from_bytes, listed);
    assert_eq!(library.evaluate(Typed::<BlcStream>::assume(round), Fuel::DEFAULT), Ok(bytes));
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let checked = components.text.blc.check(&mut library, Fuel::steps(10_000_000));
    assert!(checked.is_ok(), "{checked:?}");
}
