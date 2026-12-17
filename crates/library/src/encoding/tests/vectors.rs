use super::*;

#[test]
fn a_vector_is_the_list_of_its_elements() {
    assert_encodes_as::<Vector<Boolean, 0>>([], "λn c. n");
    assert_encodes_as::<Vector<Boolean, 2>>(
        [true, false],
        "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))",
    );
    let mut store = TermStore::new();
    let vector = <Vector<Church, 3>>::encode(&[4, 0, 2], &mut store);
    let list = <List<Church>>::encode(&vec![4, 0, 2], &mut store);
    assert_eq!(vector.term(), list.term());
    assert_eq!(vector.representation(), list);
    assert_eq!(<Vector<Church, 3>>::represent([4, 0, 2]), vec![4, 0, 2]);
}

#[test]
fn a_matrix_is_the_list_of_its_rows() {
    let mut store = TermStore::new();
    let matrix = <Matrix<Church, 2, 3>>::encode(&[[1, 2, 3], [4, 5, 6]], &mut store);
    let rows = <List<List<Church>>>::encode(&vec![vec![1, 2, 3], vec![4, 5, 6]], &mut store);
    assert_eq!(matrix.term(), rows.term());
    assert_eq!(matrix.decode(&store), Ok([[1, 2, 3], [4, 5, 6]]));
    assert_eq!(<Matrix<Church, 2, 3>>::signature().to_string(), "Vector (Vector Church 3) 2");
    // The same term is no matrix of three rows, nor one of two columns.
    let error = <Matrix<Church, 3, 3>>::decode(&store, rows.term()).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 3, found: 2 });
    assert_eq!(error.path, []);
    let error = <Matrix<Church, 2, 2>>::decode(&store, rows.term()).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 2, found: 3 });
    assert_eq!(error.path, [DecodeStep::Element(0)]);
}

#[test]
fn a_list_of_another_length_is_not_the_vector() {
    let two = "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))";
    for (expected, found) in [(1, 2), (3, 2)] {
        let length = Found::Length { expected, found };
        if expected == 1 {
            let vector = <Vector<Boolean, 1>>::signature();
            assert_rejects::<Vector<Boolean, 1>>(two, vector, length, &[], two);
        } else {
            let vector = <Vector<Boolean, 3>>::signature();
            assert_rejects::<Vector<Boolean, 3>>(two, vector, length, &[], two);
        }
    }
    let (_, error) = decode_error::<Vector<Boolean, 3>>(two);
    assert_eq!(
        error.to_string(),
        "expected a value of type `Vector Boolean 3`, found 2 element(s) where the type has 3"
    );
    // What is wrong inside is reported as for the list.
    let (_, error) = decode_error::<Vector<Boolean, 1>>("λn c. c (λa. a) (λn c. n)");
    assert_eq!(error.expected, Boolean::signature());
    assert_eq!(error.path, [DecodeStep::Element(0)]);
    let (_, error) = decode_error::<Vector<Boolean, 1>>("λn c. c (λa b. a) (λx. x)");
    assert_eq!(error.expected, <Vector<Boolean, 1>>::signature());
    assert_eq!(error.path, [DecodeStep::Tail(1)]);
}
