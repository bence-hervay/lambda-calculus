//! Prints the catalogue of components: family, group, name and type of
//! each, and its size both spliced and linked. The standard components are
//! followed by a generated group, the tuples of three fields.
//!
//! ```sh
//! cargo run -p lambda-library --example catalogue
//! ```
//!
//! With the argument `text` it prints the definitions of every group
//! instead, as they are loaded:
//!
//! ```sh
//! cargo run -p lambda-library --example catalogue text
//! ```

use lambda_library::{Catalogue, ComponentGroup, StandardLibrary, Tuples};

fn main() {
    let text = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("text") => true,
        Some(other) => {
            eprintln!("unknown argument `{other}`; the only one is `text`");
            std::process::exit(2);
        }
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let mut groups = components.listing();
    match Tuples::<3>::load(&mut library) {
        Ok(triples) => groups.push(triples.listed()),
        Err(error) => {
            eprintln!("the tuples of three fields do not load: {error}");
            std::process::exit(1);
        }
    }
    let catalogue = Catalogue::new(&mut library, &groups);
    if text {
        for group in &groups {
            let source = catalogue.source(group.family, group.group).expect("a listed group");
            println!("-- {}\n\n{}", source.label, source.text);
        }
    } else {
        print!("{catalogue}");
    }
}
