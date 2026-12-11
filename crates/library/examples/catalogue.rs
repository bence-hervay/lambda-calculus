//! Prints the catalogue of components: name, type and size of each.
//!
//! ```sh
//! cargo run -p lambda-library --example catalogue
//! ```

use lambda_library::{Catalogue, Library};

fn main() {
    let (library, components) = Library::standard();
    print!("{}", Catalogue::new(&library, &components));
}
