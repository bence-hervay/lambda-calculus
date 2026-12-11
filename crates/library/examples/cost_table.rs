//! Prints the table of measured costs that the documentation of
//! `lambda_library::cost` includes.
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md
//! ```

use lambda_library::Library;
use lambda_library::cost::CostTable;

fn main() {
    let (mut library, components) = Library::standard();
    match CostTable::standard(&mut library, &components) {
        Ok(table) => print!("{table}"),
        Err(error) => {
            eprintln!("the cost table could not be measured: {error}");
            std::process::exit(1);
        }
    }
}
