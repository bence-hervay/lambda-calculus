//! Prints the tables of measured costs that the documentation of
//! `lambda_library::cost` includes.
//!
//! What the machine does, which is regenerated when the machine changes:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md
//! ```
//!
//! What normal order does, which only a change to a definition can move:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table normal-order \
//!     > crates/library/src/cost/normal_order.md
//! ```

use lambda_library::StandardLibrary;
use lambda_library::cost::{CostColumns, CostTable};

fn main() {
    let columns = match std::env::args().nth(1) {
        None => CostColumns::Machine,
        Some(name) => match name.parse() {
            Ok(columns) => columns,
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        },
    };
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    match CostTable::standard(&mut library, &components) {
        Ok(table) => print!("{}", table.documented(columns)),
        Err(error) => {
            eprintln!("the cost table could not be measured: {error}");
            std::process::exit(1);
        }
    }
}
