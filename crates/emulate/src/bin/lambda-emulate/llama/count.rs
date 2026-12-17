//! How the tables of the llama commands write a count.

/// A count, short: three digits after the point and an exponent.
pub fn short(count: f64) -> String {
    format!("{count:.3e}")
}
