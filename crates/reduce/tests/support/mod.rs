//! Helpers shared by the integration tests of the reduction engines.
//!
//! | module            | contents                                                   |
//! |-------------------|------------------------------------------------------------|
//! | [`describe`]      | terms as text for failure messages, whatever their size    |
//! | [`machines`]      | the machine configurations every result must hold under    |
//! | [`small_stack`]   | running a test where host recursion fails loudly           |
//! | [`specification`] | the specification's verdict on a term of a store           |
//! | [`values`]        | what the weak strategies call finished                     |

// Each test file is a crate of its own and uses its own part of this module.
#![allow(dead_code)]

pub mod describe;
pub mod machines;
pub mod small_stack;
pub mod specification;
pub mod values;
