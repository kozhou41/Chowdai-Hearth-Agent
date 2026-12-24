//! CUDA inference on encoded, pre-masked AutoStone rows.

mod engine;
mod ffi;
mod manifest;

pub use engine::{Engine, Model, Operation, Pending, Precision, Prepared};
pub use ffi::Stats;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
