//! CPU primitives for one token of a dense decoder.

mod attention;
mod ffn;
mod norm;
mod rope;

pub(crate) use attention::dot;
pub use attention::{KvCache, attend_batch};
pub use ffn::{gelu_glu, route, route_sigmoid, swiglu};
pub(crate) use ffn::{sigmoid, silu};
pub use norm::rms_norm;
pub(crate) use norm::rms_norm_heads;
pub use rope::rope;
pub(crate) use rope::{RopeLayout, rotate};
