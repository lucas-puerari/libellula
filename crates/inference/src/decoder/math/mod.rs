//! CPU primitives for one token of a dense decoder.

mod attention;
mod ffn;
mod norm;
mod rope;

pub use attention::{KvCache, attend_batch};
pub(crate) use ffn::sigmoid;
pub use ffn::{route, swiglu};
pub use norm::rms_norm;
pub(crate) use norm::rms_norm_heads;
pub use rope::rope;
pub(crate) use rope::{RopeLayout, rotate};
