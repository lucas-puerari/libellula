//! The decoder Libellula implements: hyperparameters, one layer (attention
//! and a dense or mixture-of-experts feed-forward block) and its numerics.

pub(crate) mod config;
pub(crate) mod layer;
pub mod math;
