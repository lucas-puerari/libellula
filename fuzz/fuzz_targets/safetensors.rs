#![no_main]
//! A single-file safetensors model: header JSON, dtypes, shapes, offsets
//! and the tensor checks of the Qwen3 loader.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let dir = libellula_fuzz::model_dir("model.safetensors", data);
    let _ = libellula_inference::has_experts(dir);
});
