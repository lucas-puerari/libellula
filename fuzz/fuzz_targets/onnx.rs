#![no_main]
//! An ONNX Runtime GenAI model: the protobuf reader, graph wiring and
//! initializer checks.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let dir = libellula_fuzz::model_dir("model.onnx", data);
    let _ = libellula_inference::has_experts(dir);
});
