#![no_main]
//! The GGUF index and model metadata reader. Any input may be refused, but
//! none may panic, hang or allocate without bound.

use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    let _ = libellula_gguf::Index::read_model(&mut Cursor::new(data));
});
