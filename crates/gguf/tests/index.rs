use libellula_gguf::{Dtype, Index};
use std::io::{Cursor, Read};

fn header(tensors: u64, pairs: u64) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(tensors.to_le_bytes());
    v.extend(pairs.to_le_bytes());
    v
}

fn text(v: &mut Vec<u8>, value: &str) {
    v.extend((value.len() as u64).to_le_bytes());
    v.extend(value.as_bytes());
}

fn key(v: &mut Vec<u8>, name: &str, kind: u32) {
    text(v, name);
    v.extend(kind.to_le_bytes());
}

fn descriptor(v: &mut Vec<u8>, name: &str, shape: &[u64], dtype: u32, offset: u64) {
    text(v, name);
    v.extend((shape.len() as u32).to_le_bytes());
    for d in shape {
        v.extend(d.to_le_bytes());
    }
    v.extend(dtype.to_le_bytes());
    v.extend(offset.to_le_bytes());
}

fn parse(v: &[u8]) -> std::io::Result<Index> {
    Index::read(&mut Cursor::new(v))
}

#[test]
fn streams_a_non_square_f32_tensor_to_cpu_without_crossing_its_boundary() {
    let mut v = header(2, 3);
    key(&mut v, "general.architecture", 8);
    text(&mut v, "llama");
    key(&mut v, "general.name", 8);
    text(&mut v, "Test");
    key(&mut v, "general.alignment", 4);
    v.extend(64u32.to_le_bytes());
    descriptor(&mut v, "other", &[256, 2], 12, 64);
    descriptor(&mut v, "weights", &[3, 2], 0, 0);
    let start = v.len().next_multiple_of(64);
    v.resize(start, 0);
    for f in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
        v.extend(f.to_le_bytes());
    }
    v.resize(start + 64 + 288, 0xff);
    let mut source = Cursor::new(v);
    let model = Index::read(&mut source).unwrap();
    assert!(source.position() <= start as u64);
    assert_eq!(model.name.as_deref(), Some("Test"));
    assert_eq!(model.architecture.as_deref(), Some("llama"));
    assert_eq!(model.data_start, start as u64);
    let tensor = &model.tensors[0];
    assert_eq!(tensor.name, "weights");
    assert_eq!(tensor.dtype, Dtype::F32);
    let mut reader = tensor.reader(&mut source).unwrap();
    let plan = libellula_core::Matrix::new(2, 3).unwrap().plan(32).unwrap();
    let result = libellula_cpu::matvec(plan, &mut reader, &[2.0, 1.0, -1.0]).unwrap();
    assert_eq!(result, [1.0, 7.0]);
    assert_eq!(reader.read(&mut [0]).unwrap(), 0);
    assert_eq!(source.position(), start as u64 + 24);
    let other = &model.tensors[1];
    assert_eq!(other.offset, start as u64 + 64);
    assert_eq!(other.dtype, Dtype::Q4K);
    assert_eq!(other.bytes, 288);
}

#[test]
fn skips_tokenizer_arrays_and_fixed_width_metadata() {
    let mut v = header(1, 6);
    for (kind, len) in [(7, 1), (3, 2), (6, 4), (12, 8)] {
        key(&mut v, &format!("key{kind}"), kind);
        v.extend(vec![0; len]);
    }
    key(&mut v, "tokenizer.ggml.tokens", 9);
    v.extend(8u32.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    text(&mut v, "zero");
    text(&mut v, "one");
    key(&mut v, "description", 8);
    text(&mut v, "hello");
    descriptor(&mut v, "test", &[32], 2, 0);
    v.resize(v.len().next_multiple_of(32) + 18, 0);
    let index = parse(&v).unwrap();
    assert_eq!(index.alignment, 32);
    assert_eq!(index.tensors[0].bytes, 18);
}

#[test]
fn rejects_malformed_headers_metadata_and_lengths() {
    let mut invalid = vec![header(1_000_001, 0), header(0, u64::MAX)];
    let mut version = header(0, 0);
    version[4] = 2;
    invalid.push(version);
    for (name, kind, payload) in [
        ("general.name", 0, vec![]),
        ("general.alignment", 4, 3u32.to_le_bytes().to_vec()),
        ("other", 99, vec![]),
        ("other", 8, u64::MAX.to_le_bytes().to_vec()),
        ("other", 8, 123u64.to_le_bytes().to_vec()),
        (
            "other",
            9,
            [12u32.to_le_bytes().as_slice(), &u64::MAX.to_le_bytes()].concat(),
        ),
    ] {
        let mut v = header(0, 1);
        key(&mut v, name, kind);
        v.extend(payload);
        invalid.push(v);
    }
    let mut v = header(0, 1);
    v.extend(u64::MAX.to_le_bytes());
    invalid.push(v);
    let mut v = header(0, 1);
    v.extend(1u64.to_le_bytes());
    v.push(0xff);
    invalid.push(v);
    for v in invalid {
        assert!(parse(&v).is_err(), "{v:?}");
    }
}

#[test]
fn rejects_bad_shapes_unknown_types_and_offsets() {
    for (shape, dtype, offset) in [
        (vec![], 0, 0),
        (vec![0], 0, 0),
        (vec![1; 5], 0, 0),
        (vec![255, 256], 12, 0),
        (vec![u64::MAX, 2], 0, 0),
        (vec![1], 999, 0),
        (vec![1], 0, 1),
        (vec![1], 0, u64::MAX - 31),
        (vec![1], 0, 2048),
    ] {
        let mut v = header(1, 0);
        descriptor(&mut v, "w", &shape, dtype, offset);
        v.resize(256, 0);
        assert!(parse(&v).is_err());
    }
    for (second, offset) in [("w", 64), ("b", 32)] {
        let mut v = header(2, 0);
        descriptor(&mut v, "w", &[16], 0, 0);
        descriptor(&mut v, second, &[1], 0, offset);
        v.resize(256, 0);
        assert!(parse(&v).is_err());
    }
}

#[test]
fn rejects_every_truncated_prefix_of_a_tensor_file() {
    let mut v = header(1, 0);
    descriptor(&mut v, "w", &[2, 3], 0, 0);
    v.resize(v.len().next_multiple_of(32) + 24, 0);
    assert!(parse(&v).is_ok());
    for n in 0..v.len() {
        assert!(parse(&v[..n]).is_err(), "prefix {n}");
    }
}

#[test]
fn limits_nested_metadata_arrays() {
    for n in [2, 8, 9] {
        let mut v = header(0, 1);
        key(&mut v, "array", 9);
        for i in 1..=n {
            let dtype: u32 = if i == n { 4 } else { 9 };
            v.extend(dtype.to_le_bytes());
            v.extend(1u64.to_le_bytes());
        }
        v.extend(42u32.to_le_bytes());
        assert_eq!(parse(&v).is_ok(), n <= 8);
    }
}

#[test]
fn reads_model_settings_in_any_order_without_touching_tensor_payloads() {
    let mut v = header(1, 19);
    key(&mut v, "custom.embedding_length", 4);
    v.extend(4_u32.to_le_bytes());
    key(&mut v, "custom.rope.freq_base", 6);
    v.extend(10000_f32.to_le_bytes());
    for (name, value) in [
        ("custom.rope.scaling.type", "yarn"),
        ("tokenizer.ggml.pre", "tekken"),
        ("tokenizer.ggml.model", "gpt2"),
        ("general.architecture", "custom"),
        ("tokenizer.chat_template", "ignored"),
    ] {
        key(&mut v, name, 8);
        text(&mut v, value);
    }
    for (name, values) in [
        ("tokenizer.ggml.tokens", &["a", "b", "ab"][..]),
        ("tokenizer.ggml.merges", &["a b"][..]),
    ] {
        key(&mut v, name, 9);
        v.extend(8_u32.to_le_bytes());
        v.extend((values.len() as u64).to_le_bytes());
        for value in values {
            text(&mut v, value);
        }
    }
    for (name, id) in [
        ("tokenizer.ggml.bos_token_id", 1_u32),
        ("tokenizer.ggml.eos_token_id", 2),
    ] {
        key(&mut v, name, 4);
        v.extend(id.to_le_bytes());
    }
    key(&mut v, "tokenizer.ggml.add_bos_token", 7);
    v.push(1);
    key(&mut v, "split.count", 2);
    v.extend(3_u16.to_le_bytes());
    key(&mut v, "split.tensors.count", 5);
    v.extend(70000_i32.to_le_bytes());
    key(&mut v, "tokenizer.ggml.token_type", 9);
    v.extend(5_u32.to_le_bytes());
    v.extend(3_u64.to_le_bytes());
    v.extend([0; 12]);
    key(&mut v, "custom.pattern", 9);
    v.extend(7_u32.to_le_bytes());
    v.extend(3_u64.to_le_bytes());
    v.extend([1, 0, 1]);
    key(&mut v, "custom.ignored", 9);
    v.extend(6_u32.to_le_bytes());
    v.extend(1_u64.to_le_bytes());
    v.extend(1_f32.to_le_bytes());
    key(&mut v, "custom.ratios", 9);
    v.extend(5_u32.to_le_bytes());
    v.extend(2_u64.to_le_bytes());
    v.extend([4_u32, 0].iter().flat_map(|x| x.to_le_bytes()));
    key(&mut v, "custom.multipliers", 9);
    v.extend(10_u32.to_le_bytes());
    v.extend(1_u64.to_le_bytes());
    v.extend(23703573157769_u64.to_le_bytes());
    descriptor(&mut v, "tok", &[4, 3], 0, 0);
    v.resize(v.len().next_multiple_of(32) + 48, 0);

    let mut source = Cursor::new(&v);
    let (index, settings) = Index::read_model(&mut source).unwrap();
    assert!(source.position() <= index.data_start);
    assert_eq!(index.architecture.as_deref(), Some("custom"));
    assert_eq!(
        index.tensors[0].offset,
        parse(&v).unwrap().tensors[0].offset
    );
    assert_eq!(settings.integers["custom.embedding_length"], 4);
    assert_eq!(settings.integers["tokenizer.ggml.bos_token_id"], 1);
    assert_eq!(settings.integers["tokenizer.ggml.eos_token_id"], 2);
    assert_eq!(settings.integers["tokenizer.ggml.add_bos_token"], 1);
    assert_eq!(settings.integers["split.count"], 3);
    assert_eq!(settings.integers["split.tensors.count"], 70000);
    assert_eq!(settings.floats["custom.rope.freq_base"], 10000.);
    assert_eq!(settings.strings["custom.rope.scaling.type"], "yarn");
    assert_eq!(settings.strings["tokenizer.ggml.pre"], "tekken");
    assert_eq!(settings.strings["tokenizer.ggml.model"], "gpt2");
    assert!(!settings.strings.contains_key("tokenizer.chat_template"));
    assert_eq!(settings.arrays["custom.pattern"], [1, 0, 1]);
    assert_eq!(settings.arrays["custom.ratios"], [4, 0]);
    assert!(!settings.arrays.contains_key("custom.ignored"));
    assert_eq!(settings.arrays["custom.multipliers"], [23703573157769]);
    assert_eq!(settings.tokens, ["a", "b", "ab"]);
    assert_eq!(settings.merges, ["a b"]);
    for len in 0..v.len() {
        assert!(Index::read_model(&mut Cursor::new(&v[..len])).is_err());
    }
}

#[test]
fn rejects_invalid_setting_types_duplicates_and_large_tables() {
    for (name, kind, payload) in [
        ("tokenizer.ggml.add_bos_token", 4, vec![0; 4]),
        ("tokenizer.ggml.add_bos_token", 7, vec![2]),
        ("tokenizer.ggml.eos_token_id", 7, vec![1]),
        ("tokenizer.ggml.pre", 4, vec![0; 4]),
        ("tokenizer.ggml.tokens", 8, vec![0; 8]),
        (
            "tokenizer.ggml.merges",
            9,
            [4_u32.to_le_bytes().as_slice(), &0_u64.to_le_bytes()].concat(),
        ),
        (
            "tokenizer.ggml.tokens",
            9,
            [8_u32.to_le_bytes().as_slice(), &1_000_001_u64.to_le_bytes()].concat(),
        ),
        (
            "tokenizer.ggml.merges",
            9,
            [
                8_u32.to_le_bytes().as_slice(),
                &1_u64.to_le_bytes(),
                &65536_u64.to_le_bytes(),
            ]
            .concat(),
        ),
    ] {
        let mut v = header(0, 1);
        key(&mut v, name, kind);
        v.extend(payload);
        let err = Index::read_model(&mut Cursor::new(&v)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }
    let mut v = header(0, 2);
    for kind in [4, 6] {
        key(&mut v, "a.setting", kind);
        v.extend([0; 4]);
    }
    assert!(Index::read_model(&mut Cursor::new(&v)).is_err());

    let mut v = header(0, 1);
    key(&mut v, "tokenizer.ggml.tokens", 9);
    v.extend(8_u32.to_le_bytes());
    v.extend(1_u64.to_le_bytes());
    v.extend(1_u64.to_le_bytes());
    v.push(0xff);
    assert!(parse(&v).is_ok());
    assert!(Index::read_model(&mut Cursor::new(&v)).is_err());
}

#[test]
fn every_ggml_type_parses_and_displays_under_its_ggml_name() {
    // (ggml type id, name, elements per block).
    let types = [
        (0, Dtype::F32, "F32", 1),
        (1, Dtype::F16, "F16", 1),
        (30, Dtype::Bf16, "BF16", 1),
        (2, Dtype::Q4_0, "Q4_0", 32),
        (3, Dtype::Q4_1, "Q4_1", 32),
        (6, Dtype::Q5_0, "Q5_0", 32),
        (7, Dtype::Q5_1, "Q5_1", 32),
        (8, Dtype::Q8_0, "Q8_0", 32),
        (9, Dtype::Q8_1, "Q8_1", 32),
        (10, Dtype::Q2K, "Q2_K", 256),
        (11, Dtype::Q3K, "Q3_K", 256),
        (12, Dtype::Q4K, "Q4_K", 256),
        (13, Dtype::Q5K, "Q5_K", 256),
        (14, Dtype::Q6K, "Q6_K", 256),
        (15, Dtype::Q8K, "Q8_K", 256),
    ];
    for (id, dtype, name, block) in types {
        let mut v = header(1, 0);
        descriptor(&mut v, "t", &[block], id, 0);
        v.resize(v.len().next_multiple_of(32) + 512, 0);
        let index = parse(&v).unwrap();
        assert_eq!(index.tensors[0].dtype, dtype);
        assert_eq!(dtype.to_string(), name);
    }
    assert_eq!(Dtype::Affine.to_string(), "AFFINE");
}
