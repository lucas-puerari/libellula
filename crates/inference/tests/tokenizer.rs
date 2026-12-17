use libellula_inference::tokenizer::Tokenizer;

fn make(tokens: &[&str], merges: &[&str]) -> Result<Tokenizer, String> {
    let strings = |ts: &[&str]| ts.iter().map(|t| t.to_string()).collect();
    Tokenizer::new(strings(tokens), strings(merges))
}

#[test]
fn ranked_merges_revisit_both_neighbors_and_invalidate_stale_pairs() {
    let t = make(
        &["a", "b", "c", "d", "ab", "bc", "abc", "cd", "abcd", "aa"],
        &["b c", "a b", "c d", "a bc", "abc d", "a a"],
    )
    .unwrap();
    assert_eq!(t.encode("abcd").unwrap(), [8]);
    assert_eq!(t.encode("aaa").unwrap(), [9, 0]);
    assert_eq!(t.encode("abcab").unwrap(), [6, 4]);
    assert_eq!(t.decode(&[6, 4]).unwrap(), "abcab");
    assert_eq!(t.encode("").unwrap(), Vec::<u32>::new());
    assert_eq!(t.decode(&[]).unwrap(), "");
}

#[test]
fn tekken_keeps_digits_case_and_whitespace_boundaries() {
    let t = make(
        &[
            "Ġ", "a", "A", "2", "Ċ", "!", "Ġa", "aA", "22", "ĠĠ", "ĊĠ", "Ġ!", "!Ċ", "Ġ2", "aa",
        ],
        &[
            "a A", "2 2", "Ġ Ġ", "Ċ Ġ", "Ġ a", "Ġ !", "! Ċ", "Ġ 2", "a a",
        ],
    )
    .unwrap();
    assert_eq!(t.encode("  aA 22").unwrap(), [0, 6, 2, 0, 3, 3]);
    assert_eq!(t.encode("   a  ").unwrap(), [9, 6, 9]);
    assert_eq!(t.encode("a!\n a").unwrap(), [1, 12, 6]);
    assert_eq!(t.encode("a\n a").unwrap(), [1, 4, 6]);
    assert_eq!(t.encode(" !").unwrap(), [11]);
    assert_eq!(t.encode(&"a".repeat(8192)).unwrap(), vec![14; 4096]);
}

#[test]
fn qwen2_keeps_mixed_case_and_splits_contractions_and_digits() {
    let tokens = [
        "a", "A", "'", "S", "2", "Ġ", "aA", "'S", "'Sa", "22", "Ġa", "ĠĠ",
    ];
    let merges = ["a A", "' S", "'S a", "2 2", "Ġ a", "Ġ Ġ"];
    let t = Tokenizer::new_qwen2(
        tokens.map(String::from).into(),
        merges.map(String::from).into(),
    )
    .unwrap();
    let text = "aA'Sa 22   a";
    let ids = t.encode(text).unwrap();
    assert_eq!(ids, [6, 7, 0, 5, 4, 4, 11, 10]);
    assert_eq!(t.decode(&ids).unwrap(), text);
}

#[test]
fn multibyte_text_is_reassembled_before_decoding() {
    let t = make(&["Ā", "Ã", "©", "Â", "Ń", "Ł", "Ġ", "Ċ"], &[]).unwrap();
    let text = "\0é \u{AD}\u{9F}\n";
    let ids = t.encode(text).unwrap();
    assert_eq!(ids, [0, 1, 2, 6, 3, 4, 3, 5, 7]);
    assert_eq!(t.decode(&ids).unwrap(), text);
    assert_eq!(t.decode(&[1]).unwrap(), "�");
    assert!(t.decode(&[99]).is_err());
    assert!(t.encode("b").is_err());
}

#[test]
fn rejects_broken_vocabularies_and_merge_tables() {
    for entries in [&[][..], &[""], &["a", "a"], &["€"]] {
        assert!(make(entries, &[]).is_err());
    }
    for merges in [&["ab"][..], &["a x"], &["a a"], &["a b", "a b"]] {
        assert!(make(&["a", "b", "ab"], merges).is_err());
    }
}

#[test]
#[ignore = "set LIBELLULA_MODEL to a local Ministral 3 3B or Qwen3 0.6B GGUF"]
fn model_prompt_ids_and_byte_roundtrip() {
    let file = std::fs::File::open(std::env::var_os("LIBELLULA_MODEL").unwrap()).unwrap();
    let (_, metadata) =
        libellula_gguf::Index::read_model(&mut std::io::BufReader::new(file)).unwrap();
    // Prompt IDs from llama.cpp without additional control tokens.
    const MINISTRAL: &[(&str, &[u32])] = &[
        (
            "The chemical symbol for gold is",
            &[1784, 11883, 9501, 1394, 10634, 1395],
        ),
        ("La capitale italiana è", &[3453, 40694, 42110, 4847]),
        (
            "1, 2, 3,",
            &[1049, 1044, 1032, 1050, 1044, 1032, 1051, 1044],
        ),
        ("Hello", &[22177]),
    ];
    const QWEN3: &[(&str, &[u32])] = &[
        (
            "The chemical symbol for gold is",
            &[785, 11483, 7735, 369, 6623, 374],
        ),
        ("La capitale italiana è", &[8747, 60410, 1574, 88359, 11422]),
        (
            "你好 世界 12345",
            &[108386, 220, 99489, 220, 16, 17, 18, 19, 20],
        ),
        (
            "Привет мир! مرحبًا",
            &[53645, 26991, 8178, 137144, 0, 128707, 126381, 127837],
        ),
        (
            "It'sHello  aaB  22   ",
            &[2132, 594, 9707, 220, 29009, 33, 220, 220, 17, 17, 262],
        ),
        (
            "Città, XYZ, 東京.\n\n  Ça va? 🛠️\t\r\n",
            &[
                34, 1442, 6362, 11, 71089, 11, 60596, 109, 46553, 382, 220, 131098, 11164, 30,
                11162, 249, 254, 30543, 4474,
            ],
        ),
    ];
    let (t, prompts) = match metadata.strings["tokenizer.ggml.pre"].as_str() {
        "tekken" => (Tokenizer::new(metadata.tokens, metadata.merges), MINISTRAL),
        "qwen2" => (
            Tokenizer::new_qwen2(metadata.tokens, metadata.merges),
            QWEN3,
        ),
        unknown => panic!("unrecognized pre-tokenizer {unknown}"),
    };
    let t = t.unwrap();
    for &(prompt, expected) in prompts {
        assert_eq!(t.encode(prompt).unwrap(), expected);
        assert_eq!(t.decode(expected).unwrap(), prompt);
    }
    let text = "Città, XYZ, 東京.\n\n  Ça va? 🛠️\t\r\n";
    assert_eq!(t.decode(&t.encode(text).unwrap()).unwrap(), text);
}
