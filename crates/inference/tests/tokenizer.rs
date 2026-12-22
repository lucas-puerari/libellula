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
fn gpt4o_keeps_three_digits_contractions_and_whole_tokens() {
    let strings = |ts: &[&str]| ts.iter().map(|t| t.to_string()).collect();
    let t = Tokenizer::new_gpt4o(
        strings(&[
            "a", "B", "'", "s", "1", "Ġ", "12", "111", "aB", "'s", "a's", "s1",
        ]),
        strings(&["1 2", "' s", "a B", "s 1"]),
    );
    // "12" needs a token "2": a merge of unknown symbols is an error.
    assert!(t.is_err());
    let t = Tokenizer::new_gpt4o(
        strings(&["a", "B", "'", "s", "1", "Ġ", "111", "aB", "'s", "a's", "s1"]),
        strings(&["' s", "a B", "s 1"]),
    )
    .unwrap();
    // No merge builds "111" or "a's": whole pieces win. Four digits split
    // after three, and "aB" splits where the case rises.
    assert_eq!(t.encode("1111").unwrap(), [6, 4]);
    assert_eq!(t.encode("a's1").unwrap(), [9, 4]);
    assert_eq!(t.encode("aB").unwrap(), [0, 1]);
    assert_eq!(t.encode("B's").unwrap(), [1, 8]);
    assert_eq!(t.encode("a  a").unwrap(), [0, 5, 5, 0]);
}

#[test]
fn qwen4_keeps_combining_marks_with_their_word() {
    // The two bytes of the combining acute accent, and "a" with it whole.
    let tokens = ["a", "Ì", "ģ", "1", "'", "s", "aÌģ", "'s"];
    let t = Tokenizer::new_qwen4(tokens.map(String::from).to_vec(), Vec::new()).unwrap();
    assert_eq!(t.encode("a\u{301}").unwrap(), [6]);
    assert_eq!(t.encode("a's11").unwrap(), [0, 7, 3, 3]);
}

#[test]
fn gemma_merges_characters_across_words_and_falls_back_to_bytes() {
    let tokens = [
        "a", "b", "▁", "▁a", "a▁a", "\n", "\n\n", "<0x0A>", "<0xC3>", "<0xA8>", "<0x5>", "<0xZZ>",
    ];
    let merges = ["▁ a", "a ▁a"];
    let strings = |ts: &[&str]| ts.iter().map(|t| t.to_string()).collect();
    let t = Tokenizer::new_gemma(strings(&tokens), strings(&merges)).unwrap();
    // "a a" is one token although it spans two words.
    let text = "a ab\n\n b\nè";
    let ids = t.encode(text).unwrap();
    assert_eq!(ids, [4, 1, 6, 2, 1, 5, 8, 9]);
    assert_eq!(t.decode(&ids).unwrap(), text);
    // Three line breaks have no token of their own and no merge.
    assert_eq!(t.encode("\n\n\n").unwrap(), [5, 5, 5]);
    // Neither "c" nor its byte is in the vocabulary.
    assert!(t.encode("c").is_err());
    assert!(Tokenizer::new_gemma(Vec::new(), Vec::new()).is_err());
}

#[test]
fn glm4_keeps_three_digits_and_mixed_case_words_together() {
    let tokens = ["a", "B", "1", "aB", "111", "'", "s", "'s"];
    let t = Tokenizer::new_glm4(tokens.map(String::from).to_vec(), Vec::new()).unwrap();
    assert_eq!(t.encode("aB1111").unwrap(), [3, 4, 2]);
    assert_eq!(t.encode("a's").unwrap(), [0, 7]);
}
