//! Ranked pair merges from a GGUF vocabulary: over bytes, after Tekken,
//! Qwen2, Qwen4, GLM-4 or GPT-4o pre-tokenization, or over characters for Gemma 4.
use regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::LazyLock;

// Keep word case boundaries, digits, punctuation, and line breaks separate.
// The final whitespace alternative's negative lookahead is handled in encode.
static TEKKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^(?:[^\r\n\p{L}\p{N}]?(?:",
        r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
        r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+)|",
        r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|(?P<spaces>\s+))"
    ))
    .expect("valid Tekken expression")
});

// Qwen2 and Qwen3 keep mixed-case words together and split off contractions.
static QWEN2: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|",
        r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|(?P<spaces>\s+))"
    ))
    .expect("valid Qwen2 expression")
});

// GLM-4 differs from Qwen2 in keeping up to three digits together.
static GLM4: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|",
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|(?P<spaces>\s+))"
    ))
    .expect("valid GLM-4 expression")
});

// Qwen4 also keeps combining marks with their word.
static QWEN4: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|",
        r"\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|(?P<spaces>\s+))"
    ))
    .expect("valid Qwen4 expression")
});

// GPT-4o keeps up to three digits together and contractions with their word.
static GPT4O: LazyLock<Regex> = LazyLock::new(|| {
    const UPPER: &str = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]";
    const LOWER: &str = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]";
    Regex::new(&format!(
        concat!(
            r"^(?:[^\r\n\p{{L}}\p{{N}}]?(?:{UPPER}*{LOWER}+|{UPPER}+{LOWER}*)",
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
            r"\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|(?P<spaces>\s+))"
        ),
        UPPER = UPPER,
        LOWER = LOWER,
    ))
    .expect("valid GPT-4o expression")
});

// Gemma 4 merges across words and only separates runs of line breaks.
static GEMMA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:\n+|[^\n]+)").expect("valid Gemma expression"));

/// What a Gemma vocabulary writes for a space.
const SPACE: char = '\u{2581}';

/// The byte of a Gemma token such as `<0x0A>`.
fn byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok())?
}

// GGUF maps bytes outside the printable ranges onto consecutive characters
// starting at U+0100. A single token can end inside a UTF-8 code point.
fn byte(symbol: char) -> Result<u8, String> {
    let n = symbol as u32;
    Ok(match n {
        33..=126 | 161..=172 | 174..=255 => n as u8,
        256..=288 => (n - 256) as u8,
        289..=322 => (n - 289 + 127) as u8,
        323 => 173,
        _ => return Err(format!("invalid GPT-2 byte symbol {symbol:?}")),
    })
}

struct Node {
    id: u32,
    prev: usize,
    next: usize,
}

#[derive(Debug)]
pub struct Tokenizer {
    pieces: &'static Regex,
    bytes: Vec<Vec<u8>>,
    single: [Option<u32>; 256],
    pairs: HashMap<(u32, u32), (usize, u32)>,
    /// Tokens by content, when a piece that is a token skips the merges.
    whole: Option<HashMap<Vec<u8>, u32>>,
    /// Tokens of one character, when merges start from characters. The
    /// bytes of a character without one become byte tokens.
    chars: Option<HashMap<char, u32>>,
}

impl Tokenizer {
    /// Use the Tekken pre-tokenizer.
    pub fn new(tokens: Vec<String>, merges: Vec<String>) -> Result<Self, String> {
        Self::with_pieces(tokens, merges, &TEKKEN)
    }

    /// Use the Qwen2 pre-tokenizer, also used by Qwen3.
    pub fn new_qwen2(tokens: Vec<String>, merges: Vec<String>) -> Result<Self, String> {
        Self::with_pieces(tokens, merges, &QWEN2)
    }

    /// Use the GPT-4o pre-tokenizer. A piece that is itself a token is
    /// encoded as that token, whatever the merges would give.
    pub fn new_gpt4o(tokens: Vec<String>, merges: Vec<String>) -> Result<Self, String> {
        Self::with_pieces(tokens, merges, &GPT4O).map(Self::prefer_whole)
    }

    /// Use the GLM-4 pre-tokenizer, with whole tokens as for GPT-4o.
    pub fn new_glm4(tokens: Vec<String>, merges: Vec<String>) -> Result<Self, String> {
        Self::with_pieces(tokens, merges, &GLM4).map(Self::prefer_whole)
    }

    /// Use the Qwen4 pre-tokenizer, with whole tokens as for GPT-4o.
    pub fn new_qwen4(tokens: Vec<String>, merges: Vec<String>) -> Result<Self, String> {
        Self::with_pieces(tokens, merges, &QWEN4).map(Self::prefer_whole)
    }

    /// Use Gemma 4's vocabulary: UTF-8 tokens with `SPACE` for spaces, byte
    /// tokens for other characters, and whole tokens for line breaks.
    pub fn new_gemma(tokens: Vec<String>, merges: Vec<String>) -> Result<Self, String> {
        let mut single = [None; 256];
        let mut chars = HashMap::new();
        let mut breaks = HashMap::new();
        for (token, id) in tokens.iter().zip(0..) {
            if token.bytes().all(|b| b == b'\n') {
                breaks.insert(token.clone().into_bytes(), id);
            }
            let mut symbols = token.chars();
            if let Some(b) = byte_token(token) {
                single[usize::from(b)] = Some(id);
            } else if let (Some(symbol), None) = (symbols.next(), symbols.next()) {
                chars.insert(symbol, id);
            }
        }
        let mut gemma = Self::build(tokens, merges, &GEMMA, |token| {
            Ok(match byte_token(token) {
                Some(b) => vec![b],
                None => token.replace(SPACE, " ").into_bytes(),
            })
        })?;
        gemma.whole = Some(breaks);
        gemma.single = single;
        gemma.chars = Some(chars);
        Ok(gemma)
    }

    fn prefer_whole(mut self) -> Self {
        self.whole = Some(self.bytes.iter().cloned().zip(0..).collect());
        self
    }

    // Vocabulary order determines token IDs. Merge order determines priority.
    fn with_pieces(
        tokens: Vec<String>,
        merges: Vec<String>,
        pieces: &'static Regex,
    ) -> Result<Self, String> {
        Self::build(tokens, merges, pieces, |token| {
            token.chars().map(byte).collect()
        })
    }

    /// `raw` gives the bytes a token stands for.
    fn build(
        tokens: Vec<String>,
        merges: Vec<String>,
        pieces: &'static Regex,
        raw: impl Fn(&str) -> Result<Vec<u8>, String>,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("empty vocabulary".into());
        }
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut single = [None; 256];
        let mut bytes = Vec::with_capacity(tokens.len());
        for (i, token) in tokens.iter().enumerate() {
            let id = i as u32;
            if token.is_empty() || id as usize != i || ids.insert(token.as_str(), id).is_some() {
                return Err("invalid or duplicate vocabulary entry".into());
            }
            let raw = raw(token)?;
            if let [b] = raw.as_slice() {
                single[usize::from(*b)] = Some(id);
            }
            bytes.push(raw);
        }

        let mut pairs = HashMap::with_capacity(merges.len());
        let lookup = |s: &str| {
            ids.get(s)
                .copied()
                .ok_or_else(|| format!("unknown BPE symbol {s:?}"))
        };
        for (rank, item) in merges.iter().enumerate() {
            let (left, right) = item.split_once(' ').ok_or("malformed BPE merge")?;
            let key = (lookup(left)?, lookup(right)?);
            let id = lookup(&format!("{left}{right}"))?;
            if pairs.insert(key, (rank, id)).is_some() {
                return Err("duplicate BPE merge".into());
            }
        }
        Ok(Self {
            pieces,
            bytes,
            single,
            pairs,
            whole: None,
            chars: None,
        })
    }

    /// Encode ordinary text. The caller supplies any BOS or instruction IDs.
    pub fn encode(&self, mut text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        while !text.is_empty() {
            let piece = self.pieces.captures(text).ok_or("unrecognized BPE input")?;
            let mut end = piece[0].len();
            if end < text.len() && piece.name("spaces").is_some() {
                // In a run of spaces before a word, keep the last space with it.
                let last = piece[0].chars().next_back().unwrap().len_utf8();
                if last < end {
                    end -= last;
                }
            }
            let raw = &text[..end];
            let words = self.whole.as_ref();
            match words.and_then(|words| words.get(raw.as_bytes())) {
                Some(&id) => ids.push(id),
                None => self.merge(raw, &mut ids)?,
            }
            text = &text[end..];
        }
        Ok(ids)
    }

    fn merge(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        // Linked indices avoid shifting a whole word on each merge. The heap
        // breaks equal ranks left to right, and stale candidates are skipped.
        let mut nodes = Vec::with_capacity(text.len());
        let mut push = |id| {
            let i = nodes.len();
            nodes.push(Node {
                id,
                prev: i.saturating_sub(1),
                next: i + 1,
            });
        };
        let byte = |b: u8| self.single[usize::from(b)].ok_or_else(|| format!("missing byte {b}"));
        if let Some(chars) = &self.chars {
            for symbol in text.chars() {
                let written = if symbol == ' ' { SPACE } else { symbol };
                if let Some(&id) = chars.get(&written) {
                    push(id);
                } else {
                    for &b in symbol.encode_utf8(&mut [0; 4]).as_bytes() {
                        push(byte(b)?);
                    }
                }
            }
        } else {
            for &b in text.as_bytes() {
                push(byte(b)?);
            }
        }
        let mut queue = BinaryHeap::new();
        let rank_at = |nodes: &[Node], i: usize| {
            let left = &nodes[i];
            self.pairs
                .get(&(left.id, nodes.get(left.next)?.id))
                .copied()
        };
        for i in 0..nodes.len() {
            if let Some((rank, _)) = rank_at(&nodes, i) {
                queue.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, i))) = queue.pop() {
            let Some((current, id)) = rank_at(&nodes, i) else {
                continue;
            };
            if rank != current {
                continue;
            }
            let prev = nodes[i].prev;
            let right = nodes[i].next;
            let next = nodes[right].next;
            nodes[i] = Node { id, prev, next };
            nodes[right].next = nodes.len();
            if next < nodes.len() {
                nodes[next].prev = i;
            }
            if prev != i
                && let Some((r, _)) = rank_at(&nodes, prev)
            {
                queue.push(Reverse((r, prev)));
            }
            if let Some((r, _)) = rank_at(&nodes, i) {
                queue.push(Reverse((r, i)));
            }
        }
        let mut i = 0;
        while i < nodes.len() {
            ids.push(nodes[i].id);
            i = nodes[i].next;
        }
        Ok(())
    }

    /// Concatenate bytes before UTF-8 conversion. A truncated final code point
    /// is shown as a replacement character.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let mut out = Vec::new();
        for &id in ids {
            let token = self
                .bytes
                .get(id as usize)
                .ok_or_else(|| format!("unknown token ID {id}"))?;
            out.extend_from_slice(token);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}
