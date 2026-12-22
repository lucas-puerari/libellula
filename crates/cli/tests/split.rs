mod support;

use libellula_gguf::{Index, Tensor};
use std::fs;
use std::io::Cursor;
use std::ops::Range;
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn run(path: &Path, success: bool) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .arg("generate")
        .arg(path)
        .args(["--ids", "1,2,3,4,5,6,7,0,1,3,5,7", "--max-tokens", "6"])
        .output()
        .unwrap();
    let msg = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert_eq!(out.status.success(), success, "{msg}");
    msg
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// A GGUF part with the `split.*` settings and some F32 tensors of `model`.
/// The first part keeps the model's metadata.
fn part(model: &[u8], no: u16, count: u16, total: i32, tensors: &[&Tensor]) -> Vec<u8> {
    let first = &Index::read(&mut Cursor::new(model)).unwrap().tensors[0].name;
    let mut record = Vec::new();
    string(&mut record, first);
    let end = model.windows(record.len()).position(|w| w == record);
    let pairs = u64::from_le_bytes(model[16..24].try_into().unwrap());
    let (meta, pairs) = if no == 0 {
        (&model[24..end.unwrap()], pairs)
    } else {
        (&[][..], 0)
    };
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((pairs + 3).to_le_bytes());
    out.extend(meta);
    for (key, kind, value) in [
        ("split.no", 2u32, &no.to_le_bytes()[..]),
        ("split.count", 2, &count.to_le_bytes()),
        ("split.tensors.count", 5, &total.to_le_bytes()),
    ] {
        string(&mut out, key);
        out.extend(kind.to_le_bytes());
        out.extend(value);
    }
    let mut data = Vec::new();
    for t in tensors {
        data.resize(data.len().next_multiple_of(32), 0);
        string(&mut out, &t.name);
        out.extend((t.dimensions.len() as u32).to_le_bytes());
        out.extend(t.dimensions.iter().flat_map(|d| d.to_le_bytes()));
        out.extend(0u32.to_le_bytes());
        out.extend((data.len() as u64).to_le_bytes());
        data.extend(&model[t.offset as usize..(t.offset + t.bytes) as usize]);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend(data);
    out
}

#[test]
fn a_split_model_generates_what_the_single_file_generates() {
    // Dense and with experts, whose tensors land in different parts.
    for case in ["dense", "split"] {
        let file = support::model(&format!("gemma4:{case}"));
        let model = fs::read(file.path()).unwrap();
        let index = Index::read(&mut Cursor::new(&model)).unwrap();
        let tensors: Vec<_> = index.tensors.iter().collect();
        let n = tensors.len();
        let ids = |out: &str| {
            let lines = out
                .lines()
                .filter(|l| l.contains("IDs") || l.contains("logits"));
            lines.collect::<Vec<_>>().join("\n")
        };
        let expected = ids(&run(file.path(), true));
        // The first part may hold only metadata.
        for cuts in [&[0, n / 2, n][..], &[0, 0, n], &[0, 5, 20, n]] {
            let dir = TempDir::new().unwrap();
            let count = cuts.len() as u16 - 1;
            for (no, cut) in cuts.windows(2).enumerate() {
                let bytes = part(&model, no as u16, count, n as i32, &tensors[cut[0]..cut[1]]);
                let name = format!("m-{:05}-of-{count:05}.gguf", no + 1);
                fs::write(dir.path().join(name), bytes).unwrap();
            }
            let first = dir.path().join(format!("m-00001-of-{count:05}.gguf"));
            assert_eq!(ids(&run(&first, true)), expected, "{case} {cuts:?}");
        }
    }
}

#[test]
fn rejects_wrong_missing_and_inconsistent_parts() {
    let file = support::model("gemma4:dense");
    let model = fs::read(file.path()).unwrap();
    let index = Index::read(&mut Cursor::new(&model)).unwrap();
    let tensors: Vec<_> = index.tensors.iter().collect();
    let n = tensors.len();
    // The second part: its number, count and tensors.
    let check = |second: Option<(u16, u16, Range<usize>)>, open: &str, expected: &str| {
        let dir = TempDir::new().unwrap();
        let first = part(&model, 0, 2, n as i32, &tensors[..5]);
        fs::write(dir.path().join("m-00001-of-00002.gguf"), &first).unwrap();
        fs::write(dir.path().join("renamed.gguf"), &first).unwrap();
        if let Some((no, count, range)) = second {
            let bytes = part(&model, no, count, n as i32, &tensors[range]);
            fs::write(dir.path().join("m-00002-of-00002.gguf"), bytes).unwrap();
        }
        let out = run(&dir.path().join(open), false);
        assert!(out.contains(expected), "{expected}: {out}");
    };
    let first = "m-00001-of-00002.gguf";
    check(None, first, "m-00002-of-00002.gguf: ");
    check(
        Some((1, 2, 5..n)),
        "m-00002-of-00002.gguf",
        "by its first part",
    );
    check(Some((1, 2, 5..n)), "renamed.gguf", "by its first part");
    check(Some((0, 2, 5..n)), first, "not part 2 of 2");
    check(Some((1, 3, 5..n)), first, "not part 2 of 2");
    check(Some((1, 2, 4..n)), first, "duplicate tensor name");
    check(Some((1, 2, 6..n)), first, "number of tensors it declares");
}
