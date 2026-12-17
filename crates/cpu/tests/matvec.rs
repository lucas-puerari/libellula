use libellula_core::Matrix;
use libellula_cpu::{ComputeError, matvec};
use std::io::{Cursor, ErrorKind, Read};

#[test]
fn matches_a_resident_reference_for_every_block_size() {
    let matrix = Matrix::new(37, 13).unwrap();
    let weights: Vec<f32> = (0..37 * 13).map(|i| (i % 23) as f32 * 0.25 - 2.0).collect();
    let input: Vec<f32> = (0..13).map(|i| i as f32 - 5.5).collect();
    let expected: Vec<f32> = (0..37)
        .map(|r| {
            let mut sum = 0.0;
            for c in 0..13 {
                sum += weights[r * 13 + c] * input[c];
            }
            sum
        })
        .collect();
    let bytes: Vec<u8> = weights.into_iter().flat_map(f32::to_le_bytes).collect();
    for rows in 1..=37 {
        let plan = matrix.plan(4 * (37 + 13 + rows * 13)).unwrap();
        assert_eq!(matvec(plan, bytes.as_slice(), &input).unwrap(), expected);
    }
}

#[test]
fn bounds_reads_and_leaves_the_following_tensor_untouched() {
    let plan = Matrix::new(5, 3).unwrap().plan(56).unwrap();
    struct Source {
        data: Cursor<[u8; 64]>,
        reads: Vec<usize>,
    }
    impl Read for Source {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.reads.push(buf.len());
            self.data.read(buf)
        }
    }
    let mut source = Source {
        data: Cursor::new([0; 64]),
        reads: Vec::new(),
    };
    matvec(plan, &mut source, &[1.0; 3]).unwrap();
    assert_eq!(source.reads, [24, 24, 12]);
    assert_eq!(source.data.position(), 60);
}

#[test]
fn rejects_bad_inputs_and_reports_truncated_weights() {
    let plan = Matrix::new(5, 3).unwrap().plan(56).unwrap();
    let data = [0; 59];
    assert!(matches!(
        matvec(plan, &data[..], &[1.0; 2]),
        Err(ComputeError::InputLength {
            expected: 3,
            actual: 2
        })
    ));
    assert!(
        matches!(matvec(plan, &data[..], &[1.0; 3]), Err(ComputeError::Read(e)) if e.kind() == ErrorKind::UnexpectedEof)
    );
}
