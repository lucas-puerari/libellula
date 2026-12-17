use libellula_core::{Matrix, WeightFormat};
use libellula_cpu::{ComputeError, Kernel, matvec, matvec_profiled};
use std::io::{Cursor, ErrorKind, Read};
use std::time::Instant;

#[test]
fn plans_two_whole_blocks_within_the_original_tensor_budget() {
    let shape = Matrix::new(9, 256).unwrap();
    for format in [
        WeightFormat::F32,
        WeightFormat::Q4_0,
        WeightFormat::Q4K,
        WeightFormat::Affine4Bf16 { group_size: 32 },
    ] {
        let row = shape.plan_for(format, 65536).unwrap().row_bytes();
        let vectors = (9 + 256) * 4;
        for capacity in 1..=10 {
            let budget = vectors + capacity * row + row - 1;
            let single = shape.plan_for(format, budget).unwrap();
            let plan = single.with_prefetch().with_prefetch();
            assert_eq!(single.buffers(), 1);
            let buffers = if (2..9).contains(&capacity) { 2 } else { 1 };
            assert_eq!(plan.buffers(), buffers);
            assert_eq!(plan.block_rows(), capacity.min(9) / buffers);
            assert_eq!(plan.blocks(), 9_usize.div_ceil(plan.block_rows()));
            assert_eq!(
                plan.peak_bytes(),
                vectors + buffers * plan.block_rows() * row
            );
            assert!(plan.peak_bytes() <= single.peak_bytes());
        }
    }
}

#[test]
fn streams_in_order_reusing_exactly_two_buffers_and_stops_before_next_tensor() {
    struct Reader {
        bytes: Cursor<Vec<u8>>,
        requests: Vec<(usize, usize)>,
    }
    impl Read for Reader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.requests.push((buf.as_ptr() as usize, buf.len()));
            self.bytes.read(buf)
        }
    }
    let data: Vec<_> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let mut reader = Reader {
        bytes: Cursor::new(data.clone()),
        requests: vec![],
    };
    let single = Matrix::new(9, 3).unwrap().plan(48 + 5 * 12).unwrap();
    let input = [1., -2., 3.];
    let expected = matvec(single, data.as_slice(), &input).unwrap();
    let plan = single.with_prefetch();
    let start = Instant::now();
    let (result, times) = matvec_profiled(plan, &mut [&mut reader], &input, Kernel::Auto).unwrap();
    let elapsed = start.elapsed();
    assert_eq!(result, expected);
    assert_eq!(matvec(plan, data.as_slice(), &input).unwrap(), expected);
    assert!(times.overlap <= times.read.min(times.compute));
    assert!(times.read + times.compute - times.overlap <= elapsed);
    assert_eq!(reader.bytes.position(), 108);
    let a = reader.requests[0].0;
    let b = reader.requests[1].0;
    assert_ne!(a, b);
    assert_eq!(
        reader.requests,
        [(a, 24), (b, 24), (a, 24), (b, 24), (a, 12)]
    );
}

#[test]
fn propagates_first_middle_and_final_read_failures_and_joins_the_worker() {
    let plan = Matrix::new(9, 3)
        .unwrap()
        .plan(48 + 4 * 12)
        .unwrap()
        .with_prefetch();
    for end in [0, 23, 24, 53, 96, 107] {
        let data = [0; 108];
        assert!(matches!(matvec(plan, &data[..end], &[1.; 3]),
            Err(ComputeError::Read(e)) if e.kind() == ErrorKind::UnexpectedEof));
    }
}

#[test]
fn affine_prefetch_keeps_three_streams_aligned_and_propagates_errors() {
    let format = WeightFormat::Affine4Bf16 { group_size: 32 };
    let plan = Matrix::new(7, 32)
        .unwrap()
        .plan_for(format, 39 * 4 + 4 * 20)
        .unwrap()
        .with_prefetch();
    let codes: Vec<_> = (1..=7).flat_map(|i| [17 * i; 16]).collect();
    let scales: Vec<_> = (1..=7)
        .flat_map(|i| (i as f32).to_le_bytes()[2..].to_vec())
        .collect();
    let biases = [0x80_u8, 0xbf].repeat(7);
    let input = [1.; 32];
    for (w, s, b) in [(112, 14, 14), (101, 14, 14), (112, 9, 14), (112, 14, 13)] {
        let out = matvec_profiled(
            plan,
            &mut [&mut &codes[..w], &mut &scales[..s], &mut &biases[..b]],
            &input,
            Kernel::Auto,
        );
        if (w, s, b) == (112, 14, 14) {
            assert_eq!(out.unwrap().0, [0., 96., 256., 480., 768., 1120., 1536.]);
        } else {
            assert!(
                matches!(out, Err(ComputeError::Read(e)) if e.kind() == ErrorKind::UnexpectedEof)
            );
        }
    }
}
