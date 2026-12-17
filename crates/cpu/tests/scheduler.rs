use libellula_core::{Matrix, PlanError, WeightFormat};
use libellula_cpu::{ComputeError, IoPolicy, IoScheduler, Kernel, Timings};
use std::io::{Cursor, ErrorKind};
use std::time::Duration;

fn scheduler(policy: IoPolicy, capacity: usize) -> IoScheduler {
    IoScheduler::new(
        Matrix::new(9, 3).unwrap(),
        WeightFormat::F32,
        48 + capacity * 12,
        policy,
    )
    .unwrap()
}

fn us(n: u64) -> Duration {
    Duration::from_micros(n)
}

fn record(s: &mut IoScheduler, elapsed: u64, read: u64, compute: u64, overlap: u64) {
    s.observe(
        us(elapsed),
        Timings {
            read: us(read),
            compute: us(compute),
            overlap: us(overlap),
        },
    );
}

fn pair(s: &mut IoScheduler, elapsed: u64, overlap: u64) {
    assert_eq!(s.next_plan().buffers(), 1);
    record(s, 100, 30, 65, 0);
    assert_eq!(s.next_plan().buffers(), 2);
    record(s, elapsed, 28, 62, overlap);
}

#[test]
fn respects_memory_limits_and_explicit_modes() {
    assert!(matches!(
        IoScheduler::new(
            Matrix::new(9, 3).unwrap(),
            WeightFormat::F32,
            59,
            IoPolicy::Adaptive
        ),
        Err(PlanError::Budget { required: 60 })
    ));
    for (mode, capacity, buffers) in [
        (IoPolicy::Sequential, 5, 1),
        (IoPolicy::Prefetch, 5, 2),
        (IoPolicy::Prefetch, 1, 1),
        (IoPolicy::Adaptive, 1, 1),
        (IoPolicy::Adaptive, 9, 1),
    ] {
        let mut s = scheduler(mode, capacity);
        for _ in 0..100 {
            assert_eq!(s.next_plan().buffers(), buffers);
            assert!(s.next_plan().peak_bytes() <= 48 + capacity * 12);
            record(&mut s, 100, 30, 65, 0);
        }
    }
}

#[test]
fn ignores_one_outlier_and_reconsiders_the_choice_in_both_directions() {
    let mut s = scheduler(IoPolicy::Adaptive, 5);
    pair(&mut s, 80, 20);
    assert_eq!(s.preferred_plan().buffers(), 1);
    pair(&mut s, 140, 10);
    pair(&mut s, 85, 15);
    assert_eq!(s.preferred_plan().buffers(), 2);
    for _ in 0..64 {
        assert_eq!(s.next_plan().buffers(), 2);
        assert_eq!(s.next_plan().peak_bytes(), 96);
        record(&mut s, 110, 30, 65, 15);
    }
    pair(&mut s, 120, 25);
    pair(&mut s, 100, 25);
    assert_eq!(s.preferred_plan().buffers(), 1);
    for _ in 0..64 {
        assert_eq!(s.next_plan().buffers(), 1);
        assert_eq!(s.next_plan().peak_bytes(), 108);
        record(&mut s, 100, 30, 65, 0);
    }
    pair(&mut s, 80, 20);
    pair(&mut s, 80, 20);
    assert_eq!(s.preferred_plan().buffers(), 2);
}

#[test]
fn rejects_noise_unexplained_gains_and_overhead_even_when_reads_overlap() {
    for (elapsed, overlap) in [(97, 20), (92, 0), (93, 3), (110, 25)] {
        let mut s = scheduler(IoPolicy::Adaptive, 4);
        pair(&mut s, elapsed, overlap);
        pair(&mut s, elapsed, overlap);
        assert_eq!(s.preferred_plan().buffers(), 1);
        record(&mut s, 100, 30, 65, 0);
        assert_eq!(s.next_plan().buffers(), 1);
    }
}

#[test]
fn avoids_trials_if_either_phase_is_too_short() {
    let mut s = scheduler(IoPolicy::Adaptive, 4);
    for (io, cpu) in [(3, 95), (90, 2)] {
        record(&mut s, 100, io, cpu, 0);
        assert_eq!(s.next_plan().buffers(), 1);
    }
    record(&mut s, 100, 30, 65, 0);
    assert_eq!(s.next_plan().buffers(), 1);
}

#[test]
fn each_call_consumes_one_projection_and_failed_trials_do_not_advance() {
    let mut s = scheduler(IoPolicy::Adaptive, 5);
    let mut data = Cursor::new(2.0_f32.to_le_bytes().repeat(27 * 2 + 1));
    let input = [1., 2., 3.];
    for run in 1..=2 {
        // Replay a baseline when needed to exercise a trial without relying
        // on this machine's clock or the cost of reading from a Cursor.
        if s.next_plan().buffers() == 1 {
            record(&mut s, 100, 30, 65, 0);
        }
        assert_eq!(s.next_plan().buffers(), 2);
        let short = &mut &[0; 31][..];
        assert!(matches!(
            s.execute(&mut [short], &input, Kernel::Auto),
            Err(ComputeError::Read(e)) if e.kind() == ErrorKind::UnexpectedEof
        ));
        assert_eq!(s.next_plan().buffers(), 2);
        let (actual, _) = s.execute(&mut [&mut data], &input, Kernel::Auto).unwrap();
        assert_eq!(actual, [12.; 9]);
        assert_eq!(data.position(), run * 108);
    }
}
