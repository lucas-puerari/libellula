use libellula_bench::{Samples, measure, peak_rss_bytes};

#[test]
fn uses_nearest_rank_on_unsorted_samples_without_losing_order() {
    let v: Vec<_> = (1..=20).rev().collect();
    let result = Samples::from_ns(v.clone()).unwrap();
    assert_eq!(result.elapsed_ns, v);
    assert_eq!((result.p50_ns, result.p95_ns), (10, 19));
    assert_eq!(result.effective_gbps(100), 10.);
    assert_eq!(result.logical_gflops(5, 20), 20.);
    let odd = Samples::from_ns(vec![100, 4, 3]).unwrap();
    assert_eq!((odd.p50_ns, odd.p95_ns), (4, 100));
    assert_eq!(Samples::from_ns(vec![0]).unwrap().p50_ns, 1);
    assert!(Samples::from_ns(vec![]).is_err());
}

#[test]
fn verifies_every_call_and_discards_warmup_latencies() {
    let mut calls = 0;
    let mut checks = 0;
    let result = measure(
        2,
        3,
        &mut || {
            calls += 1;
            Ok(vec![calls as f32])
        },
        &mut |out| {
            checks += 1;
            assert_eq!(out, [checks as f32]);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!((calls, checks, result.elapsed_ns.len()), (5, 5, 3));
    assert!(result.p95_ns >= result.p50_ns);
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    assert!(peak_rss_bytes().unwrap() > 0);
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    assert_eq!(peak_rss_bytes(), None);
}

#[test]
fn rejects_empty_or_excessive_runs_and_propagates_failures() {
    for (warmup, runs) in [(0, 0), (usize::MAX, 1), (0, 100001)] {
        assert!(measure(warmup, runs, &mut || panic!(), &mut |_| panic!()).is_err());
    }
    assert!(measure(0, 1, &mut || Err("read".into()), &mut |_| panic!()).is_err());
    assert!(measure(1, 1, &mut || Ok(vec![]), &mut |_| Err("incorrect".into())).is_err());
}

#[test]
fn rejects_mismatched_results() {
    let v = [1., -2.];
    assert!(libellula_bench::verify_exact(&v, &v).is_ok());
    assert!(libellula_bench::verify_exact(&v, &[1., 2.]).is_err());
    assert!(libellula_bench::verify_exact(&v, &[1.]).is_err());
}
