use libellula_core::Matrix;
use std::{
    error::Error,
    fs::File,
    io::{Seek, Write},
    time::Instant,
};

const ROWS: usize = 4096;
const COLS: usize = 1024;

// Generate one row at a time, outside the timed section. Each group of four
// columns has weights [1,2,3,4] scaled by the signed row factor.
fn fixture() -> std::io::Result<File> {
    let mut file = tempfile::tempfile()?;
    let mut row = [0u8; COLS * 4];
    for r in 0..ROWS {
        let scale = (r % 17) as f32 - 8.0;
        for (c, bytes) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            bytes.copy_from_slice(&(scale * (c % 4 + 1) as f32).to_le_bytes());
        }
        file.write_all(&row)?;
    }
    file.rewind()?;
    Ok(file)
}

pub fn run(budget: usize) -> Result<(), Box<dyn Error>> {
    let matrix = Matrix::new(ROWS, COLS)?;
    let plan = matrix.plan(budget)?;
    let file = fixture()?;
    let input: Vec<_> = (0..COLS).map(|c| (c % 4 + 1) as f32).collect();
    let start = Instant::now();
    let output = libellula_cpu::matvec(plan, file, &input)?;
    let elapsed = start.elapsed();

    // Each four-column dot product contributes (1 + 4 + 9 + 16) * scale.
    for (r, &actual) in output.iter().enumerate() {
        let expected = ((r % 17) as f32 - 8.0) * 30.0 * (COLS / 4) as f32;
        assert_eq!(actual, expected, "incorrect result at row {r}");
    }
    println!("CPU matvec: {ROWS} x {COLS} f32 ({} bytes)", matrix.bytes());
    println!("Tensor budget: {budget} bytes");
    println!("Peak tensor payload: {} bytes", plan.peak_bytes());
    println!(
        "Blocks: {} (up to {} rows each)",
        plan.blocks(),
        plan.block_rows()
    );
    println!("Read + compute: {elapsed:.2?} (OS cache may apply)");
    println!("Verified {ROWS} outputs");
    Ok(())
}
