// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use constraint_diffusion::{project, Frame};
    let frame = Frame::uniform(4, 1.0, 0.05, 1e-9).unwrap();
    let x = project(&[0.7, 0.1, 0.1, 0.1], &frame).unwrap();
    assert!((x.iter().sum::<f64>() - 1.0).abs() < 1e-9);
}
