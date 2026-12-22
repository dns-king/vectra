//! Deterministic symmetric signed INT8 reference quantization.
//! This is a numerical reference, not a quantized inference kernel.
use anyhow::{Result, ensure};

#[derive(Clone, Debug)]
pub struct SymmetricI8 {
    pub values: Vec<i8>,
    pub scale: f64,
    pub shape: Vec<usize>,
}

pub fn quantize_symmetric_i8(values: &[f32], shape: &[usize]) -> Result<SymmetricI8> {
    ensure!(!shape.is_empty(), "quantization shape is empty");
    let count = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| anyhow::anyhow!("quantization shape overflows"))?;
    ensure!(count == values.len(), "quantization shape mismatch");
    ensure!(!values.is_empty(), "quantization input is empty");
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "non-finite quantization input"
    );
    let max_abs = values.iter().map(|v| (*v as f64).abs()).fold(0.0, f64::max);
    if max_abs == 0.0 {
        return Ok(SymmetricI8 {
            values: vec![0; values.len()],
            scale: 0.0,
            shape: shape.to_vec(),
        });
    }
    let scale = max_abs / 127.0;
    let quantized = values
        .iter()
        .map(|&v| ((v as f64 / scale).round().clamp(-127.0, 127.0)) as i8)
        .collect();
    Ok(SymmetricI8 {
        values: quantized,
        scale,
        shape: shape.to_vec(),
    })
}

impl SymmetricI8 {
    pub fn reconstruct(&self) -> Vec<f32> {
        self.values
            .iter()
            .map(|&value| (value as f64 * self.scale) as f32)
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReconstructionError {
    pub max_abs: f64,
    pub mean_abs: f64,
    pub rmse: f64,
    pub relative_frobenius: Option<f64>,
    pub sqnr_db: Option<f64>,
}

pub fn reconstruction_error(
    reference: &[f32],
    reconstructed: &[f32],
) -> Result<ReconstructionError> {
    ensure!(
        !reference.is_empty() && reference.len() == reconstructed.len(),
        "reconstruction shape mismatch"
    );
    ensure!(
        reference.iter().chain(reconstructed).all(|v| v.is_finite()),
        "non-finite reconstruction value"
    );
    let mut max_abs = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut error_sum = 0.0f64;
    let mut signal_sum = 0.0f64;
    for (&a, &b) in reference.iter().zip(reconstructed) {
        let delta = a as f64 - b as f64;
        max_abs = max_abs.max(delta.abs());
        abs_sum += delta.abs();
        error_sum += delta * delta;
        signal_sum += (a as f64) * (a as f64);
    }
    let n = reference.len() as f64;
    Ok(ReconstructionError {
        max_abs,
        mean_abs: abs_sum / n,
        rmse: (error_sum / n).sqrt(),
        relative_frobenius: (signal_sum > 0.0).then(|| (error_sum / signal_sum).sqrt()),
        sqnr_db: (signal_sum > 0.0 && error_sum > 0.0)
            .then(|| 10.0 * (signal_sum / error_sum).log10()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_mixed_values() -> Result<()> {
        let zero = quantize_symmetric_i8(&[0.0; 4], &[2, 2])?;
        assert_eq!(zero.scale, 0.0);
        assert_eq!(zero.reconstruct(), [0.0; 4]);
        let zero_error = reconstruction_error(&[0.0; 4], &zero.reconstruct())?;
        assert!(zero_error.relative_frobenius.is_none());
        assert!(zero_error.sqnr_db.is_none());
        let mixed = quantize_symmetric_i8(&[-2.0, -1.0, 0.0, 2.0], &[2, 2])?;
        assert_eq!(mixed.values, [-127, -64, 0, 127]);
        let error = reconstruction_error(&[-2.0, -1.0, 0.0, 2.0], &mixed.reconstruct())?;
        assert!(error.max_abs > 0.0 && error.max_abs < 0.01);
        Ok(())
    }

    #[test]
    fn boundaries_and_extreme_values() -> Result<()> {
        let q = quantize_symmetric_i8(&[1.0, -1.0, 0.5, -0.5], &[4])?;
        assert_eq!(q.values, [127, -127, 64, -64]);
        let halves = quantize_symmetric_i8(&[127.0, 0.5, -0.5], &[3])?;
        assert_eq!(halves.values, [127, 1, -1]);
        let extreme = quantize_symmetric_i8(&[f32::MAX, -f32::MAX], &[2])?;
        assert_eq!(extreme.values, [127, -127]);
        assert!(extreme.reconstruct().iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn invalid_inputs() {
        assert!(quantize_symmetric_i8(&[1.0], &[]).is_err());
        assert!(quantize_symmetric_i8(&[1.0], &[2]).is_err());
        assert!(quantize_symmetric_i8(&[], &[0]).is_err());
        assert!(quantize_symmetric_i8(&[f32::NAN], &[1]).is_err());
        assert!(quantize_symmetric_i8(&[f32::INFINITY], &[1]).is_err());
        assert!(quantize_symmetric_i8(&[1.0], &[usize::MAX, 2]).is_err());
        assert!(reconstruction_error(&[1.0], &[]).is_err());
        assert!(reconstruction_error(&[1.0], &[f32::INFINITY]).is_err());
    }
}
