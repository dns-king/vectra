//! Isolated Q8_0 feasibility probe for representative BERT projection shapes.
use anyhow::{Result, ensure};
use candle_core::{
    Device, Module, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn timed(mut run: impl FnMut() -> Result<Tensor>, repetitions: usize) -> Result<Vec<f64>> {
    for _ in 0..3 {
        black_box(run()?);
    }
    let mut samples = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        let start = Instant::now();
        black_box(run()?);
        samples.push(start.elapsed().as_secs_f64() * 1_000.0);
    }
    Ok(samples)
}

fn compare(reference: &Tensor, candidate: &Tensor) -> Result<(f64, f64)> {
    let a = reference.flatten_all()?.to_vec1::<f32>()?;
    let b = candidate.flatten_all()?.to_vec1::<f32>()?;
    ensure!(a.len() == b.len(), "matmul output shape mismatch");
    let mut max_abs = 0f64;
    let (mut dot, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(&b) {
        ensure!(x.is_finite() && y.is_finite(), "non-finite matmul output");
        max_abs = max_abs.max((x as f64 - y as f64).abs());
        dot += x as f64 * y as f64;
        aa += (x as f64).powi(2);
        bb += (y as f64).powi(2);
    }
    ensure!(aa > 0.0 && bb > 0.0, "zero matmul output norm");
    Ok((max_abs, dot / (aa.sqrt() * bb.sqrt())))
}

fn run_shape(m: usize, k: usize, n: usize) -> Result<()> {
    ensure!(k.is_multiple_of(32), "Q8_0 requires 32-element blocks");
    let device = Device::Cpu;
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32 * 0.037).sin() * 0.13) + ((i % 17) as f32 - 8.0) * 0.002)
        .collect();
    let activations: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32 * 0.019).cos() * 0.4) + ((i % 13) as f32 - 6.0) * 0.01)
        .collect();
    let weight = Tensor::from_vec(weights, (n, k), &device)?;
    let input = Tensor::from_vec(activations, (m, k), &device)?;
    let start = Instant::now();
    let quantized = QTensor::quantize(&weight, GgmlDType::Q8_0)?;
    let quantize_ms = start.elapsed().as_secs_f64() * 1000.0;
    let stored_bytes = quantized.storage_size_in_bytes();
    let start = Instant::now();
    let reconstructed = quantized.dequantize(&device)?;
    let dequantize_ms = start.elapsed().as_secs_f64() * 1000.0;
    let qmatmul = QMatMul::from_qtensor(quantized)?;
    ensure!(
        matches!(qmatmul, QMatMul::QTensor(_)),
        "Q8_0 fell back to F32 weights"
    );
    let f32_result = input.matmul(&weight.t()?)?;
    let reconstructed_result = input.matmul(&reconstructed.t()?)?;
    let quantized_result = qmatmul.forward(&input)?;
    let (reconstruction_max_abs, reconstruction_cosine) =
        compare(&f32_result, &reconstructed_result)?;
    let (quantized_max_abs, quantized_cosine) = compare(&f32_result, &quantized_result)?;
    let f32_ms = timed(|| Ok(input.matmul(&weight.t()?)?), 12)?;
    let reconstructed_ms = timed(|| Ok(input.matmul(&reconstructed.t()?)?), 12)?;
    let q8_ms = timed(|| Ok(qmatmul.forward(&input)?), 12)?;
    println!(
        "{}",
        json!({
            "shape": {"m":m,"k":k,"n":n},
            "format":"Q8_0","device":"cpu","execution":"QMatMul::QTensor",
            "f32_weight_bytes": n*k*std::mem::size_of::<f32>(),
            "q8_stored_bytes":stored_bytes,
            "quantize_ms":quantize_ms,"dequantize_ms":dequantize_ms,
            "reconstructed_f32":{"max_abs":reconstruction_max_abs,"cosine":reconstruction_cosine,"latency_ms":reconstructed_ms},
            "quantized_kernel":{"max_abs":quantized_max_abs,"cosine":quantized_cosine,"latency_ms":q8_ms},
            "f32":{"latency_ms":f32_ms},
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    if std::env::args().len() > 1 {
        for arg in std::env::args().skip(1) {
            let m = arg.parse::<usize>()?;
            ensure!((1..=4096).contains(&m), "expected 1..4096 rows");
            for (k, n) in [(1536, 384), (384, 384), (384, 1536)] {
                run_shape(m, k, n)?;
            }
        }
        return Ok(());
    }

    for &(m, k, n) in &[
        (1, 384, 384),
        (64, 384, 384),
        (1, 384, 1536),
        (64, 384, 1536),
        (1, 1536, 384),
        (64, 1536, 384),
    ] {
        run_shape(m, k, n)?;
    }
    Ok(())
}
