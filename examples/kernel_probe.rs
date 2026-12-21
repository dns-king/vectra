//! Isolated CPU kernel probe. No implementation here is used by VECTRA inference.

use anyhow::{Result, ensure};
use candle_core::{Device, Storage, Tensor};
use serde_json::json;
use std::{hint::black_box, time::Instant};
use vectra::{cpu, masked_mean, normalize_l2};

fn timed(run: &mut impl FnMut() -> Result<()>, iterations: usize) -> Result<f64> {
    let start = Instant::now();
    for _ in 0..iterations {
        run()?;
    }
    Ok(start.elapsed().as_nanos() as f64 / iterations as f64)
}

fn paired_samples(
    mut reference: impl FnMut() -> Result<()>,
    mut candidate: impl FnMut() -> Result<()>,
    iterations: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut reference_ns = Vec::with_capacity(4);
    let mut candidate_ns = Vec::with_capacity(4);
    for block in 0..4 {
        for _ in 0..100 {
            reference()?;
            candidate()?;
        }
        if block % 2 == 0 {
            reference_ns.push(timed(&mut reference, iterations)?);
            candidate_ns.push(timed(&mut candidate, iterations)?);
        } else {
            candidate_ns.push(timed(&mut candidate, iterations)?);
            reference_ns.push(timed(&mut reference, iterations)?);
        }
    }
    Ok((reference_ns, candidate_ns))
}

fn fused_binary_mean(
    hidden: &[f32],
    mask: &[u32],
    batch: usize,
    tokens: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    ensure!(
        hidden.len() == batch * tokens * dim && mask.len() == batch * tokens,
        "shape mismatch"
    );
    let mut output = vec![0f32; batch * dim];
    for b in 0..batch {
        let mut count = 0u32;
        for t in 0..tokens {
            match mask[b * tokens + t] {
                0 => continue,
                1 => count += 1,
                _ => anyhow::bail!("non-binary mask"),
            }
            let row = &hidden[(b * tokens + t) * dim..(b * tokens + t + 1) * dim];
            let out = &mut output[b * dim..(b + 1) * dim];
            for (dst, src) in out.iter_mut().zip(row) {
                *dst += src;
            }
        }
        ensure!(count > 0, "empty attention mask");
        for value in &mut output[b * dim..(b + 1) * dim] {
            *value /= count as f32;
        }
    }
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_avx2_inner(values: &mut [f32]) -> Result<()> {
    use std::arch::x86_64::*;
    let len = values.len();
    let mut i = 0;
    let mut sum = 0f64;
    // SAFETY: runtime dispatch checks AVX2. Every 4-wide load/store is guarded by
    // i + 4 <= len, uses unaligned operations, and all pointers stay in values.
    unsafe {
        let mut acc = _mm256_setzero_pd();
        while i + 4 <= len {
            let x = _mm256_cvtps_pd(_mm_loadu_ps(values.as_ptr().add(i)));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(x, x));
            i += 4;
        }
        let mut lanes = [0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
        sum += lanes.iter().sum::<f64>();
    }
    for &value in &values[i..] {
        sum += (value as f64) * (value as f64);
    }
    let norm = sum.sqrt();
    ensure!(
        norm > 0.0 && norm.is_finite(),
        "zero or invalid embedding norm"
    );
    i = 0;
    // SAFETY: same checked feature and in-bounds unaligned accesses as above.
    unsafe {
        let divisor = _mm256_set1_pd(norm);
        while i + 4 <= len {
            let x = _mm256_cvtps_pd(_mm_loadu_ps(values.as_ptr().add(i)));
            let result = _mm256_cvtpd_ps(_mm256_div_pd(x, divisor));
            _mm_storeu_ps(values.as_mut_ptr().add(i), result);
            i += 4;
        }
    }
    for value in &mut values[i..] {
        *value = (*value as f64 / norm) as f32;
    }
    Ok(())
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn normalize_avx2_inner(_values: &mut [f32]) -> Result<()> {
    anyhow::bail!("AVX2 probe is implemented only for x86-64")
}

fn normalize_avx2(values: &mut [f32]) -> Result<()> {
    ensure!(!values.is_empty(), "empty embedding");
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "non-finite embedding value"
    );
    #[cfg(target_arch = "x86_64")]
    {
        ensure!(cpu::detect().avx2, "AVX2 unavailable");
        // SAFETY: AVX2 was checked for this process before entering the function.
        unsafe { normalize_avx2_inner(values) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    anyhow::bail!("AVX2 unavailable on this architecture")
}

fn main() -> Result<()> {
    let features = cpu::detect();
    println!(
        "{}",
        json!({"probe":"cpu", "architecture":features.architecture,
        "logical_processors":features.logical_processors, "sse2":features.sse2,
        "sse41":features.sse41, "avx":features.avx, "avx2":features.avx2, "fma":features.fma})
    );

    for dim in [7, 8, 15, 16, 31, 32, 128, 384, 768, 1024, 1536] {
        let input: Vec<f32> = (0..dim)
            .map(|i| ((i * 17 % 101) as f32 - 50.) / 31.)
            .collect();
        let mut reference = input.clone();
        normalize_l2(&mut reference)?;
        if features.avx2 && cfg!(target_arch = "x86_64") {
            let mut avx2 = input.clone();
            normalize_avx2(&mut avx2)?;
            let max_abs_error = reference
                .iter()
                .zip(&avx2)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let mut scratch_reference = input.clone();
            let mut scratch_avx2 = input.clone();
            let (reference_ns, avx2_ns) = paired_samples(
                || {
                    scratch_reference.copy_from_slice(&input);
                    normalize_l2(black_box(&mut scratch_reference))?;
                    black_box(&scratch_reference);
                    Ok(())
                },
                || {
                    scratch_avx2.copy_from_slice(&input);
                    // SAFETY: AVX2 was detected once before this benchmark loop.
                    unsafe { normalize_avx2_inner(black_box(&mut scratch_avx2))? };
                    black_box(&scratch_avx2);
                    Ok(())
                },
                10_000,
            )?;
            println!(
                "{}",
                json!({"probe":"normalization", "dimension":dim,
                "reference_ns":reference_ns, "avx2_ns":avx2_ns,
                "max_abs_error":max_abs_error, "copy_included":true, "allocation_included":false})
            );
        }
    }

    for (batch, tokens, dim) in [(1, 32, 384), (4, 128, 384), (8, 512, 384)] {
        let data: Vec<f32> = (0..batch * tokens * dim)
            .map(|i| ((i * 13 % 97) as f32 - 48.) / 53.)
            .collect();
        let mask: Vec<u32> = (0..batch * tokens)
            .map(|i| if i % tokens < tokens * 3 / 4 { 1 } else { 0 })
            .collect();
        let hidden = Tensor::from_vec(data.clone(), (batch, tokens, dim), &Device::Cpu)?;
        let attention = Tensor::from_vec(mask.clone(), (batch, tokens), &Device::Cpu)?;
        let expected = masked_mean(&hidden, &attention)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let actual = fused_binary_mean(&data, &mask, batch, tokens, dim)?;
        let max_abs_error = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let (candle_ns, fused_ns) = paired_samples(
            || {
                black_box(
                    masked_mean(&hidden, &attention)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                );
                Ok(())
            },
            || {
                let (storage, layout) = hidden.storage_and_layout();
                ensure!(layout.is_contiguous(), "hidden tensor is not contiguous");
                let Storage::Cpu(cpu_storage) = &*storage else {
                    anyhow::bail!("CPU storage required")
                };
                let values = cpu_storage.as_slice::<f32>()?;
                black_box(fused_binary_mean(values, &mask, batch, tokens, dim)?);
                Ok(())
            },
            200,
        )?;
        println!(
            "{}",
            json!({"probe":"pooling", "batch":batch, "tokens":tokens,
            "dimension":dim, "candle_ns":candle_ns, "fused_ns":fused_ns,
            "max_abs_error":max_abs_error, "allocation_included":true})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_normalization_matches_reference_boundaries() -> Result<()> {
        if !cpu::detect().avx2 || !cfg!(target_arch = "x86_64") {
            return Ok(());
        }
        for dim in [1, 3, 4, 7, 8, 15, 31, 32, 384, 385, 1536] {
            let mut reference: Vec<f32> = (0..dim)
                .map(|i| ((i * 13 % 37) as f32 - 18.0) * 1e-8)
                .collect();
            let mut optimized = reference.clone();
            normalize_l2(&mut reference)?;
            normalize_avx2(&mut optimized)?;
            for (a, b) in reference.iter().zip(optimized) {
                assert!((a - b).abs() <= 1e-7, "dimension {dim}");
            }
        }
        for input in [
            vec![f32::MAX, -f32::MAX, 1.0, -1.0, 3.0],
            vec![f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-30, -1e-30, 2e-30],
        ] {
            let mut reference = input.clone();
            let mut optimized = input;
            normalize_l2(&mut reference)?;
            normalize_avx2(&mut optimized)?;
            for (a, b) in reference.iter().zip(optimized) {
                assert!((a - b).abs() <= 1e-7);
            }
        }
        for values in [vec![0.0; 8], vec![f32::NAN; 8], vec![f32::INFINITY; 8]] {
            assert!(normalize_avx2(&mut values.clone()).is_err());
        }
        Ok(())
    }

    #[test]
    fn fused_pooling_validates_binary_mask_and_shape() -> Result<()> {
        assert_eq!(
            fused_binary_mean(&[1., 2., 3., 4.], &[1, 0], 1, 2, 2)?,
            vec![1., 2.]
        );
        assert!(fused_binary_mean(&[1., 2.], &[0], 1, 1, 2).is_err());
        assert!(fused_binary_mean(&[1., 2.], &[2], 1, 1, 2).is_err());
        assert!(fused_binary_mean(&[1.], &[1], 1, 1, 2).is_err());
        Ok(())
    }
}
