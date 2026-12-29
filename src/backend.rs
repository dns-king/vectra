// SPDX-License-Identifier: MIT OR Apache-2.0
//! Experimental transformer execution backends for the two pinned BERT checkpoints.
//!
//! The controlled implementation follows the operation order in Candle 0.11.1's
//! `models::bert` (Apache-2.0/MIT), with explicit access to its linear projections.
//! It remains opt-in; the original Candle BERT is the default.

use anyhow::{Result, ensure};
use candle_core::{
    D, DType, Module, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};
use candle_nn::{Embedding, LayerNorm, Linear, VarBuilder, embedding, layer_norm, linear};
use candle_transformers::models::bert::{BertModel, Config, HiddenAct};
use std::time::Instant;
#[derive(Debug, Default, serde::Serialize)]
pub struct Trace {
    pub batch: usize,
    pub sequence: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub embedding_ms: f64,
    pub layers: Vec<Layer>,
}
#[derive(Debug, Default, serde::Serialize)]
pub struct Layer {
    pub index: usize,
    pub inclusive_ms: f64,
    pub ms: std::collections::BTreeMap<&'static str, f64>,
}
struct Clock<'a> {
    row: Option<&'a mut Layer>,
    last: Option<Instant>,
}
impl Clock<'_> {
    fn lap(&mut self, key: &'static str) {
        if let (Some(r), Some(t)) = (&mut self.row, self.last) {
            r.ms.insert(key, t.elapsed().as_secs_f64() * 1000.);
            self.last = Some(Instant::now());
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BackendLoadMetrics {
    pub quantized_projection_count: usize,
    pub q8_weight_bytes: usize,
    pub weight_conversion_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendKind {
    #[default]
    Candle,
    ControlledF32,
    ControlledQ8Contraction,
}

impl BackendKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Candle => "candle-f32",
            Self::ControlledF32 => "controlled-f32",
            Self::ControlledQ8Contraction => "controlled-q8-contraction",
        }
    }
}

pub(crate) enum BackendModel {
    Candle(BertModel),
    Controlled(ControlledBert),
}

impl BackendModel {
    pub(crate) fn load(vb: VarBuilder, config: &Config, kind: BackendKind) -> Result<Self> {
        match kind {
            BackendKind::Candle => Ok(Self::Candle(BertModel::load(vb, config)?)),
            BackendKind::ControlledF32 | BackendKind::ControlledQ8Contraction => {
                Ok(Self::Controlled(ControlledBert::load(vb, config, kind)?))
            }
        }
    }

    pub(crate) fn forward(
        &self,
        ids: &Tensor,
        types: &Tensor,
        mask: &Tensor,
        trace: Option<&mut Trace>,
    ) -> Result<Tensor> {
        Ok(match self {
            Self::Candle(model) => model.forward(ids, types, Some(mask))?,
            Self::Controlled(model) => model.forward(ids, types, mask, trace)?,
        })
    }

    pub(crate) fn load_metrics(&self) -> BackendLoadMetrics {
        match self {
            Self::Candle(_) => BackendLoadMetrics::default(),
            Self::Controlled(model) => model.load_metrics,
        }
    }
}

enum Projection {
    F32(Linear),
    Q8 {
        matmul: QMatMul,
        bias: Tensor,
        out_dim: usize,
        storage_bytes: usize,
        conversion_ms: f64,
    },
}

impl Projection {
    fn load(vb: VarBuilder, input: usize, output: usize, quantize: bool) -> Result<Self> {
        if !quantize {
            return Ok(Self::F32(linear(input, output, vb)?));
        }
        let weight = vb.get((output, input), "weight")?;
        let bias = vb.get(output, "bias")?;
        let start = Instant::now();
        let quantized = QTensor::quantize(&weight, GgmlDType::Q8_0)?;
        let conversion_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let storage_bytes = quantized.storage_size_in_bytes();
        let matmul = QMatMul::from_qtensor(quantized)?;
        ensure!(
            matches!(matmul, QMatMul::QTensor(_)),
            "Q8_0 execution fell back to F32"
        );
        Ok(Self::Q8 {
            matmul,
            bias,
            out_dim: output,
            storage_bytes,
            conversion_ms,
        })
    }

    fn add_load_metrics(&self, metrics: &mut BackendLoadMetrics) {
        if let Self::Q8 {
            storage_bytes,
            conversion_ms,
            ..
        } = self
        {
            metrics.quantized_projection_count += 1;
            metrics.q8_weight_bytes += storage_bytes;
            metrics.weight_conversion_ms += conversion_ms;
        }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Self::F32(layer) => layer.forward(xs)?,
            Self::Q8 {
                matmul,
                bias,
                out_dim,
                ..
            } => {
                let (batch, sequence, input) = xs.dims3()?;
                let flat = xs.reshape((batch * sequence, input))?;
                let output = matmul
                    .forward(&flat)?
                    .reshape((batch, sequence, *out_dim))?;
                output.broadcast_add(bias)?
            }
        })
    }
}

struct Attention {
    query: Projection,
    key: Projection,
    value: Projection,
    output: Projection,
    output_norm: LayerNorm,
    heads: usize,
    head_size: usize,
}

impl Attention {
    fn load(vb: VarBuilder, config: &Config) -> Result<Self> {
        let size = config.hidden_size;
        let self_vb = vb.pp("self");
        let out_vb = vb.pp("output");
        Ok(Self {
            query: Projection::load(self_vb.pp("query"), size, size, false)?,
            key: Projection::load(self_vb.pp("key"), size, size, false)?,
            value: Projection::load(self_vb.pp("value"), size, size, false)?,
            output: Projection::load(out_vb.pp("dense"), size, size, false)?,
            output_norm: layer_norm(size, config.layer_norm_eps, out_vb.pp("LayerNorm"))?,
            heads: config.num_attention_heads,
            head_size: size / config.num_attention_heads,
        })
    }

    fn head_view(&self, x: Tensor) -> Result<Tensor> {
        let (batch, sequence, _) = x.dims3()?;
        Ok(x.reshape((batch, sequence, self.heads, self.head_size))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    fn forward(&self, input: &Tensor, extended_mask: &Tensor, c: &mut Clock) -> Result<Tensor> {
        let q = self.head_view(self.query.forward(input)?)?;
        c.lap("query_head");
        let k = self.head_view(self.key.forward(input)?)?;
        c.lap("key_head");
        let v = self.head_view(self.value.forward(input)?)?;
        c.lap("value_head");
        let scores = q.matmul(&k.t()?)?;
        c.lap("scores");
        let scores = (scores / (self.head_size as f64).sqrt())?;
        let scores = scores.broadcast_add(extended_mask)?;
        c.lap("scale_mask");
        let probabilities = candle_nn::ops::softmax(&scores, D::Minus1)?;
        c.lap("softmax");
        let context = probabilities.matmul(&v)?;
        c.lap("value_matmul");
        let context = context.transpose(1, 2)?.contiguous()?;
        let context = context.flatten_from(D::Minus2)?;
        c.lap("merge_heads");
        let projected = self.output.forward(&context)?;
        c.lap("attention_output");
        let result = self.output_norm.forward(&(projected + input)?)?;
        c.lap("attention_norm");
        Ok(result)
    }
}

struct EncoderLayer {
    attention: Attention,
    expansion: Projection,
    contraction: Projection,
    output_norm: LayerNorm,
    activation: HiddenAct,
}

impl EncoderLayer {
    fn load(vb: VarBuilder, config: &Config, kind: BackendKind) -> Result<Self> {
        let size = config.hidden_size;
        let intermediate = config.intermediate_size;
        let intermediate_vb = vb.pp("intermediate");
        let output_vb = vb.pp("output");
        Ok(Self {
            attention: Attention::load(vb.pp("attention"), config)?,
            expansion: Projection::load(intermediate_vb.pp("dense"), size, intermediate, false)?,
            contraction: Projection::load(
                output_vb.pp("dense"),
                intermediate,
                size,
                kind == BackendKind::ControlledQ8Contraction,
            )?,
            output_norm: layer_norm(size, config.layer_norm_eps, output_vb.pp("LayerNorm"))?,
            activation: config.hidden_act,
        })
    }

    fn forward(&self, input: &Tensor, mask: &Tensor, c: &mut Clock) -> Result<Tensor> {
        let attention = self.attention.forward(input, mask, c)?;
        let expanded = self.expansion.forward(&attention)?;
        c.lap("expansion");
        let activated = match self.activation {
            HiddenAct::Gelu => expanded.gelu_erf()?,
            HiddenAct::GeluApproximate => expanded.gelu()?,
            HiddenAct::Relu => expanded.relu()?,
        };
        c.lap("activation");
        let contracted = self.contraction.forward(&activated)?;
        c.lap("contraction");
        let output = self.output_norm.forward(&(contracted + &attention)?)?;
        c.lap("ffn_norm");
        Ok(output)
    }
}

pub(crate) struct ControlledBert {
    words: Embedding,
    positions: Embedding,
    token_types: Embedding,
    embedding_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
    hidden_size: usize,
    load_metrics: BackendLoadMetrics,
}

impl ControlledBert {
    fn load(vb: VarBuilder, config: &Config, kind: BackendKind) -> Result<Self> {
        ensure!(
            config.num_attention_heads > 0
                && config
                    .hidden_size
                    .is_multiple_of(config.num_attention_heads),
            "unsupported attention geometry"
        );
        ensure!(
            config.hidden_size == 384 && config.intermediate_size == 1536,
            "controlled backend supports only the two pinned 384-dimensional BERT checkpoints"
        );
        let vb = if vb.contains_tensor("bert") {
            vb.pp("bert")
        } else {
            vb
        };
        let embeddings = vb.pp("embeddings");
        let words = embedding(
            config.vocab_size,
            config.hidden_size,
            embeddings.pp("word_embeddings"),
        )?;
        let positions = embedding(
            config.max_position_embeddings,
            config.hidden_size,
            embeddings.pp("position_embeddings"),
        )?;
        let token_types = embedding(
            config.type_vocab_size,
            config.hidden_size,
            embeddings.pp("token_type_embeddings"),
        )?;
        let embedding_norm = layer_norm(
            config.hidden_size,
            config.layer_norm_eps,
            embeddings.pp("LayerNorm"),
        )?;
        let layers = (0..config.num_hidden_layers)
            .map(|i| EncoderLayer::load(vb.pp(format!("encoder.layer.{i}")), config, kind))
            .collect::<Result<Vec<_>>>()?;
        let mut load_metrics = BackendLoadMetrics::default();
        for layer in &layers {
            layer.contraction.add_load_metrics(&mut load_metrics);
        }
        Ok(Self {
            words,
            positions,
            token_types,
            embedding_norm,
            layers,
            hidden_size: config.hidden_size,
            load_metrics,
        })
    }

    fn forward(
        &self,
        ids: &Tensor,
        types: &Tensor,
        mask: &Tensor,
        trace: Option<&mut Trace>,
    ) -> Result<Tensor> {
        let mut trace = trace;
        let start = trace.as_ref().map(|_| Instant::now());
        let (batch, sequence) = ids.dims2()?;
        ensure!(
            types.dims2()? == (batch, sequence) && mask.dims2()? == (batch, sequence),
            "controlled BERT input shape mismatch"
        );
        let positions = Tensor::new(&(0..sequence as u32).collect::<Vec<_>>()[..], ids.device())?;
        let embeddings = (self.words.forward(ids)? + self.token_types.forward(types)?)?;
        let embeddings = embeddings.broadcast_add(&self.positions.forward(&positions)?)?;
        let mut hidden = self.embedding_norm.forward(&embeddings)?;
        let mask = mask.unsqueeze(1)?.unsqueeze(1)?.to_dtype(DType::F32)?;
        let extended = (mask.ones_like()? - &mask)?.broadcast_mul(
            &Tensor::try_from(f32::MIN)?
                .to_device(mask.device())?
                .to_dtype(DType::F32)?,
        )?;
        if let (Some(t), Some(start)) = (trace.as_deref_mut(), start) {
            t.embedding_ms = start.elapsed().as_secs_f64() * 1000.;
            t.batch = batch;
            t.sequence = sequence;
            t.hidden = self.hidden_size;
            t.intermediate = 1536;
        }
        for (index, layer) in self.layers.iter().enumerate() {
            let row = trace.as_mut().and_then(|t| {
                t.layers.push(Layer {
                    index,
                    ..Default::default()
                });
                t.layers.last_mut()
            });
            let begin = row.as_ref().map(|_| Instant::now());
            let mut clock = Clock { row, last: begin };
            hidden = layer.forward(&hidden, &extended, &mut clock)?;
            if let (Some(t), Some(start)) = (clock.row, begin) {
                t.inclusive_ms = start.elapsed().as_secs_f64() * 1000.;
            }
            ensure!(
                hidden.dims3()? == (batch, sequence, self.hidden_size),
                "controlled BERT layer shape mismatch"
            );
        }
        Ok(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::{BackendKind, BackendModel};
    use anyhow::{Result, ensure};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarBuilder;
    use candle_transformers::models::bert::Config;
    use std::path::PathBuf;
    use tokenizers::{Tokenizer, TruncationParams};

    #[test]
    fn backend_identity() {
        assert_eq!(BackendKind::default(), BackendKind::Candle);
        assert_eq!(BackendKind::Candle.name(), "candle-f32");
        assert_eq!(
            BackendKind::ControlledQ8Contraction.name(),
            "controlled-q8-contraction"
        );
    }

    fn parity(variable: &str, pad: u32, max_tokens: usize) -> Result<()> {
        let directory = PathBuf::from(std::env::var(variable)?);
        let config: Config =
            serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        let mut tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!("tokenizer: {error}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_tokens,
                ..Default::default()
            }))
            .map_err(|error| anyhow::anyhow!("truncation: {error}"))?;
        let long = "machine learning and local inference ".repeat(max_tokens);
        let inputs = ["A short sentence.", long.as_str(), "Ένα σύντομο κείμενο."];
        let encodings = tokenizer
            .encode_batch(inputs.to_vec(), true)
            .map_err(|error| anyhow::anyhow!("encoding: {error}"))?;
        let length = encodings
            .iter()
            .map(tokenizers::Encoding::len)
            .max()
            .unwrap_or(0);
        ensure!(
            length == max_tokens,
            "truncation test did not reach model limit"
        );
        let mut ids = Vec::new();
        let mut types = Vec::new();
        let mut masks = Vec::new();
        for encoding in encodings {
            let missing = length - encoding.len();
            ids.extend_from_slice(encoding.get_ids());
            ids.extend(std::iter::repeat_n(pad, missing));
            types.extend_from_slice(encoding.get_type_ids());
            types.extend(std::iter::repeat_n(0, missing));
            masks.extend_from_slice(encoding.get_attention_mask());
            masks.extend(std::iter::repeat_n(0, missing));
        }
        let device = Device::Cpu;
        let shape = (inputs.len(), length);
        let ids = Tensor::from_vec(ids, shape, &device)?;
        let types = Tensor::from_vec(types, shape, &device)?;
        let masks = Tensor::from_vec(masks, shape, &device)?;
        let path = directory.join("model.safetensors");
        // SAFETY: test fixture path is an existing local Safetensors artifact retained while models live.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device)? };
        let reference = BackendModel::load(vb.clone(), &config, BackendKind::Candle)?;
        let controlled = BackendModel::load(vb, &config, BackendKind::ControlledF32)?;
        let left = reference
            .forward(&ids, &types, &masks, None)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let right = controlled
            .forward(&ids, &types, &masks, None)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        ensure!(left.len() == right.len(), "hidden-state length mismatch");
        let maximum = left
            .iter()
            .zip(&right)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let mean = left
            .iter()
            .zip(&right)
            .map(|(a, b)| (a - b).abs() as f64)
            .sum::<f64>()
            / left.len() as f64;
        ensure!(
            maximum <= 3e-5 && mean <= 1e-6,
            "controlled F32 hidden-state parity failed: max={maximum}, mean={mean}"
        );
        eprintln!(
            "{variable}: hidden max={maximum}, mean={mean}, values={}",
            left.len()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires VECTRA_MODEL_DIR with local MiniLM artifacts"]
    fn minilm_hidden_state_parity() -> Result<()> {
        parity("VECTRA_MODEL_DIR", 0, 256)
    }

    #[test]
    #[ignore = "requires VECTRA_E5_MODEL_DIR with local E5 artifacts"]
    fn e5_hidden_state_parity() -> Result<()> {
        parity("VECTRA_E5_MODEL_DIR", 1, 512)
    }
}
