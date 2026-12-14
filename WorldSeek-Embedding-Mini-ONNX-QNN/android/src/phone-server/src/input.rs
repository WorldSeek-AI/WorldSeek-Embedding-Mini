use anyhow::{anyhow, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use half::{bf16, f16};
use image::{ImageReader, RgbImage};
use std::{
    fs,
    io::{BufReader, Cursor},
    path::Path,
};
use tokenizers::Tokenizer;

const POSITIONS: usize = 128;
const WIDTH: usize = 512;
const SLOTS: usize = 70;
const COLUMNS: u32 = 480;
const ROWS: u32 = 336;

// A separable bicubic filter with 8-bit intermediate results, as in the reference
// RGB preprocessing. Widen the kernel when shrinking to avoid aliasing.
fn coefficients(source: u32, target: u32) -> Vec<(u32, Vec<i32>)> {
    let ratio = f64::from(source) / f64::from(target);
    let scale = ratio.max(1.0);
    (0..target)
        .map(|i| {
            let center = (f64::from(i) + 0.5) * ratio;
            let start = ((center - 2.0 * scale + 0.5) as i64).max(0) as u32;
            let end = ((center + 2.0 * scale + 0.5) as u32).min(source);
            let taps: Vec<f64> = (start..end)
                .map(|j| {
                    let x = ((f64::from(j) + 0.5 - center) / scale).abs();
                    if x < 1.0 {
                        ((1.5 * x - 2.5) * x) * x + 1.0
                    } else if x < 2.0 {
                        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum: f64 = taps.iter().sum();
            (
                start,
                taps.iter()
                    .map(|v| (v / sum * (1 << 22) as f64).round() as i32)
                    .collect(),
            )
        })
        .collect()
}

fn resize_axis(src: &RgbImage, to: u32, horizontal: bool) -> RgbImage {
    let (w, h) = src.dimensions();
    let coeff = coefficients(if horizontal { w } else { h }, to);
    let (width, height) = if horizontal { (to, h) } else { (w, to) };
    RgbImage::from_fn(width, height, |x, y| {
        let (first, taps) = &coeff[if horizontal { x } else { y } as usize];
        let mut sum = [1i64 << 21; 3];
        for (offset, &weight) in taps.iter().enumerate() {
            let v = first + offset as u32;
            let px = if horizontal {
                src.get_pixel(v, y)
            } else {
                src.get_pixel(x, v)
            };
            for c in 0..3 {
                sum[c] += i64::from(px[c]) * i64::from(weight);
            }
        }
        image::Rgb(sum.map(|s| (s >> 22).clamp(0, 255) as u8))
    })
}

fn patches(encoded: &str) -> Result<Vec<u8>> {
    let bytes = STANDARD.decode(encoded).context("invalid image_base64")?;
    let reader = || ImageReader::new(Cursor::new(&bytes)).with_guessed_format();
    let (w, h) = reader()?.into_dimensions()?;
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 16_000_000 && w.max(h) <= 16384,
        "invalid or oversized image"
    );
    let src = reader()?.decode()?.into_rgb8();
    let ratio = (f64::from(COLUMNS) / f64::from(w)).min(f64::from(ROWS) / f64::from(h));
    let dw = (f64::from(w) * ratio)
        .round_ties_even()
        .clamp(1.0, COLUMNS as f64) as u32;
    let dh = (f64::from(h) * ratio)
        .round_ties_even()
        .clamp(1.0, ROWS as f64) as u32;
    let horizontal = if w == dw {
        src
    } else {
        resize_axis(&src, dw, true)
    };
    let resized = if h == dh {
        horizontal
    } else {
        resize_axis(&horizontal, dh, false)
    };
    let (left, top) = ((COLUMNS - dw) / 2, (ROWS - dh) / 2);
    let mut pixels = Vec::with_capacity((COLUMNS * ROWS * 3 * 4) as usize);
    for by in (0..ROWS).step_by(16) {
        for bx in (0..COLUMNS).step_by(16) {
            for y in by..by + 16 {
                for x in bx..bx + 16 {
                    let rgb = if (left..left + dw).contains(&x) && (top..top + dh).contains(&y) {
                        resized.get_pixel(x - left, y - top).0
                    } else {
                        [128; 3]
                    };
                    for channel in rgb {
                        pixels.extend_from_slice(
                            &(f32::from(channel) * (1.0f32 / 255.0)).to_le_bytes(),
                        );
                    }
                }
            }
        }
    }
    Ok(pixels)
}

pub struct ModelInput {
    tokenizer: Tokenizer,
    blob: Vec<u8>,
    scales: usize,
    zeros: usize,
    rows: usize,
    special: Vec<(u64, usize)>,
}

impl ModelInput {
    pub fn load(root: &Path) -> Result<Self> {
        let mut raw = Vec::new();
        lzma_rs::xz_decompress(
            &mut BufReader::new(fs::File::open(root.join("tokenizer.json.xz"))?),
            &mut raw,
        )?;
        let tokenizer = Tokenizer::from_bytes(&raw).map_err(|e| anyhow!("{e}"))?;
        let blob = fs::read(root.join("native-embedding.bin"))?;
        ensure!(
            blob.len() >= 72 && &blob[..8] == b"WSME3V1\0",
            "invalid embedding table"
        );
        let word = |at| u64::from_le_bytes(blob[at..at + 8].try_into().unwrap());
        let rows = word(8) as usize;
        let count = word(40) as usize;
        // This release has two INT3 groups per 512-dimensional token row.
        ensure!(
            rows == 262144
                && word(16) == 512
                && word(24) == 256
                && word(32) == 3
                && word(48) == (rows * 192) as u64
                && word(56) == (rows * 4) as u64
                && word(64) == rows as u64,
            "incompatible embedding table"
        );
        let scales = 72 + rows * 192;
        let zeros = scales + rows * 4;
        let ids = zeros + rows;
        ensure!(
            count <= rows && blob.len() == ids + count * (8 + 2 * WIDTH),
            "incomplete embedding table"
        );
        let special = (0..count)
            .map(|i| (word(ids + 8 * i), ids + count * 8 + i * WIDTH * 2))
            .collect();
        Ok(Self {
            tokenizer,
            blob,
            scales,
            zeros,
            rows,
            special,
        })
    }

    fn row(&self, id: usize, packet: &mut Vec<u8>) -> Result<()> {
        ensure!(id < self.rows, "token outside vocabulary");
        let read16 = |p| u16::from_le_bytes([self.blob[p], self.blob[p + 1]]);
        if let Some(&(_, base)) = self.special.iter().find(|(token, _)| *token == id as u64) {
            for j in 0..WIDTH {
                packet.extend_from_slice(
                    &bf16::from_bits(read16(base + 2 * j)).to_f32().to_le_bytes(),
                );
            }
        } else {
            let base = 72 + id * 192;
            for group in 0..2 {
                let scale = f16::from_bits(read16(self.scales + 4 * id + 2 * group)).to_f32();
                let zero = (self.blob[self.zeros + id] >> (group * 4)) & 15;
                for j in group * 256..(group + 1) * 256 {
                    let bit = j * 3;
                    let code = (read16(base + bit / 8) >> (bit % 8)) & 7;
                    let v = bf16::from_f32((f32::from(code) - f32::from(zero)) * scale).to_f32();
                    packet.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    pub fn packet(&self, text: &str, image: Option<&str>) -> Result<Vec<u8>> {
        ensure!(
            !text.is_empty() || image.is_some(),
            "supply input or image_base64"
        );
        ensure!(text.len() <= 65536, "input exceeds 64 KiB");
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?;
        let mut ids = vec![2u32];
        let reserved = if image.is_some() { SLOTS + 2 } else { 0 };
        ids.extend(encoding.get_ids().iter().take(POSITIONS - 2 - reserved));
        let mut start = 0u32;
        let mut pixels = Vec::new();
        if let Some(value) = image {
            pixels = patches(value)?;
            ids.push(255999);
            start = ids.len() as u32;
            ids.extend(std::iter::repeat_n(258880, SLOTS));
            ids.push(258882);
        }
        ids.push(1);
        let used = ids.len();
        ids.resize(POSITIONS, 0);
        let mut packet = Vec::with_capacity(12 + POSITIONS * (8 + WIDTH * 4) + pixels.len());
        packet.extend_from_slice(b"WSMINI70");
        packet.extend_from_slice(&start.to_le_bytes());
        for i in 0..POSITIONS {
            packet.extend_from_slice(&i64::from(i < used).to_le_bytes());
        }
        for id in ids {
            self.row(id as usize, &mut packet)?;
        }
        packet.extend_from_slice(&pixels);
        Ok(packet)
    }
}
