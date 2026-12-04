use std::io::Cursor;

use gltf_json as json;
use image::imageops::{FilterType, resize};
use image::{DynamicImage, ImageFormat, RgbImage};
use json::image::MimeType;
use json::material::AlphaMode;
use json::validation::Checked;

use crate::doc::{self, Doc, Result};
use crate::{inspect, jpeg, measure, refs};

/// Images whose alpha channel some material may read: base color of a MASK or
/// BLEND material, or any texture slot added by an extension.
fn alpha_read(root: &json::Root) -> Vec<bool> {
    let mut textures = vec![false; root.textures.len()];
    for m in &root.materials {
        if let Some(info) = &m.pbr_metallic_roughness.base_color_texture
            && !matches!(m.alpha_mode, Checked::Valid(AlphaMode::Opaque)) {
                textures[info.index.value()] = true;
            }
        for v in m.extensions.iter().flat_map(|e| e.others.values()) {
            let mut v = v.clone();
            refs::walk_texture_infos(
                &mut |_, i| {
                    textures[i as usize] = true;
                    Some(i)
                },
                &mut v,
            );
        }
    }
    let mut images = vec![false; root.images.len()];
    for (t, _) in root.textures.iter().zip(&textures).filter(|(_, a)| **a) {
        images[t.source.value()] = true;
    }
    images
}

fn encode_jpeg(rgb: &RgbImage, quality: f32) -> Result<Vec<u8>> {
    std::panic::catch_unwind(|| -> std::io::Result<Vec<u8>> {
        let mut c = mozjpeg::Compress::new(mozjpeg::ColorSpace::JCS_RGB);
        c.set_size(rgb.width() as usize, rgb.height() as usize);
        c.set_quality(quality);
        c.set_progressive_mode();
        c.set_optimize_scans(true);
        c.set_optimize_coding(true);
        let mut started = c.start_compress(Vec::new())?;
        started.write_scanlines(rgb.as_raw())?;
        started.finish()
    })
    .map_err(|_| "mozjpeg failed")?
    .map_err(Into::into)
}

fn crush_png(png: &[u8]) -> Result<Vec<u8>> {
    let mut options = oxipng::Options::from_preset(4);
    options.strip = oxipng::StripChunks::Safe;
    options.palette_reduction = false;
    Ok(oxipng::optimize_from_memory(png, &options)?)
}

fn is_indexed_png(bytes: &[u8]) -> bool {
    doc::detect_mime(bytes) == Some("image/png") && bytes.get(25) == Some(&3)
}

fn encode_png(img: &DynamicImage) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.to_rgba8()).write_to(&mut out, ImageFormat::Png)?;
    crush_png(out.get_ref())
}

struct Encoded {
    bytes: Vec<u8>,
    jpeg_quality: Option<f32>,
    within_error_limits: bool,
}

const MAX_ADAPTIVE_QUALITY: f32 = 95.0;

fn encode_opaque(rgb: &RgbImage, mut quality: f32, reference: Option<(&RgbImage, &[measure::Role])>) -> Result<Option<Encoded>> {
    let Some((reference, roles)) = reference else {
        let bytes = encode_jpeg(rgb, quality)?;
        return Ok(Some(Encoded { bytes, jpeg_quality: Some(quality), within_error_limits: true }));
    };

    let smaller = rgb.dimensions() != reference.dimensions();
    let passes = |candidate: &RgbImage| {
        if smaller {
            let back = resize(candidate, reference.width(), reference.height(), FilterType::Triangle);
            measure::passes(reference, &back, roles)
        } else {
            measure::passes(reference, candidate, roles)
        }
    };
    if smaller && !passes(rgb) {
        return Ok(None);
    }
    loop {
        let bytes = encode_jpeg(rgb, quality)?;
        let decoded = image::load_from_memory(&bytes)?.to_rgb8();
        let within_error_limits = passes(&decoded);
        if within_error_limits || quality >= MAX_ADAPTIVE_QUALITY {
            return Ok(Some(Encoded { bytes, jpeg_quality: Some(quality), within_error_limits }));
        }
        quality = ((quality / 5.0).floor() * 5.0 + 5.0).min(MAX_ADAPTIVE_QUALITY);
    }
}

/// Smallest size worth testing in the measured downscale.
const MIN_MEASURED_SIZE: u32 = 512;

/// Halves an opaque texture while the combined resize and encoding error passes.
fn measured_downscale(full: &DynamicImage, reference: &RgbImage, capped_bytes: usize, quality: f32, roles: &[measure::Role]) -> Result<Option<(Encoded, u32)>> {
    let (rw, rh) = reference.dimensions();
    let longest = full.width().max(full.height()) as f32;
    let mut size = rw.max(rh) / 2;
    let mut best = None;
    let mut best_bytes = capped_bytes;
    while size >= MIN_MEASURED_SIZE {
        let scale = size as f32 / longest;
        let w = ((full.width() as f32 * scale).round() as u32).max(1);
        let h = ((full.height() as f32 * scale).round() as u32).max(1);
        let rgb = full.resize_exact(w, h, FilterType::Lanczos3).to_rgb8();
        let Some(candidate) = encode_opaque(&rgb, quality, Some((reference, roles)))? else {
            break;
        };
        if !candidate.within_error_limits {
            break;
        }
        if candidate.bytes.len() < best_bytes {
            best_bytes = candidate.bytes.len();
            best = Some((candidate, size));
        }
        size /= 2;
    }
    Ok(best)
}

pub fn optimize(doc: &mut Doc, max_size: Option<u32>, quality: f32, measured: bool, warnings: &mut Vec<String>, changes: &mut Vec<String>) -> Result<()> {
    let alpha_read = alpha_read(&doc.root);
    let roles: Vec<Option<Vec<measure::Role>>> = inspect::image_slots(&doc.root).iter().map(|s| measure::roles(s)).collect();
    for i in 0..doc.images.len() {
        let name = doc.root.images[i].name.clone().unwrap_or_else(|| format!("image {i}"));
        if is_indexed_png(&doc.images[i]) {
            let result = image::load_from_memory(&doc.images[i]).map_err(Into::into).and_then(|img| encode_png(&img));
            doc.images[i] = result.map_err(|e| format!("{name}: could not expand indexed PNG ({e})"))?;
        }
        let original = &doc.images[i];
        let mime = doc::detect_mime(original);
        if !matches!(mime, Some("image/png" | "image/jpeg")) {
            warnings.push(format!("{name}: {} kept as-is", mime.unwrap_or("unknown format")));
            continue;
        }
        let img = match image::load_from_memory(original) {
            Ok(img) => img,
            Err(e) => {
                warnings.push(format!("{name}: could not decode ({e}), kept as-is"));
                continue;
            }
        };

        let (w, h) = (img.width(), img.height());
        let scale = max_size.map_or(1.0, |m| (m as f32 / w.max(h) as f32).min(1.0));
        let mut resized = scale < 1.0;
        let full = img.clone();
        let img = if resized {
            let nw = ((w as f32 * scale).round() as u32).max(1);
            let nh = ((h as f32 * scale).round() as u32).max(1);
            img.resize_exact(nw, nh, FilterType::Lanczos3)
        } else {
            img
        };

        let transparent = alpha_read[i] && img.color().has_alpha() && img.to_rgba8().pixels().any(|p| p[3] < 255);
        let rgb = (!transparent).then(|| img.to_rgb8());
        let reference = rgb.as_ref().zip(roles[i].as_deref());
        let encoded = match &rgb {
            Some(rgb) => encode_opaque(rgb, quality, reference),
            None => encode_png(&img).map(|bytes| Some(Encoded { bytes, jpeg_quality: None, within_error_limits: true })),
        };
        let mut encoded = match encoded {
            Ok(Some(encoded)) => encoded,
            Ok(None) => continue,
            Err(e) => {
                warnings.push(format!("{name}: could not encode ({e}), kept as-is"));
                continue;
            }
        };
        if let (true, Some((reference, roles))) = (measured, reference) {
            match measured_downscale(&full, reference, encoded.bytes.len(), quality, roles) {
                Ok(Some((smaller, size))) => {
                    changes.push(format!("{name}: measured downscale to {size} px"));
                    encoded = smaller;
                    resized = true;
                }
                Ok(None) => {}
                Err(e) => warnings.push(format!("{name}: measured downscale failed ({e})")),
            }
        }

        let lossless = (!resized).then(|| {
            match mime {
                Some("image/png") => crush_png(original).ok().map(|b| (b, "image/png")),
                _ => jpeg::optimize_lossless(original).map(|b| (b, "image/jpeg")),
            }
        }).flatten().filter(|(bytes, _)| bytes.len() < original.len() && bytes.len() < encoded.bytes.len());

        let (bytes, mime) = if let Some(lossless) = lossless {
            lossless
        } else if resized || encoded.bytes.len() < original.len() {
            let mime = if let Some(q) = encoded.jpeg_quality {
                if q > quality {
                    changes.push(format!("{name}: JPEG quality raised from {quality} to {q}"));
                }
                "image/jpeg"
            } else {
                "image/png"
            };
            (encoded.bytes, mime)
        } else {
            continue;
        };
        doc.images[i] = bytes;
        doc.root.images[i].mime_type = Some(MimeType(mime.into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizer_expands_indexed_png_without_changing_pixels() {
        let palette = vec![[17, 83, 149, 255].into()];
        let indexed = oxipng::RawImage::new(1, 1, oxipng::ColorType::Indexed { palette }, oxipng::BitDepth::Eight, vec![0]).unwrap();
        let mut options = oxipng::Options::from_preset(0);
        options.color_type_reduction = false;
        let indexed = indexed.create_optimized_png(&options).unwrap();
        assert!(is_indexed_png(&indexed));

        let root = serde_json::from_value(serde_json::json!({"asset": {"version": "2.0"}, "images": [{"mimeType": "image/png"}]})).unwrap();
        let mut doc = Doc { root, data: vec![], images: vec![indexed], input_size: 0 };
        optimize(&mut doc, None, 75.0, false, &mut Vec::new(), &mut Vec::new()).unwrap();
        let bytes = &doc.images[0];
        assert_eq!(doc::detect_mime(bytes), Some("image/png"));
        assert!(!is_indexed_png(bytes));
        assert_eq!(image::load_from_memory(bytes).unwrap().to_rgba8().get_pixel(0, 0).0, [17, 83, 149, 255]);
    }

    #[test]
    fn raises_jpeg_quality_to_meet_the_error_limit() {
        let rgb = RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x + y) as u8; 3]));
        let roles = [measure::Role::BaseColor];
        let encoded = encode_opaque(&rgb, 1.0, Some((&rgb, &roles))).unwrap().unwrap();
        let quality = encoded.jpeg_quality.unwrap();
        assert!(quality > 1.0);
        let decoded = image::load_from_memory(&encoded.bytes).unwrap().to_rgb8();
        assert!(measure::passes(&rgb, &decoded, &roles));
    }

    #[test]
    fn uses_quality_95_when_no_jpeg_passes() {
        let rgb = RgbImage::from_fn(16, 16, |x, y| {
            if (x + y) % 2 == 0 { image::Rgb([255, 0, 0]) } else { image::Rgb([0, 0, 255]) }
        });
        let encoded = encode_opaque(&rgb, 90.0, Some((&rgb, &[measure::Role::BaseColor]))).unwrap().unwrap();
        assert_eq!(encoded.jpeg_quality, Some(95.0));
        assert!(!encoded.within_error_limits);
        assert_eq!(doc::detect_mime(&encoded.bytes), Some("image/jpeg"));
    }
}
