use std::io::Cursor;

use gltf_json as json;
use image::imageops::FilterType;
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
    Ok(oxipng::optimize_from_memory(png, &options)?)
}

fn encode_png(img: &DynamicImage) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.to_rgba8()).write_to(&mut out, ImageFormat::Png)?;
    crush_png(out.get_ref())
}

/// Shrinks textures to fit `max_size` when given, then stores them as JPEG, or as PNG when
/// they have transparent pixels that a material reads.
/// Smallest size worth testing in the measured downscale.
const MIN_MEASURED_SIZE: u32 = 256;

/// Halves an opaque texture below the cap while the extra error over the
/// capped encode stays within every slot's limits. Returns the smaller encode.
fn measured_downscale(full: &DynamicImage, capped: &[u8], quality: f32, roles: &[measure::Role]) -> Result<Option<(Vec<u8>, u32)>> {
    let reference = image::load_from_memory(capped)?.to_rgb8();
    let (rw, rh) = reference.dimensions();
    let longest = full.width().max(full.height()) as f32;
    let mut size = rw.max(rh) / 2;
    let mut best = None;
    while size >= MIN_MEASURED_SIZE {
        let scale = size as f32 / longest;
        let w = ((full.width() as f32 * scale).round() as u32).max(1);
        let h = ((full.height() as f32 * scale).round() as u32).max(1);
        let candidate = encode_jpeg(&full.resize_exact(w, h, FilterType::Lanczos3).to_rgb8(), quality)?;
        let back = image::load_from_memory(&candidate)?.resize_exact(rw, rh, FilterType::Triangle).to_rgb8();
        if !measure::passes(&reference, &back, roles) {
            break;
        }
        best = Some((candidate, size));
        size /= 2;
    }
    Ok(best)
}

pub fn optimize(doc: &mut Doc, max_size: Option<u32>, quality: f32, measured: bool, warnings: &mut Vec<String>, changes: &mut Vec<String>) {
    let alpha_read = alpha_read(&doc.root);
    let roles: Vec<Option<Vec<measure::Role>>> = inspect::image_slots(&doc.root).iter().map(|s| measure::roles(s)).collect();
    for i in 0..doc.images.len() {
        let name = doc.root.images[i].name.clone().unwrap_or_else(|| format!("image {i}"));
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
        let encoded = if transparent { encode_png(&img) } else { encode_jpeg(&img.to_rgb8(), quality) };
        let mut encoded = match encoded {
            Ok(bytes) => bytes,
            Err(e) => {
                warnings.push(format!("{name}: could not encode ({e}), kept as-is"));
                continue;
            }
        };
        if let (true, false, Some(roles)) = (measured, transparent, &roles[i]) {
            match measured_downscale(&full, &encoded, quality, roles) {
                Ok(Some((smaller, size))) => {
                    changes.push(format!("{name}: measured downscale to {size} px"));
                    encoded = smaller;
                    resized = true;
                }
                Ok(None) => {}
                Err(e) => warnings.push(format!("{name}: measured downscale failed ({e})")),
            }
        }

        let encoded_mime = if transparent { "image/png" } else { "image/jpeg" };
        let (bytes, mime) = if resized {
            (encoded, encoded_mime)
        } else {
            let lossless = match mime {
                Some("image/png") => crush_png(original).ok().map(|b| (b, "image/png")),
                _ => jpeg::optimize_lossless(original).map(|b| (b, "image/jpeg")),
            };
            match [Some((encoded, encoded_mime)), lossless]
                .into_iter()
                .flatten()
                .filter(|(b, _)| b.len() < original.len())
                .min_by_key(|(b, _)| b.len())
            {
                Some(best) => best,
                None => continue,
            }
        };
        doc.images[i] = bytes;
        doc.root.images[i].mime_type = Some(MimeType(mime.into()));
    }
}
