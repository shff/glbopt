//! Finds BLEND and MASK materials whose alpha never drops where their
//! primitives actually sample it, and makes them OPAQUE.

use std::collections::HashMap;

use gltf_json as json;
use json::accessor::Type;
use json::material::AlphaMode;
use json::mesh::{Mode, Primitive, Semantic};
use json::validation::Checked;
use json::Index;

use crate::doc::{self, Doc};

/// BLEND counts as opaque from this alpha up.
const BLEND_OPAQUE: f32 = 254.0 / 255.0;

struct AlphaMap {
    width: usize,
    height: usize,
    alpha: Vec<u8>,
}

enum ImageAlpha {
    Opaque,
    Map(AlphaMap),
    Unknown,
}

#[derive(Clone, Copy, PartialEq)]
enum Need {
    Alpha,
    Opaque,
    Unknown,
}

pub struct Verdict {
    pub material: usize,
    /// Primitives, as (mesh, primitive), that never see alpha below the threshold.
    pub opaque: Vec<(usize, usize)>,
    pub alpha: usize,
    pub unknown: usize,
}

fn load_alpha(bytes: &[u8]) -> ImageAlpha {
    let Ok(img) = image::load_from_memory(bytes) else { return ImageAlpha::Unknown };
    if !img.color().has_alpha() {
        return ImageAlpha::Opaque;
    }
    let rgba = img.to_rgba8();
    ImageAlpha::Map(AlphaMap {
        width: rgba.width() as usize,
        height: rgba.height() as usize,
        alpha: rgba.pixels().map(|p| p[3]).collect(),
    })
}

fn cross(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Pixel centre within about one pixel of the triangle, to cover bilinear filtering.
fn near_triangle(p: &[[f32; 2]; 3], c: [f32; 2], area: f32) -> bool {
    (0..3).all(|k| {
        let (a, b) = (p[k], p[(k + 1) % 3]);
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt().max(1e-6);
        cross(a, b, c) * area.signum() / len >= -1.0
    })
}

/// Lowest alpha among the texels the triangles cover, with repeat wrapping.
/// Stops early once it drops below `stop`.
fn covered_min(map: &AlphaMap, uv: &[f32], indices: &[u32], stop: u8) -> u8 {
    let (w, h) = (map.width as f32, map.height as f32);
    let whole = || map.alpha.iter().copied().min().unwrap_or(255);
    let sample = |x: i64, y: i64| {
        let (x, y) = (x.rem_euclid(map.width as i64) as usize, y.rem_euclid(map.height as i64) as usize);
        map.alpha[y * map.width + x]
    };
    let mut min = 255u8;
    for t in indices.chunks_exact(3) {
        let Some(p) = t
            .iter()
            .map(|&i| uv.get(i as usize * 2..i as usize * 2 + 2).map(|v| [v[0] * w, v[1] * h]))
            .collect::<Option<Vec<_>>>()
        else {
            return whole();
        };
        let p = [p[0], p[1], p[2]];
        if p.iter().flatten().any(|v| !v.is_finite()) {
            return whole();
        }
        let x0 = (p.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min) - 1.0).floor();
        let x1 = (p.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max) + 1.0).ceil();
        let y0 = (p.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min) - 1.0).floor();
        let y1 = (p.iter().map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max) + 1.0).ceil();
        if (x1 - x0) * (y1 - y0) > 4.0 * w * h {
            return whole();
        }
        let area = cross(p[0], p[1], p[2]);
        for y in y0 as i64..y1 as i64 {
            for x in x0 as i64..x1 as i64 {
                let c = [x as f32 + 0.5, y as f32 + 0.5];
                if area.abs() < 1e-6 || near_triangle(&p, c, area) {
                    min = min.min(sample(x, y));
                    if min < stop {
                        return min;
                    }
                }
            }
        }
    }
    min
}

fn primitive_need(doc: &Doc, prim: &Primitive, material: &json::Material, cache: &mut HashMap<usize, ImageAlpha>) -> Need {
    let threshold = match material.alpha_mode {
        Checked::Valid(AlphaMode::Blend) => BLEND_OPAQUE,
        Checked::Valid(AlphaMode::Mask) => material.alpha_cutoff.map_or(0.5, |c| c.0),
        _ => return Need::Opaque,
    };
    if prim.extensions.as_ref().is_some_and(|e| !e.others.is_empty()) {
        return Need::Unknown;
    }

    let mut min = material.pbr_metallic_roughness.base_color_factor.0[3];
    if let Some(color) = prim.attributes.get(&Checked::Valid(Semantic::Colors(0)))
        && doc::ty(&doc.root.accessors[color.value()]) == Type::Vec4 {
            min *= doc.read_f32(color.value() as u32).chunks_exact(4).map(|c| c[3]).fold(1.0, f32::min);
        }
    if min < threshold {
        return Need::Alpha;
    }

    let Some(info) = &material.pbr_metallic_roughness.base_color_texture else { return Need::Opaque };
    let texture = &doc.root.textures[info.index.value()];
    if texture.extensions.as_ref().is_some_and(|e| !e.others.is_empty()) {
        return Need::Unknown;
    }
    let image = texture.source.value();
    let map = match cache.entry(image).or_insert_with(|| load_alpha(&doc.images[image])) {
        ImageAlpha::Opaque => return Need::Opaque,
        ImageAlpha::Unknown => return Need::Unknown,
        ImageAlpha::Map(map) => map,
    };

    let required = ((threshold / min * 255.0) - 1e-3).ceil().clamp(0.0, 255.0) as u8;
    let transformed = info.extensions.as_ref().is_some_and(|e| e.others.contains_key("KHR_texture_transform"));
    let uv = prim.attributes.get(&Checked::Valid(Semantic::TexCoords(info.tex_coord)));
    let covered = match uv {
        Some(uv) if !transformed && matches!(prim.mode, Checked::Valid(Mode::Triangles)) => {
            let coords = doc.read_f32(uv.value() as u32);
            let indices: Vec<u32> = match prim.indices {
                Some(i) => doc.read_u32(i.value() as u32),
                None => (0..doc.accessor_count(uv.value() as u32) as u32).collect(),
            };
            covered_min(map, &coords, &indices, required)
        }
        _ => map.alpha.iter().copied().min().unwrap_or(255),
    };
    if covered >= required { Need::Opaque } else { Need::Alpha }
}

/// One verdict per BLEND or MASK material that some primitive uses.
pub fn analyze(doc: &Doc) -> Vec<Verdict> {
    let mut cache = HashMap::new();
    let mut verdicts: Vec<Verdict> = Vec::new();
    for (mi, material) in doc.root.materials.iter().enumerate() {
        if !matches!(material.alpha_mode, Checked::Valid(AlphaMode::Blend | AlphaMode::Mask)) {
            continue;
        }
        let mut verdict = Verdict { material: mi, opaque: Vec::new(), alpha: 0, unknown: 0 };
        for (m, mesh) in doc.root.meshes.iter().enumerate() {
            for (p, prim) in mesh.primitives.iter().enumerate() {
                if prim.material.map(|x| x.value()) != Some(mi) {
                    continue;
                }
                match primitive_need(doc, prim, material, &mut cache) {
                    Need::Opaque => verdict.opaque.push((m, p)),
                    Need::Alpha => verdict.alpha += 1,
                    Need::Unknown => verdict.unknown += 1,
                }
            }
        }
        if verdict.opaque.len() + verdict.alpha + verdict.unknown > 0 {
            verdicts.push(verdict);
        }
    }
    verdicts
}

pub fn material_label(doc: &Doc, index: usize) -> String {
    let m = &doc.root.materials[index];
    let mode = match m.alpha_mode {
        Checked::Valid(AlphaMode::Blend) => "BLEND",
        Checked::Valid(AlphaMode::Mask) => "MASK",
        _ => "OPAQUE",
    };
    format!("material {index} \"{}\" ({mode})", m.name.as_deref().unwrap_or(""))
}

fn make_opaque(material: &mut json::Material) {
    material.alpha_mode = Checked::Valid(AlphaMode::Opaque);
    material.alpha_cutoff = None;
}

/// Makes materials OPAQUE where no primitive needs their alpha. A material
/// shared with primitives that do need it gets an OPAQUE copy for the rest.
pub fn fix(doc: &mut Doc, changes: &mut Vec<String>) {
    for v in analyze(doc) {
        if v.opaque.is_empty() {
            continue;
        }
        let label = material_label(doc, v.material);
        if v.alpha == 0 && v.unknown == 0 {
            make_opaque(&mut doc.root.materials[v.material]);
            changes.push(format!("{label}: alpha unused, set to OPAQUE"));
            continue;
        }
        let mut copy = doc.root.materials[v.material].clone();
        make_opaque(&mut copy);
        copy.name = copy.name.map(|n| format!("{n} (opaque)"));
        doc.root.materials.push(copy);
        let index = Index::new((doc.root.materials.len() - 1) as u32);
        for &(m, p) in &v.opaque {
            doc.root.meshes[m].primitives[p].material = Some(index);
        }
        changes.push(format!(
            "{label}: {} of {} primitives never use its alpha, moved them to an OPAQUE copy",
            v.opaque.len(),
            v.opaque.len() + v.alpha + v.unknown
        ));
    }
}
