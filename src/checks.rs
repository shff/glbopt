//! Read-only geometry checks: open and non-manifold edges, and UV problems.

use std::collections::HashMap;

use gltf_json as json;
use json::mesh::{Mode, Primitive, Semantic};
use json::validation::Checked;

use crate::doc::Doc;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Topology {
    /// Edges used by one triangle: holes or open borders.
    pub open: usize,
    /// Edges used by more than two triangles.
    pub non_manifold: usize,
    /// Triangles with a repeated corner after welding by position.
    pub degenerate: usize,
}

impl Topology {
    pub fn is_watertight(&self) -> bool {
        self.open == 0 && self.non_manifold == 0
    }
}

pub fn triangle_indices(doc: &Doc, prim: &Primitive) -> Option<Vec<u32>> {
    if !matches!(prim.mode, Checked::Valid(Mode::Triangles)) {
        return None;
    }
    let position = prim.attributes.get(&Checked::Valid(Semantic::Positions))?;
    Some(match prim.indices {
        Some(i) => doc.read_u32(i.value() as u32),
        None => (0..doc.accessor_count(position.value() as u32) as u32).collect(),
    })
}

/// Edge counts after welding vertices by position, so UV and normal seams don't
/// count as open edges. `None` for non-triangle primitives.
pub fn topology(doc: &Doc, prim: &Primitive, indices: &[u32]) -> Option<Topology> {
    let position = prim.attributes.get(&Checked::Valid(Semantic::Positions))?;
    let bytes = &doc.data[position.value()];
    let size = crate::doc::element_size(&doc.root.accessors[position.value()]);
    let mut ids: HashMap<&[u8], u32> = HashMap::new();
    let welded: Vec<u32> = (0..bytes.len() / size)
        .map(|v| {
            let next = ids.len() as u32;
            *ids.entry(&bytes[v * size..(v + 1) * size]).or_insert(next)
        })
        .collect();

    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    let mut t = Topology::default();
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| welded.get(tri[k] as usize).copied().unwrap_or(u32::MAX));
        if a == b || b == c || a == c {
            t.degenerate += 1;
            continue;
        }
        for (x, y) in [(a, b), (b, c), (c, a)] {
            *edges.entry((x.min(y), x.max(y))).or_default() += 1;
        }
    }
    for &n in edges.values() {
        match n {
            1 => t.open += 1,
            2 => {}
            _ => t.non_manifold += 1,
        }
    }
    Some(t)
}

/// UV sets each primitive's material reads, from core slots and texture transforms.
fn used_uv_sets(material: &json::Material) -> Vec<u32> {
    let mut sets = Vec::new();
    let transform = |e: Option<&serde_json::Map<String, json::Value>>| {
        e?.get("KHR_texture_transform")?.get("texCoord")?.as_u64().map(|v| v as u32)
    };
    let pbr = &material.pbr_metallic_roughness;
    for info in [&pbr.base_color_texture, &pbr.metallic_roughness_texture, &material.emissive_texture]
        .into_iter()
        .flatten()
    {
        sets.push(transform(info.extensions.as_ref().map(|e| &e.others)).unwrap_or(info.tex_coord));
    }
    if let Some(t) = &material.normal_texture {
        sets.push(transform(t.extensions.as_ref().map(|e| &e.others)).unwrap_or(t.tex_coord));
    }
    if let Some(t) = &material.occlusion_texture {
        sets.push(transform(t.extensions.as_ref().map(|e| &e.others)).unwrap_or(t.tex_coord));
    }
    sets.sort_unstable();
    sets.dedup();
    sets
}

/// Textures pointing at missing UV sets, and UV sets that are all zero or
/// have no area at all.
pub fn uv_issues(doc: &Doc) -> Vec<String> {
    let mut issues = Vec::new();
    for (mi, mesh) in doc.root.meshes.iter().enumerate() {
        let name = mesh.name.as_deref().map_or(format!("mesh {mi}"), |n| format!("mesh {mi} \"{n}\""));
        for (pi, prim) in mesh.primitives.iter().enumerate() {
            let Some(material) = prim.material.map(|m| &doc.root.materials[m.value()]) else { continue };
            let indices = triangle_indices(doc, prim);
            for set in used_uv_sets(material) {
                let Some(uv) = prim.attributes.get(&Checked::Valid(Semantic::TexCoords(set))) else {
                    issues.push(format!("{name} primitive {pi}: material reads TEXCOORD_{set}, which is missing"));
                    continue;
                };
                let coords = doc.read_f32(uv.value() as u32);
                if coords.iter().all(|&v| v == 0.0) {
                    issues.push(format!("{name} primitive {pi}: TEXCOORD_{set} is all zero"));
                    continue;
                }
                if let Some(indices) = &indices {
                    let area: f32 = indices
                        .chunks_exact(3)
                        .filter_map(|t| {
                            let p: Vec<[f32; 2]> = t
                                .iter()
                                .map(|&i| coords.get(i as usize * 2..i as usize * 2 + 2).map(|v| [v[0], v[1]]))
                                .collect::<Option<_>>()?;
                            Some(((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0])).abs())
                        })
                        .sum();
                    if area < 1e-12 {
                        issues.push(format!("{name} primitive {pi}: TEXCOORD_{set} has no area (degenerate UVs)"));
                    }
                }
            }
        }
    }
    issues
}
