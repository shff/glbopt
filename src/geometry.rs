use std::collections::HashMap;

use gltf_json as json;
use json::mesh::{Mode, Primitive, Semantic};
use json::validation::Checked;
use json::Index;

use crate::checks;
use crate::doc::{self, Doc, f32_bytes};

fn is_triangles(prim: &Primitive) -> bool {
    matches!(prim.mode, Checked::Valid(Mode::Triangles))
}

fn position(prim: &Primitive) -> Option<u32> {
    prim.attributes.get(&Checked::Valid(Semantic::Positions)).map(|a| a.value() as u32)
}

/// Every per-vertex accessor of a primitive: attributes, then morph targets.
fn vertex_streams(prim: &Primitive) -> Vec<u32> {
    let mut streams: Vec<u32> = prim.attributes.values().map(|a| a.value() as u32).collect();
    for t in prim.targets.iter().flatten() {
        streams.extend([t.positions, t.normals, t.tangents].into_iter().flatten().map(|a| a.value() as u32));
    }
    streams
}

fn gather(doc: &mut Doc, accessor: u32, order: &[u32]) -> u32 {
    let size = doc::element_size(&doc.root.accessors[accessor as usize]);
    let src = &doc.data[accessor as usize];
    let mut data = Vec::with_capacity(order.len() * size);
    for &i in order {
        data.extend_from_slice(&src[i as usize * size..(i as usize + 1) * size]);
    }
    doc.add_like(accessor, data)
}

/// New primitive whose vertices are `order` (old vertex indices) and whose
/// index buffer is `indices` (into `order`).
fn rebuild(doc: &mut Doc, prim: &Primitive, order: &[u32], indices: &[u32]) -> Primitive {
    let mut out = prim.clone();
    for acc in out.attributes.values_mut() {
        *acc = Index::new(gather(doc, acc.value() as u32, order));
    }
    for t in out.targets.iter_mut().flatten() {
        for slot in [&mut t.positions, &mut t.normals, &mut t.tangents] {
            if let Some(acc) = *slot {
                *slot = Some(Index::new(gather(doc, acc.value() as u32, order)));
            }
        }
    }
    out.indices = Some(Index::new(doc.add_indices(indices, order.len())));
    out
}

fn primitive_refs(doc: &Doc) -> Vec<(usize, usize)> {
    doc.root
        .meshes
        .iter()
        .enumerate()
        .flat_map(|(m, mesh)| (0..mesh.primitives.len()).map(move |p| (m, p)))
        .collect()
}

/// Merges vertices whose attributes are bitwise identical.
pub fn weld(doc: &mut Doc) {
    for (m, p) in primitive_refs(doc) {
        let prim = doc.root.meshes[m].primitives[p].clone();
        let Some(pos) = position(&prim) else { continue };
        if !is_triangles(&prim) {
            continue;
        }
        let n = doc.accessor_count(pos);
        let streams = vertex_streams(&prim);
        if streams.iter().any(|&s| doc.accessor_count(s) != n) {
            continue;
        }
        let indices: Vec<u32> = match prim.indices {
            Some(i) => doc.read_u32(i.value() as u32),
            None => (0..n as u32).collect(),
        };
        if indices.iter().any(|&i| i as usize >= n) {
            continue;
        }
        let sizes: Vec<usize> = streams.iter().map(|&s| doc::element_size(&doc.root.accessors[s as usize])).collect();

        let mut seen: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut remap: Vec<Option<u32>> = vec![None; n];
        let mut order: Vec<u32> = Vec::new();
        let mut new_indices = Vec::with_capacity(indices.len());
        for &i in &indices {
            let i = i as usize;
            let id = *remap[i].get_or_insert_with(|| {
                let mut key = Vec::new();
                for (&s, &size) in streams.iter().zip(&sizes) {
                    key.extend_from_slice(&doc.data[s as usize][i * size..(i + 1) * size]);
                }
                *seen.entry(key).or_insert_with(|| {
                    order.push(i as u32);
                    order.len() as u32 - 1
                })
            });
            new_indices.push(id);
        }
        if order.len() == n && prim.indices.is_some() {
            continue;
        }
        doc.root.meshes[m].primitives[p] = rebuild(doc, &prim, &order, &new_indices);
    }
}

/// Reduces triangle count with meshoptimizer, then drops the unused vertices.
/// Rejects a simplified primitive that has more open or non-manifold edges than
/// before, so watertight meshes stay watertight.
/// Normals and vertex colours as extra simplifier attributes, with gltfpack's
/// weights: 0.5 for normals, 1.0 for colour premultiplied by alpha. UVs get no
/// weight; meshoptimizer keeps UV seams from the topology.
fn simplify_attributes(doc: &Doc, prim: &Primitive, vertex_count: usize) -> (Vec<f32>, [f32; 6]) {
    let mut attrs = vec![0.0f32; vertex_count * 6];
    let mut weights = [0.0f32; 6];
    let read = |semantic: Semantic| {
        let acc = prim.attributes.get(&Checked::Valid(semantic))?.value() as u32;
        (doc.accessor_count(acc) == vertex_count).then(|| (doc.read_f32(acc), doc::ty(&doc.root.accessors[acc as usize]).multiplicity()))
    };
    if let Some((normals, 3)) = read(Semantic::Normals) {
        for (v, n) in normals.chunks_exact(3).enumerate() {
            attrs[v * 6..v * 6 + 3].copy_from_slice(n);
        }
        weights[..3].fill(0.5);
    }
    if let Some((colors, size @ (3 | 4))) = read(Semantic::Colors(0)) {
        for (v, c) in colors.chunks_exact(size).enumerate() {
            let a = if size == 4 { c[3] } else { 1.0 };
            attrs[v * 6 + 3..v * 6 + 6].copy_from_slice(&[c[0] * a, c[1] * a, c[2] * a]);
        }
        weights[3..].fill(1.0);
    }
    (attrs, weights)
}

/// Halvings of the error tried when simplification damages the topology.
const TOPOLOGY_RETRIES: usize = 3;

/// Error-bounded simplification: no triangle target, meshoptimizer collapses
/// edges until the next one would exceed `error` (relative to mesh extents).
pub fn simplify(doc: &mut Doc, error: f32, lock_border: bool, warnings: &mut Vec<String>) {
    let mut emptied: Vec<(usize, usize)> = Vec::new();
    for (m, p) in primitive_refs(doc) {
        let prim = doc.root.meshes[m].primitives[p].clone();
        let (Some(pos), Some(idx)) = (position(&prim), prim.indices) else { continue };
        if !is_triangles(&prim) {
            continue;
        }
        let indices = doc.read_u32(idx.value() as u32);
        let positions = f32_bytes(&doc.read_f32(pos));
        let Ok(adapter) = meshopt::VertexDataAdapter::new(&positions, 12, 0) else { continue };
        if indices.iter().any(|&i| i as usize >= adapter.vertex_count) {
            continue;
        }
        let mut options = meshopt::SimplifyOptions::None;
        if lock_border {
            options |= meshopt::SimplifyOptions::LockBorder;
        }
        let deforms = prim.targets.is_some() || prim.attributes.contains_key(&Checked::Valid(Semantic::Weights(0)));
        if deforms {
            options |= meshopt::SimplifyOptions::Regularize;
        }
        let (attrs, weights) = simplify_attributes(doc, &prim, adapter.vertex_count);
        let locks = vec![false; adapter.vertex_count];
        let before = checks::topology(doc, &prim, &indices);
        let mut accepted = None;
        let mut rejected = None;
        let mut attempt_error = error;
        for _ in 0..=TOPOLOGY_RETRIES {
            let result = meshopt::simplify_with_attributes_and_locks(
                &indices,
                &adapter,
                &attrs,
                &weights,
                6 * std::mem::size_of::<f32>(),
                &locks,
                0,
                attempt_error,
                options,
                None,
            );
            if result.len() >= indices.len() {
                break;
            }
            let after = checks::topology(doc, &prim, &result);
            match (before, after) {
                (Some(b), Some(a)) if a.open > b.open || a.non_manifold > b.non_manifold => {
                    rejected.get_or_insert((a.open.saturating_sub(b.open), a.non_manifold.saturating_sub(b.non_manifold)));
                    attempt_error /= 2.0;
                }
                _ => {
                    accepted = Some(result);
                    break;
                }
            }
        }
        let name = || doc.root.meshes[m].name.clone().unwrap_or_else(|| format!("mesh {m}"));
        let Some(result) = accepted else {
            if let Some((open, non_manifold)) = rejected {
                warnings.push(format!(
                    "{} primitive {p}: simplification opened {open} edges and added {non_manifold} non-manifold edges even at error {attempt_error}, kept original",
                    name()
                ));
            }
            continue;
        };
        if attempt_error < error {
            warnings.push(format!(
                "{} primitive {p}: simplified at error {attempt_error} instead of {error} to keep the topology",
                name()
            ));
        }
        if result.is_empty() {
            emptied.push((m, p));
            continue;
        }

        let mut remap: Vec<Option<u32>> = vec![None; adapter.vertex_count];
        let mut order = Vec::new();
        let new_indices: Vec<u32> = result
            .iter()
            .map(|&i| {
                *remap[i as usize].get_or_insert_with(|| {
                    order.push(i);
                    order.len() as u32 - 1
                })
            })
            .collect();
        doc.root.meshes[m].primitives[p] = rebuild(doc, &prim, &order, &new_indices);
    }

    emptied.sort_unstable_by(|a, b| b.cmp(a));
    for (m, p) in emptied {
        doc.root.meshes[m].primitives.remove(p);
    }
    for node in &mut doc.root.nodes {
        if node.mesh.is_some_and(|mi| doc.root.meshes[mi.value()].primitives.is_empty()) {
            node.mesh = None;
        }
    }
}
