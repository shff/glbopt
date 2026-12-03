use std::collections::{BTreeMap, HashSet};

use gltf_json as json;
use json::accessor::ComponentType;
use json::animation::Property;
use json::mesh::{Mode, Primitive, Semantic};
use json::validation::Checked;
use json::Index;

use crate::doc::{self, Doc, f32_bytes};
use crate::refs;

/// Column-major 4x4 matrix.
type Mat4 = [f32; 16];

const IDENTITY: Mat4 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[col * 4 + k]).sum();
        }
    }
    out
}

fn local_matrix(node: &json::Node) -> Mat4 {
    if let Some(m) = node.matrix {
        return m;
    }
    let [tx, ty, tz] = node.translation.unwrap_or([0.0; 3]);
    let [x, y, z, w] = node.rotation.map_or([0.0, 0.0, 0.0, 1.0], |r| r.0);
    let [sx, sy, sz] = node.scale.unwrap_or([1.0; 3]);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz, wx, wy, wz) = (x * y, x * z, y * z, w * x, w * y, w * z);
    [
        (1.0 - 2.0 * (yy + zz)) * sx,
        2.0 * (xy + wz) * sx,
        2.0 * (xz - wy) * sx,
        0.0,
        2.0 * (xy - wz) * sy,
        (1.0 - 2.0 * (xx + zz)) * sy,
        2.0 * (yz + wx) * sy,
        0.0,
        2.0 * (xz + wy) * sz,
        2.0 * (yz - wx) * sz,
        (1.0 - 2.0 * (xx + yy)) * sz,
        0.0,
        tx,
        ty,
        tz,
        1.0,
    ]
}

fn is_identity(m: &Mat4) -> bool {
    m.iter().zip(&IDENTITY).all(|(a, b)| (a - b).abs() < 1e-7)
}

fn set_matrix(node: &mut json::Node, m: Mat4) {
    node.matrix = (!is_identity(&m)).then_some(m);
    node.translation = None;
    node.rotation = None;
    node.scale = None;
}

fn det3(m: &Mat4) -> f32 {
    m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2])
}

/// Inverse transpose of the upper 3x3, as a column-major 3x3.
fn normal_matrix(m: &Mat4) -> [f32; 9] {
    let d = det3(m);
    let d = if d.abs() < f32::EPSILON { 1.0 } else { d };
    let (a, b, c, e, f, g, h, i, j) = (m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]);
    // Cofactors of the row-major matrix [[a b c] [e f g] [h i j]] are its inverse transpose times det.
    [
        (f * j - g * i) / d,
        -(b * j - c * i) / d,
        (b * g - c * f) / d,
        -(e * j - g * h) / d,
        (a * j - c * h) / d,
        -(a * g - c * e) / d,
        (e * i - f * h) / d,
        -(a * i - b * h) / d,
        (a * f - b * e) / d,
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 { [v[0] / len, v[1] / len, v[2] / len] } else { v }
}

fn parents(root: &json::Root) -> Vec<Option<usize>> {
    let mut parents = vec![None; root.nodes.len()];
    for (i, node) in root.nodes.iter().enumerate() {
        for c in node.children.iter().flatten() {
            parents[c.value()] = Some(i);
        }
    }
    parents
}

fn has_ancestor_in(mut i: usize, set: &HashSet<usize>, parents: &[Option<usize>]) -> bool {
    let mut steps = 0;
    while let Some(p) = parents[i] {
        if set.contains(&p) || steps > parents.len() {
            return set.contains(&p);
        }
        i = p;
        steps += 1;
    }
    false
}

fn top_ancestor(mut i: usize, parents: &[Option<usize>]) -> usize {
    let mut steps = 0;
    while let Some(p) = parents[i] {
        if steps > parents.len() {
            break;
        }
        i = p;
        steps += 1;
    }
    i
}

fn world_matrices(root: &json::Root, parents: &[Option<usize>]) -> Vec<Mat4> {
    (0..root.nodes.len())
        .map(|i| {
            let mut m = local_matrix(&root.nodes[i]);
            let mut current = i;
            let mut steps = 0;
            while let Some(p) = parents[current] {
                if steps > parents.len() {
                    break;
                }
                m = mul(&local_matrix(&root.nodes[p]), &m);
                current = p;
                steps += 1;
            }
            m
        })
        .collect()
}

fn joints(root: &json::Root) -> HashSet<usize> {
    root.skins.iter().flat_map(|s| s.joints.iter().map(|j| j.value())).collect()
}

fn animated(root: &json::Root, include_weights: bool) -> HashSet<usize> {
    root.animations
        .iter()
        .flat_map(|a| &a.channels)
        .filter(|c| include_weights || !matches!(c.target.path, Checked::Valid(Property::MorphTargetWeights)))
        .map(|c| c.target.node.value())
        .collect()
}

fn remove_child(root: &mut json::Root, parent: usize, child: usize) {
    if let Some(children) = &mut root.nodes[parent].children {
        children.retain(|c| c.value() != child);
        if children.is_empty() {
            root.nodes[parent].children = None;
        }
    }
}

/// Moves every node that is not skinned or animated to the scene root, baking
/// its world transform into it.
pub fn flatten(doc: &mut Doc) {
    let root = &mut doc.root;
    let parents = parents(root);
    let joints = joints(root);
    let animated = animated(root, false);
    let world = world_matrices(root, &parents);

    for i in 0..root.nodes.len() {
        let Some(parent) = parents[i] else { continue };
        if animated.contains(&i) || has_ancestor_in(i, &joints, &parents) || has_ancestor_in(i, &animated, &parents) {
            continue;
        }
        let top = top_ancestor(i, &parents);
        remove_child(root, parent, i);
        set_matrix(&mut root.nodes[i], world[i]);
        for scene in &mut root.scenes {
            if scene.nodes.iter().any(|n| n.value() == top) {
                scene.nodes.push(Index::new(i as u32));
            }
        }
    }
    remove_empty_leaves(doc);
}

/// Removes nodes that hold nothing, then everything that became unreachable.
pub fn remove_empty_leaves(doc: &mut Doc) {
    let root = &mut doc.root;
    let mut protected = joints(root);
    protected.extend(animated(root, true));
    protected.extend(root.skins.iter().filter_map(|s| s.skeleton.map(|n| n.value())));

    loop {
        let empty: HashSet<usize> = root
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, n)| {
                !protected.contains(i)
                    && n.children.as_ref().is_none_or(|c| c.is_empty())
                    && n.mesh.is_none()
                    && n.camera.is_none()
                    && n.skin.is_none()
                    && n.extensions.as_ref().is_none_or(|e| e.others.is_empty())
            })
            .map(|(i, _)| i)
            .collect();
        let mut changed = false;
        for scene in &mut root.scenes {
            let before = scene.nodes.len();
            scene.nodes.retain(|n| !empty.contains(&n.value()));
            changed |= scene.nodes.len() != before;
        }
        for node in &mut root.nodes {
            if let Some(children) = &mut node.children {
                let before = children.len();
                children.retain(|c| !empty.contains(&c.value()));
                changed |= children.len() != before;
                if children.is_empty() {
                    node.children = None;
                }
            }
        }
        if !changed {
            break;
        }
    }
    refs::compact(doc, true);
}

#[derive(Clone, Copy)]
enum Parent {
    Scene(usize),
    Node(usize),
}

fn joinable_mode(prim: &Primitive) -> bool {
    matches!(prim.mode, Checked::Valid(Mode::Triangles | Mode::Lines | Mode::Points))
}

fn transformable(doc: &Doc, prim: &Primitive) -> bool {
    prim.attributes.iter().all(|(semantic, acc)| match semantic {
        Checked::Valid(Semantic::Positions | Semantic::Normals | Semantic::Tangents) => {
            doc::component(&doc.root.accessors[acc.value()]) == ComponentType::F32
        }
        _ => true,
    })
}

fn prim_key(doc: &Doc, prim: &Primitive) -> String {
    let mut key = format!("{:?}|{:?}", prim.material.map(|m| m.value()), prim.mode);
    for (semantic, acc) in &prim.attributes {
        let a = &doc.root.accessors[acc.value()];
        key += &format!(
            "|{}:{}:{}:{}",
            doc::semantic_name(semantic),
            doc::component(a).as_gl_enum(),
            doc::ty(a) as u32,
            a.normalized
        );
    }
    key
}

fn transform_attribute(semantic: &Checked<Semantic>, values: &[f32], m: &Mat4) -> Option<Vec<f32>> {
    let flip = if det3(m) < 0.0 { -1.0 } else { 1.0 };
    match semantic {
        Checked::Valid(Semantic::Positions) => Some(
            values
                .chunks_exact(3)
                .flat_map(|p| {
                    (0..3).map(move |r| m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r])
                })
                .collect(),
        ),
        Checked::Valid(Semantic::Normals) => {
            let n = normal_matrix(m);
            Some(
                values
                    .chunks_exact(3)
                    .flat_map(|v| normalize([0, 1, 2].map(|r| n[r] * v[0] + n[3 + r] * v[1] + n[6 + r] * v[2])))
                    .collect(),
            )
        }
        Checked::Valid(Semantic::Tangents) => Some(
            values
                .chunks_exact(4)
                .flat_map(|v| {
                    let [x, y, z] = normalize([0, 1, 2].map(|r| m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2]));
                    [x, y, z, v[3] * flip]
                })
                .collect(),
        ),
        _ => None,
    }
}

fn join_primitives(doc: &mut Doc, members: &[(usize, usize)]) -> Primitive {
    let (n0, p0) = members[0];
    let template = doc.root.meshes[doc.root.nodes[n0].mesh.unwrap().value()].primitives[p0].clone();
    let semantics: Vec<_> = template.attributes.keys().cloned().collect();
    let mut data: Vec<Vec<u8>> = vec![Vec::new(); semantics.len()];
    let mut indices: Vec<u32> = Vec::new();
    let mut base = 0u32;

    for &(ni, pi) in members {
        let node = &doc.root.nodes[ni];
        let m = local_matrix(node);
        let prim = &doc.root.meshes[node.mesh.unwrap().value()].primitives[pi];
        let position = prim.attributes[&Checked::Valid(Semantic::Positions)].value() as u32;
        let count = doc.accessor_count(position) as u32;
        for (k, semantic) in semantics.iter().enumerate() {
            let acc = prim.attributes[semantic].value() as u32;
            let transformed = if is_identity(&m) {
                None
            } else {
                transform_attribute(semantic, &doc.read_f32(acc), &m)
            };
            match transformed {
                Some(values) => data[k].extend(f32_bytes(&values)),
                None => data[k].extend_from_slice(&doc.data[acc as usize]),
            }
        }
        let mut local: Vec<u32> = match prim.indices {
            Some(i) => doc.read_u32(i.value() as u32),
            None => (0..count).collect(),
        };
        if det3(&m) < 0.0 && matches!(prim.mode, Checked::Valid(Mode::Triangles)) {
            local.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        }
        indices.extend(local.iter().map(|i| i + base));
        base += count;
    }

    let mut joined = template.clone();
    for (k, semantic) in semantics.iter().enumerate() {
        let like = template.attributes[semantic].value() as u32;
        let acc = doc.add_like(like, std::mem::take(&mut data[k]));
        joined.attributes.insert(semantic.clone(), Index::new(acc));
    }
    joined.indices = Some(Index::new(doc.add_indices(&indices, base as usize)));
    joined
}

/// Merges compatible primitives of sibling nodes into one mesh per parent.
/// Named nodes and meshes are kept separate.
pub fn join(doc: &mut Doc) {
    let mut groups: Vec<(Parent, Vec<usize>)> = doc
        .root
        .scenes
        .iter()
        .enumerate()
        .map(|(i, s)| (Parent::Scene(i), s.nodes.iter().map(|n| n.value()).collect()))
        .collect();
    groups.extend(doc.root.nodes.iter().enumerate().filter_map(|(i, n)| {
        n.children.as_ref().map(|c| (Parent::Node(i), c.iter().map(|x| x.value()).collect()))
    }));

    let joints = joints(&doc.root);
    let animated = animated(&doc.root, true);
    let mut removed: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (parent, children) in groups {
        let mut buckets: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
        for &ni in &children {
            let node = &doc.root.nodes[ni];
            let Some(mi) = node.mesh.map(|m| m.value()) else { continue };
            let mesh = &doc.root.meshes[mi];
            if node.skin.is_some()
                || node.weights.is_some()
                || node.name.is_some()
                || node.extensions.as_ref().is_some_and(|e| !e.others.is_empty())
                || animated.contains(&ni)
                || joints.contains(&ni)
                || mesh.name.is_some()
                || mesh.weights.is_some()
            {
                continue;
            }
            let identity = is_identity(&local_matrix(node));
            for (pi, prim) in mesh.primitives.iter().enumerate() {
                if prim.targets.is_some()
                    || prim.extensions.as_ref().is_some_and(|e| !e.others.is_empty())
                    || !joinable_mode(prim)
                    || !prim.attributes.contains_key(&Checked::Valid(Semantic::Positions))
                    || (!identity && !transformable(doc, prim))
                {
                    continue;
                }
                buckets.entry(prim_key(doc, prim)).or_default().push((ni, pi));
            }
        }
        for members in buckets.into_values().filter(|m| m.len() > 1) {
            let joined = join_primitives(doc, &members);
            doc.root.meshes.push(json::Mesh {
                extensions: None,
                extras: Default::default(),
                name: None,
                primitives: vec![joined],
                weights: None,
            });
            doc.root.nodes.push(json::Node {
                mesh: Some(Index::new((doc.root.meshes.len() - 1) as u32)),
                ..Default::default()
            });
            let new_node = Index::new((doc.root.nodes.len() - 1) as u32);
            match parent {
                Parent::Scene(s) => doc.root.scenes[s].nodes.push(new_node),
                Parent::Node(n) => doc.root.nodes[n].children.get_or_insert_with(Vec::new).push(new_node),
            }
            for &(ni, pi) in &members {
                removed.entry(ni).or_default().push(pi);
            }
        }
    }

    if removed.is_empty() {
        return;
    }
    // Source meshes may be shared with other nodes, so each node gets a copy of
    // its mesh without the joined primitives.
    for (ni, joined) in removed {
        let mesh = &doc.root.meshes[doc.root.nodes[ni].mesh.unwrap().value()];
        let mut rest = mesh.clone();
        rest.primitives = mesh
            .primitives
            .iter()
            .enumerate()
            .filter(|(pi, _)| !joined.contains(pi))
            .map(|(_, p)| p.clone())
            .collect();
        doc.root.nodes[ni].mesh = if rest.primitives.is_empty() {
            None
        } else {
            doc.root.meshes.push(rest);
            Some(Index::new((doc.root.meshes.len() - 1) as u32))
        };
    }
    remove_empty_leaves(doc);
}
