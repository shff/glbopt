//! Every index reference in a glTF document, so properties can be remapped,
//! merged and pruned without each transform knowing the whole schema.

use gltf_json as json;
use json::{Index, Value};

use crate::doc::Doc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Accessor,
    Mesh,
    Material,
    Texture,
    Image,
    Sampler,
    Node,
    Skin,
    Camera,
    Scene,
    Animation,
}

const KINDS: usize = 11;

/// Called with each reference; returns the new index, or `None` to drop the reference.
pub type Visit<'a> = dyn FnMut(Kind, u32) -> Option<u32> + 'a;

fn opt<T>(f: &mut Visit, kind: Kind, index: &mut Option<Index<T>>) {
    if let Some(i) = *index {
        *index = f(kind, i.value() as u32).map(Index::new);
    }
}

fn req<T>(f: &mut Visit, kind: Kind, index: &mut Index<T>) {
    if let Some(n) = f(kind, index.value() as u32) {
        *index = Index::new(n);
    }
}

fn list<T>(f: &mut Visit, kind: Kind, indices: &mut Vec<Index<T>>) {
    *indices = indices
        .iter()
        .filter_map(|i| f(kind, i.value() as u32).map(Index::new))
        .collect();
}

fn value_index(f: &mut Visit, kind: Kind, value: &mut Value) {
    if let Some(i) = value.as_u64()
        && let Some(n) = f(kind, i as u32) {
            *value = Value::from(n);
        }
}

/// Texture references inside material extensions: any `...Texture` object with an `index`.
pub fn walk_texture_infos(f: &mut Visit, value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                if (key.ends_with("Texture") || key.ends_with("texture"))
                    && let Some(index) = child.get_mut("index") {
                        value_index(f, Kind::Texture, index);
                    }
                walk_texture_infos(f, child);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|v| walk_texture_infos(f, v)),
        _ => {}
    }
}

pub fn walk_node(node: &mut json::Node, f: &mut Visit) {
    opt(f, Kind::Camera, &mut node.camera);
    opt(f, Kind::Mesh, &mut node.mesh);
    opt(f, Kind::Skin, &mut node.skin);
    if let Some(children) = &mut node.children {
        list(f, Kind::Node, children);
    }
    if let Some(ext) = &mut node.extensions
        && let Some(attrs) = ext
            .others
            .get_mut("EXT_mesh_gpu_instancing")
            .and_then(|v| v.get_mut("attributes"))
            .and_then(Value::as_object_mut)
        {
            attrs.values_mut().for_each(|v| value_index(f, Kind::Accessor, v));
        }
}

pub fn walk_mesh(mesh: &mut json::Mesh, f: &mut Visit) {
    for prim in &mut mesh.primitives {
        prim.attributes.values_mut().for_each(|a| req(f, Kind::Accessor, a));
        opt(f, Kind::Accessor, &mut prim.indices);
        opt(f, Kind::Material, &mut prim.material);
        for t in prim.targets.iter_mut().flatten() {
            opt(f, Kind::Accessor, &mut t.positions);
            opt(f, Kind::Accessor, &mut t.normals);
            opt(f, Kind::Accessor, &mut t.tangents);
        }
        if let Some(mappings) = prim
            .extensions
            .as_mut()
            .and_then(|e| e.others.get_mut("KHR_materials_variants"))
            .and_then(|v| v.get_mut("mappings"))
            .and_then(Value::as_array_mut)
        {
            for m in mappings {
                if let Some(material) = m.get_mut("material") {
                    value_index(f, Kind::Material, material);
                }
            }
        }
    }
}

macro_rules! texture_ref {
    ($f:expr, $field:expr) => {
        if let Some(info) = &mut $field {
            match $f(Kind::Texture, info.index.value() as u32) {
                Some(n) => info.index = Index::new(n),
                None => $field = None,
            }
        }
    };
}

pub fn walk_material(material: &mut json::Material, f: &mut Visit) {
    texture_ref!(f, material.pbr_metallic_roughness.base_color_texture);
    texture_ref!(f, material.pbr_metallic_roughness.metallic_roughness_texture);
    texture_ref!(f, material.normal_texture);
    texture_ref!(f, material.occlusion_texture);
    texture_ref!(f, material.emissive_texture);
    if let Some(ext) = &mut material.extensions {
        ext.others.values_mut().for_each(|v| walk_texture_infos(f, v));
    }
}

pub fn walk_texture(texture: &mut json::Texture, f: &mut Visit) {
    req(f, Kind::Image, &mut texture.source);
    opt(f, Kind::Sampler, &mut texture.sampler);
    if let Some(ext) = &mut texture.extensions {
        for v in ext.others.values_mut() {
            if let Some(source) = v.get_mut("source") {
                value_index(f, Kind::Image, source);
            }
        }
    }
}

pub fn walk_skin(skin: &mut json::Skin, f: &mut Visit) {
    opt(f, Kind::Accessor, &mut skin.inverse_bind_matrices);
    list(f, Kind::Node, &mut skin.joints);
    opt(f, Kind::Node, &mut skin.skeleton);
}

pub fn walk_animation(animation: &mut json::Animation, f: &mut Visit) {
    for s in &mut animation.samplers {
        req(f, Kind::Accessor, &mut s.input);
        req(f, Kind::Accessor, &mut s.output);
    }
    animation.channels.retain_mut(|c| match f(Kind::Node, c.target.node.value() as u32) {
        Some(n) => {
            c.target.node = Index::new(n);
            true
        }
        None => false,
    });
}

pub fn walk_scene(scene: &mut json::Scene, f: &mut Visit) {
    list(f, Kind::Node, &mut scene.nodes);
}

pub fn walk_all(root: &mut json::Root, f: &mut Visit) {
    root.nodes.iter_mut().for_each(|x| walk_node(x, f));
    root.meshes.iter_mut().for_each(|x| walk_mesh(x, f));
    root.materials.iter_mut().for_each(|x| walk_material(x, f));
    root.textures.iter_mut().for_each(|x| walk_texture(x, f));
    root.skins.iter_mut().for_each(|x| walk_skin(x, f));
    root.animations.iter_mut().for_each(|x| walk_animation(x, f));
    root.scenes.iter_mut().for_each(|x| walk_scene(x, f));
    if let Some(s) = root.scene {
        root.scene = f(Kind::Scene, s.value() as u32).map(Index::new);
    }
}

/// Points every reference of `kind` at `map[old]`.
pub fn remap(doc: &mut Doc, kind: Kind, map: &[u32]) {
    walk_all(&mut doc.root, &mut |k, i| Some(if k == kind { map[i as usize] } else { i }));
}

fn lens(root: &json::Root) -> [usize; KINDS] {
    [
        root.accessors.len(),
        root.meshes.len(),
        root.materials.len(),
        root.textures.len(),
        root.images.len(),
        root.samplers.len(),
        root.nodes.len(),
        root.skins.len(),
        root.cameras.len(),
        root.scenes.len(),
        root.animations.len(),
    ]
}

fn has_extras(extras: &json::Extras) -> bool {
    extras.as_ref().is_some_and(|e| !matches!(e.get().trim(), "{}" | "null"))
}

fn extras_seeds(root: &json::Root) -> Vec<(Kind, usize)> {
    fn seeds<T>(out: &mut Vec<(Kind, usize)>, kind: Kind, items: &[T], extras: impl Fn(&T) -> &json::Extras) {
        out.extend(items.iter().enumerate().filter(|(_, x)| has_extras(extras(x))).map(|(i, _)| (kind, i)));
    }
    let mut out = Vec::new();
    seeds(&mut out, Kind::Accessor, &root.accessors, |x| &x.extras);
    seeds(&mut out, Kind::Mesh, &root.meshes, |x| &x.extras);
    seeds(&mut out, Kind::Material, &root.materials, |x| &x.extras);
    seeds(&mut out, Kind::Texture, &root.textures, |x| &x.extras);
    seeds(&mut out, Kind::Image, &root.images, |x| &x.extras);
    seeds(&mut out, Kind::Sampler, &root.samplers, |x| &x.extras);
    seeds(&mut out, Kind::Node, &root.nodes, |x| &x.extras);
    seeds(&mut out, Kind::Skin, &root.skins, |x| &x.extras);
    seeds(&mut out, Kind::Camera, &root.cameras, |x| &x.extras);
    out
}

fn retain_marked<T>(items: &mut Vec<T>, keep: &[bool]) {
    let mut i = 0;
    items.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

/// Removes every property that cannot be reached from a scene or an animation.
/// With `keep_extras`, unreachable properties that carry extras are kept too.
pub fn compact(doc: &mut Doc, keep_extras: bool) {
    let root = &mut doc.root;
    let lens = lens(root);
    let mut reached: Vec<Vec<bool>> = lens.iter().map(|&n| vec![false; n]).collect();
    let mut stack: Vec<(Kind, usize)> = Vec::new();

    stack.extend((0..root.scenes.len()).map(|i| (Kind::Scene, i)));
    stack.extend((0..root.animations.len()).filter(|&i| !root.animations[i].channels.is_empty()).map(|i| (Kind::Animation, i)));
    if keep_extras {
        stack.extend(extras_seeds(root));
    }
    for &(k, i) in &stack {
        reached[k as usize][i] = true;
    }

    while let Some((kind, i)) = stack.pop() {
        let mut visit = |k: Kind, j: u32| {
            let slot = &mut reached[k as usize];
            if (j as usize) < slot.len() && !slot[j as usize] {
                slot[j as usize] = true;
                stack.push((k, j as usize));
            }
            Some(j)
        };
        match kind {
            Kind::Node => walk_node(&mut root.nodes[i], &mut visit),
            Kind::Mesh => walk_mesh(&mut root.meshes[i], &mut visit),
            Kind::Material => walk_material(&mut root.materials[i], &mut visit),
            Kind::Texture => walk_texture(&mut root.textures[i], &mut visit),
            Kind::Skin => walk_skin(&mut root.skins[i], &mut visit),
            Kind::Animation => walk_animation(&mut root.animations[i], &mut visit),
            Kind::Scene => walk_scene(&mut root.scenes[i], &mut visit),
            Kind::Accessor | Kind::Image | Kind::Sampler | Kind::Camera => {}
        }
    }

    let maps: Vec<Vec<Option<u32>>> = reached
        .iter()
        .map(|marks| {
            let mut next = 0;
            marks
                .iter()
                .map(|&m| {
                    m.then(|| {
                        next += 1;
                        next - 1
                    })
                })
                .collect()
        })
        .collect();

    retain_marked(&mut root.accessors, &reached[Kind::Accessor as usize]);
    retain_marked(&mut doc.data, &reached[Kind::Accessor as usize]);
    retain_marked(&mut root.meshes, &reached[Kind::Mesh as usize]);
    retain_marked(&mut root.materials, &reached[Kind::Material as usize]);
    retain_marked(&mut root.textures, &reached[Kind::Texture as usize]);
    retain_marked(&mut root.images, &reached[Kind::Image as usize]);
    retain_marked(&mut doc.images, &reached[Kind::Image as usize]);
    retain_marked(&mut root.samplers, &reached[Kind::Sampler as usize]);
    retain_marked(&mut root.nodes, &reached[Kind::Node as usize]);
    retain_marked(&mut root.skins, &reached[Kind::Skin as usize]);
    retain_marked(&mut root.cameras, &reached[Kind::Camera as usize]);
    retain_marked(&mut root.scenes, &reached[Kind::Scene as usize]);
    retain_marked(&mut root.animations, &reached[Kind::Animation as usize]);

    walk_all(root, &mut |k, i| maps[k as usize].get(i as usize).copied().flatten());
}
