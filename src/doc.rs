use std::collections::{HashMap, HashSet};
use std::path::Path;

use gltf_json as json;
use json::accessor::{ComponentType, GenericComponentType, IndexComponentType, Type, sparse};
use json::buffer::{Stride, Target, View};
use json::image::MimeType;
use json::mesh::Semantic;
use json::validation::{Checked, USize64};
use json::{Index, Value};

use crate::draco;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A glTF document with every accessor decoded to tightly packed bytes and every
/// image loaded into memory. Buffers and buffer views only exist while reading
/// and writing.
pub struct Doc {
    pub root: json::Root,
    pub data: Vec<Vec<u8>>,
    pub images: Vec<Vec<u8>>,
    /// Bytes read from disk: the file plus any external buffers and images.
    pub input_size: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Index,
    Vertex,
    InverseBind,
    Other,
}

pub fn component(a: &json::Accessor) -> ComponentType {
    match a.component_type {
        Checked::Valid(GenericComponentType(c)) => c,
        Checked::Invalid => ComponentType::F32,
    }
}

pub fn ty(a: &json::Accessor) -> Type {
    match a.type_ {
        Checked::Valid(t) => t,
        Checked::Invalid => Type::Scalar,
    }
}

pub fn element_size(a: &json::Accessor) -> usize {
    component(a).size() * ty(a).multiplicity()
}

pub fn count(a: &json::Accessor) -> usize {
    a.count.0 as usize
}

pub fn decode_f32(bytes: &[u8], c: ComponentType, normalized: bool) -> Vec<f32> {
    match c {
        ComponentType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        ComponentType::U32 => bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32)
            .collect(),
        ComponentType::U8 => bytes
            .iter()
            .map(|&v| if normalized { v as f32 / 255.0 } else { v as f32 })
            .collect(),
        ComponentType::I8 => bytes
            .iter()
            .map(|&v| {
                let v = v as i8 as f32;
                if normalized { (v / 127.0).max(-1.0) } else { v }
            })
            .collect(),
        ComponentType::U16 => bytes
            .chunks_exact(2)
            .map(|b| {
                let v = u16::from_le_bytes([b[0], b[1]]) as f32;
                if normalized { v / 65535.0 } else { v }
            })
            .collect(),
        ComponentType::I16 => bytes
            .chunks_exact(2)
            .map(|b| {
                let v = i16::from_le_bytes([b[0], b[1]]) as f32;
                if normalized { (v / 32767.0).max(-1.0) } else { v }
            })
            .collect(),
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl Doc {
    pub fn add_accessor(
        &mut self,
        component: ComponentType,
        ty: Type,
        normalized: bool,
        data: Vec<u8>,
    ) -> u32 {
        let count = data.len() / (component.size() * ty.multiplicity());
        self.root.accessors.push(json::Accessor {
            buffer_view: None,
            byte_offset: None,
            count: USize64(count as u64),
            component_type: Checked::Valid(GenericComponentType(component)),
            extensions: None,
            extras: Default::default(),
            type_: Checked::Valid(ty),
            min: None,
            max: None,
            name: None,
            normalized,
            sparse: None,
        });
        self.data.push(data);
        (self.root.accessors.len() - 1) as u32
    }

    /// Adds an accessor with the same layout as `like`.
    pub fn add_like(&mut self, like: u32, data: Vec<u8>) -> u32 {
        let a = &self.root.accessors[like as usize];
        let (c, t, n) = (component(a), ty(a), a.normalized);
        self.add_accessor(c, t, n, data)
    }

    pub fn add_indices(&mut self, indices: &[u32], vertex_count: usize) -> u32 {
        if vertex_count <= u16::MAX as usize {
            let bytes = indices.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect();
            self.add_accessor(ComponentType::U16, Type::Scalar, false, bytes)
        } else {
            let bytes = indices.iter().flat_map(|&i| i.to_le_bytes()).collect();
            self.add_accessor(ComponentType::U32, Type::Scalar, false, bytes)
        }
    }

    pub fn read_f32(&self, index: u32) -> Vec<f32> {
        let a = &self.root.accessors[index as usize];
        decode_f32(&self.data[index as usize], component(a), a.normalized)
    }

    pub fn read_u32(&self, index: u32) -> Vec<u32> {
        let a = &self.root.accessors[index as usize];
        let bytes = &self.data[index as usize];
        match component(a) {
            ComponentType::U8 => bytes.iter().map(|&v| v as u32).collect(),
            ComponentType::U16 => bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
                .collect(),
            ComponentType::U32 => bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            c => decode_f32(bytes, c, false).iter().map(|&v| v as u32).collect(),
        }
    }

    pub fn accessor_count(&self, index: u32) -> usize {
        count(&self.root.accessors[index as usize])
    }
}

pub fn accessor_usage(root: &json::Root) -> Vec<Usage> {
    let mut usage = vec![Usage::Other; root.accessors.len()];
    for prim in root.meshes.iter().flat_map(|m| &m.primitives) {
        if let Some(i) = prim.indices {
            usage[i.value()] = Usage::Index;
        }
        for a in prim.attributes.values() {
            usage[a.value()] = Usage::Vertex;
        }
        for t in prim.targets.iter().flatten() {
            for a in [t.positions, t.normals, t.tangents].into_iter().flatten() {
                usage[a.value()] = Usage::Vertex;
            }
        }
    }
    for a in root.skins.iter().filter_map(|s| s.inverse_bind_matrices) {
        usage[a.value()] = Usage::InverseBind;
    }
    usage
}

pub fn semantic_name(semantic: &Checked<Semantic>) -> String {
    match semantic {
        Checked::Valid(Semantic::Positions) => "POSITION".into(),
        Checked::Valid(Semantic::Normals) => "NORMAL".into(),
        Checked::Valid(Semantic::Tangents) => "TANGENT".into(),
        Checked::Valid(Semantic::Colors(n)) => format!("COLOR_{n}"),
        Checked::Valid(Semantic::TexCoords(n)) => format!("TEXCOORD_{n}"),
        Checked::Valid(Semantic::Joints(n)) => format!("JOINTS_{n}"),
        Checked::Valid(Semantic::Weights(n)) => format!("WEIGHTS_{n}"),
        Checked::Valid(Semantic::Extras(name)) => format!("_{name}"),
        Checked::Invalid => String::new(),
    }
}

pub fn detect_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.starts_with(&[0xAB, b'K', b'T', b'X', b' ', b'2', b'0', 0xBB]) {
        Some("image/ktx2")
    } else {
        None
    }
}

// ---------------------------------------------------------------- reading

pub fn read(path: &Path) -> Result<Doc> {
    let bytes = std::fs::read(path)?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let (json_bytes, bin) = if bytes.starts_with(b"glTF") {
        parse_glb(&bytes)?
    } else {
        (&bytes[..], None)
    };
    let mut root: json::Root = serde_json::from_slice(json_bytes)?;

    if root.extensions_used.iter().any(|e| e == "EXT_meshopt_compression") {
        return Err("EXT_meshopt_compression input is not supported".into());
    }
    for a in &root.accessors {
        if matches!(a.component_type, Checked::Invalid) || matches!(a.type_, Checked::Invalid) {
            return Err("invalid accessor component type or type".into());
        }
    }

    let buffers = root
        .buffers
        .iter()
        .map(|b| load_uri(b.uri.as_deref(), bin, dir))
        .collect::<Result<Vec<_>>>()?;
    let views = root
        .buffer_views
        .iter()
        .map(|v| -> Result<&[u8]> {
            let buffer = buffers.get(v.buffer.value()).ok_or("bufferView has an invalid buffer")?;
            let offset = v.byte_offset.map_or(0, |o| o.0 as usize);
            let end = offset + v.byte_length.0 as usize;
            Ok(buffer.get(offset..end).ok_or("bufferView is out of range")?)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut data = root
        .accessors
        .iter()
        .map(|a| decode_accessor(a, &root.buffer_views, &views))
        .collect::<Result<Vec<_>>>()?;
    let images = root
        .images
        .iter()
        .map(|img| -> Result<Vec<u8>> {
            match img.buffer_view {
                Some(bv) => Ok(views.get(bv.value()).ok_or("image has an invalid bufferView")?.to_vec()),
                None => load_uri(img.uri.as_deref(), None, dir),
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let external = |uri: &Option<String>| uri.as_deref().is_some_and(|u| !u.starts_with("data:"));
    let mut input_size = bytes.len() as u64;
    input_size += root.buffers.iter().zip(&buffers).filter(|(b, _)| external(&b.uri)).map(|(_, d)| d.len() as u64).sum::<u64>();
    input_size += root
        .images
        .iter()
        .zip(&images)
        .filter(|(i, _)| i.buffer_view.is_none() && external(&i.uri))
        .map(|(_, d)| d.len() as u64)
        .sum::<u64>();

    let had_draco = decode_draco_primitives(&mut root, &mut data, &views)?;
    if had_draco {
        root.extensions_used.retain(|e| e != "KHR_draco_mesh_compression");
        root.extensions_required.retain(|e| e != "KHR_draco_mesh_compression");
    }

    for a in &mut root.accessors {
        a.buffer_view = None;
        a.byte_offset = None;
        a.sparse = None;
    }
    for (img, bytes) in root.images.iter_mut().zip(&images) {
        img.buffer_view = None;
        img.uri = None;
        if let Some(mime) = detect_mime(bytes) {
            img.mime_type = Some(MimeType(mime.into()));
        }
    }
    root.buffers.clear();
    root.buffer_views.clear();

    if root.scenes.is_empty() && !root.nodes.is_empty() {
        let children: HashSet<usize> = root
            .nodes
            .iter()
            .flat_map(|n| n.children.iter().flatten().map(|c| c.value()))
            .collect();
        let nodes = (0..root.nodes.len())
            .filter(|i| !children.contains(i))
            .map(|i| Index::new(i as u32))
            .collect();
        root.scenes.push(json::Scene {
            extensions: None,
            extras: Default::default(),
            name: None,
            nodes,
        });
        root.scene = Some(Index::new(0));
    }

    Ok(Doc { root, data, images, input_size })
}

fn parse_glb(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>)> {
    let u32_at = |o: usize| -> Result<u32> {
        let b = bytes.get(o..o + 4).ok_or("truncated GLB")?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if u32_at(4)? != 2 {
        return Err("only GLB version 2 is supported".into());
    }
    let total = (u32_at(8)? as usize).min(bytes.len());
    let (mut offset, mut json, mut bin) = (12, None, None);
    while offset + 8 <= total {
        let len = u32_at(offset)? as usize;
        let kind = u32_at(offset + 4)?;
        let chunk = bytes.get(offset + 8..offset + 8 + len).ok_or("truncated GLB chunk")?;
        match kind {
            0x4E4F_534A => json = Some(chunk),
            0x004E_4942 if bin.is_none() => bin = Some(chunk),
            _ => {}
        }
        offset += 8 + len;
    }
    Ok((json.ok_or("GLB has no JSON chunk")?, bin))
}

fn load_uri(uri: Option<&str>, bin: Option<&[u8]>, dir: &Path) -> Result<Vec<u8>> {
    match uri {
        None => Ok(bin.ok_or("resource has no uri and the file has no binary chunk")?.to_vec()),
        Some(u) if u.starts_with("data:") => {
            let comma = u.find(',').ok_or("malformed data uri")?;
            let (meta, payload) = (&u[..comma], &u[comma + 1..]);
            if meta.ends_with(";base64") {
                base64_decode(payload)
            } else {
                Ok(percent_decode(payload))
            }
        }
        Some(u) => {
            let path = dir.join(String::from_utf8_lossy(&percent_decode(u)).as_ref());
            std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()).into())
        }
    }
}

fn percent_decode(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        if bytes[i] == b'%' && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn base64_decode(s: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return Err("invalid base64 in data uri".into()),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

fn decode_accessor(a: &json::Accessor, views: &[View], view_bytes: &[&[u8]]) -> Result<Vec<u8>> {
    let size = element_size(a);
    let n = count(a);
    let mut out = vec![0u8; size * n];
    if let Some(bv) = a.buffer_view {
        let bytes = view_bytes.get(bv.value()).ok_or("accessor has an invalid bufferView")?;
        let stride = views[bv.value()].byte_stride.map_or(size, |s| s.0);
        let offset = a.byte_offset.map_or(0, |o| o.0 as usize);
        for i in 0..n {
            let start = offset + i * stride;
            let src = bytes.get(start..start + size).ok_or("accessor is out of range")?;
            out[i * size..(i + 1) * size].copy_from_slice(src);
        }
    }
    if let Some(sp) = &a.sparse {
        let k = sp.count.0 as usize;
        let index_type = match sp.indices.component_type {
            Checked::Valid(IndexComponentType(c)) => c,
            Checked::Invalid => return Err("invalid sparse index type".into()),
        };
        let ib = view_bytes.get(sp.indices.buffer_view.value()).ok_or("invalid sparse bufferView")?;
        let ib = ib.get(sp.indices.byte_offset.0 as usize..).ok_or("sparse indices out of range")?;
        let vb = view_bytes.get(sp.values.buffer_view.value()).ok_or("invalid sparse bufferView")?;
        let vb = vb.get(sp.values.byte_offset.0 as usize..).ok_or("sparse values out of range")?;
        let indices = decode_f32(ib.get(..k * index_type.size()).ok_or("sparse indices out of range")?, index_type, false);
        for (j, &idx) in indices.iter().enumerate() {
            let idx = idx as usize;
            let src = vb.get(j * size..(j + 1) * size).ok_or("sparse values out of range")?;
            out.get_mut(idx * size..(idx + 1) * size).ok_or("sparse index out of range")?.copy_from_slice(src);
        }
    }
    Ok(out)
}

fn decode_draco_primitives(root: &mut json::Root, data: &mut [Vec<u8>], views: &[&[u8]]) -> Result<bool> {
    let mut found = false;
    for mesh in &mut root.meshes {
        for prim in &mut mesh.primitives {
            let Some(ext) = prim
                .extensions
                .as_ref()
                .and_then(|e| e.others.get("KHR_draco_mesh_compression"))
                .cloned()
            else {
                continue;
            };
            found = true;
            let view = ext["bufferView"].as_u64().ok_or("draco: missing bufferView")? as usize;
            let decoded = draco::decode(views.get(view).ok_or("draco: invalid bufferView")?)?;
            let ids = ext["attributes"].as_object().ok_or("draco: missing attributes")?;

            for (semantic, acc) in &prim.attributes {
                let Some(id) = ids.get(&semantic_name(semantic)).and_then(Value::as_u64) else {
                    continue;
                };
                let att = decoded.attributes.get(&(id as u32)).ok_or("draco: missing attribute")?;
                let a = &mut root.accessors[acc.value()];
                if att.components != ty(a).multiplicity() {
                    return Err("draco: attribute component count does not match its accessor".into());
                }
                if component(a) != att.component {
                    a.component_type = Checked::Valid(GenericComponentType(att.component));
                    a.normalized = att.normalized && att.component != ComponentType::F32;
                }
                a.count = USize64(decoded.point_count as u64);
                data[acc.value()] = att.data.clone();
            }
            if let Some(i) = prim.indices {
                let a = &mut root.accessors[i.value()];
                let (c, bytes): (ComponentType, Vec<u8>) = if decoded.point_count <= u16::MAX as usize {
                    (ComponentType::U16, decoded.indices.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect())
                } else {
                    (ComponentType::U32, decoded.indices.iter().flat_map(|&v| v.to_le_bytes()).collect())
                };
                a.component_type = Checked::Valid(GenericComponentType(c));
                a.count = USize64(decoded.indices.len() as u64);
                data[i.value()] = bytes;
            }
            if let Some(e) = prim.extensions.as_mut() {
                e.others.remove("KHR_draco_mesh_compression");
                if e.others.is_empty() {
                    prim.extensions = None;
                }
            }
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------- writing

struct Builder {
    datas: Vec<Vec<u8>>,
    views: Vec<View>,
    /// Shared views, one per usage. The validator rejects mixed usages in one view.
    groups: HashMap<Usage, usize>,
}

impl Builder {
    fn new_view(&mut self, target: Option<Target>, stride: Option<usize>) -> usize {
        self.views.push(View {
            buffer: Index::new(0),
            byte_length: USize64(0),
            byte_offset: None,
            byte_stride: stride.map(Stride),
            name: None,
            target: target.map(Checked::Valid),
            extensions: None,
            extras: Default::default(),
        });
        self.datas.push(Vec::new());
        self.views.len() - 1
    }

    fn append(&mut self, view: usize, bytes: &[u8]) -> usize {
        let d = &mut self.datas[view];
        d.resize(d.len().next_multiple_of(4), 0);
        let offset = d.len();
        d.extend_from_slice(bytes);
        offset
    }

    fn group(&mut self, usage: Usage) -> usize {
        if let Some(&view) = self.groups.get(&usage) {
            return view;
        }
        let target = (usage == Usage::Index).then_some(Target::ElementArrayBuffer);
        let view = self.new_view(target, None);
        self.groups.insert(usage, view);
        view
    }

    fn finish(mut self) -> (Vec<u8>, Vec<View>) {
        let mut bin = Vec::new();
        for (view, data) in self.views.iter_mut().zip(&self.datas) {
            bin.resize(bin.len().next_multiple_of(4), 0);
            view.byte_offset = Some(USize64(bin.len() as u64));
            view.byte_length = USize64(data.len() as u64);
            bin.extend_from_slice(data);
        }
        (bin, self.views)
    }
}

fn json_number(v: f32, c: ComponentType) -> Value {
    if c == ComponentType::F32 {
        let shortest: f64 = v.to_string().parse().unwrap_or(v as f64);
        serde_json::Number::from_f64(shortest).map_or(Value::Null, Value::Number)
    } else {
        Value::from(v as i64)
    }
}

fn bounds(bytes: &[u8], c: ComponentType, components: usize) -> (Value, Value) {
    let values = decode_f32(bytes, c, false);
    let mut min = vec![f32::INFINITY; components];
    let mut max = vec![f32::NEG_INFINITY; components];
    for element in values.chunks_exact(components) {
        for (k, &v) in element.iter().enumerate() {
            min[k] = min[k].min(v);
            max[k] = max[k].max(v);
        }
    }
    let to_json = |v: Vec<f32>| Value::Array(v.into_iter().map(|x| json_number(x, c)).collect());
    (to_json(min), to_json(max))
}

pub fn write(doc: &mut Doc, sparse_ratio: f32) -> Result<Vec<u8>> {
    let usage = accessor_usage(&doc.root);
    let mut needs_bounds = vec![false; doc.root.accessors.len()];
    for prim in doc.root.meshes.iter().flat_map(|m| &m.primitives) {
        if let Some(p) = prim.attributes.get(&Checked::Valid(Semantic::Positions)) {
            needs_bounds[p.value()] = true;
        }
        for p in prim.targets.iter().flatten().filter_map(|t| t.positions) {
            needs_bounds[p.value()] = true;
        }
    }
    for s in doc.root.animations.iter().flat_map(|a| &a.samplers) {
        needs_bounds[s.input.value()] = true;
    }

    let mut b = Builder { datas: Vec::new(), views: Vec::new(), groups: HashMap::new() };
    for (i, a) in doc.root.accessors.iter_mut().enumerate() {
        let bytes = &doc.data[i];
        let c = component(a);
        let size = element_size(a);
        let n = count(a);
        (a.min, a.max) = if needs_bounds[i] && n > 0 {
            let (min, max) = bounds(bytes, c, ty(a).multiplicity());
            (Some(min), Some(max))
        } else {
            (None, None)
        };
        a.buffer_view = None;
        a.byte_offset = None;
        a.sparse = None;
        if n == 0 {
            continue;
        }

        if usage[i] == Usage::Index {
            let view = b.group(Usage::Index);
            a.byte_offset = Some(USize64(b.append(view, bytes) as u64));
            a.buffer_view = Some(Index::new(view as u32));
            continue;
        }

        let nonzero: Vec<u32> = (0..n)
            .filter(|&e| bytes[e * size..(e + 1) * size].iter().any(|&x| x != 0))
            .map(|e| e as u32)
            .collect();
        if nonzero.is_empty() {
            continue;
        }
        if (nonzero.len() as f32) < sparse_ratio * n as f32 {
            let (index_type, index_bytes): (ComponentType, Vec<u8>) = if n <= 256 {
                (ComponentType::U8, nonzero.iter().map(|&e| e as u8).collect())
            } else if n <= 65536 {
                (ComponentType::U16, nonzero.iter().flat_map(|&e| (e as u16).to_le_bytes()).collect())
            } else {
                (ComponentType::U32, nonzero.iter().flat_map(|&e| e.to_le_bytes()).collect())
            };
            let values: Vec<u8> = nonzero
                .iter()
                .flat_map(|&e| bytes[e as usize * size..(e as usize + 1) * size].iter().copied())
                .collect();
            let view = b.group(if usage[i] == Usage::Vertex { Usage::Other } else { usage[i] });
            let index_offset = b.append(view, &index_bytes);
            let value_offset = b.append(view, &values);
            a.sparse = Some(sparse::Sparse {
                count: USize64(nonzero.len() as u64),
                indices: sparse::Indices {
                    buffer_view: Index::new(view as u32),
                    byte_offset: USize64(index_offset as u64),
                    component_type: Checked::Valid(IndexComponentType(index_type)),
                    extensions: None,
                    extras: Default::default(),
                },
                values: sparse::Values {
                    buffer_view: Index::new(view as u32),
                    byte_offset: USize64(value_offset as u64),
                    extensions: None,
                    extras: Default::default(),
                },
                extensions: None,
                extras: Default::default(),
            });
            continue;
        }

        if usage[i] == Usage::Vertex {
            let stride = size.next_multiple_of(4);
            let view = b.new_view(Some(Target::ArrayBuffer), (stride != size).then_some(stride));
            if stride == size {
                b.append(view, bytes);
            } else {
                let mut padded = vec![0u8; stride * n];
                for e in 0..n {
                    padded[e * stride..e * stride + size].copy_from_slice(&bytes[e * size..(e + 1) * size]);
                }
                b.append(view, &padded);
            }
            a.byte_offset = Some(USize64(0));
            a.buffer_view = Some(Index::new(view as u32));
        } else {
            let view = b.group(usage[i]);
            a.byte_offset = Some(USize64(b.append(view, bytes) as u64));
            a.buffer_view = Some(Index::new(view as u32));
        }
    }
    for (img, bytes) in doc.root.images.iter_mut().zip(&doc.images) {
        let view = b.new_view(None, None);
        b.append(view, bytes);
        img.buffer_view = Some(Index::new(view as u32));
        img.uri = None;
    }

    let (bin, views) = b.finish();
    doc.root.buffer_views = views;
    doc.root.buffers = if bin.is_empty() {
        Vec::new()
    } else {
        vec![json::Buffer {
            byte_length: USize64(bin.len() as u64),
            name: None,
            uri: None,
            extensions: None,
            extras: Default::default(),
        }]
    };

    let mut json_bytes = serde_json::to_vec(&doc.root)?;
    json_bytes.resize(json_bytes.len().next_multiple_of(4), b' ');
    let mut bin = bin;
    bin.resize(bin.len().next_multiple_of(4), 0);

    let total = 12 + 8 + json_bytes.len() + if bin.is_empty() { 0 } else { 8 + bin.len() };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if !bin.is_empty() {
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
    }
    Ok(out)
}
