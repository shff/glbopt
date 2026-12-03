use std::collections::HashMap;

use draco_core::decoder_buffer::DecoderBuffer;
use draco_core::draco_types::DataType;
use draco_core::geometry_indices::{FaceIndex, PointIndex};
use draco_core::mesh::Mesh;
use draco_core::mesh_decoder::MeshDecoder;
use gltf_json::accessor::ComponentType;

use crate::doc::Result;

#[derive(Clone)]
pub struct Attribute {
    pub component: ComponentType,
    pub components: usize,
    pub normalized: bool,
    pub data: Vec<u8>,
}

pub struct Decoded {
    pub point_count: usize,
    pub indices: Vec<u32>,
    /// Keyed by the attribute's Draco unique id, which is what glTF references.
    pub attributes: HashMap<u32, Attribute>,
}

fn component(data_type: DataType) -> Result<ComponentType> {
    Ok(match data_type {
        DataType::Int8 => ComponentType::I8,
        DataType::Uint8 => ComponentType::U8,
        DataType::Int16 => ComponentType::I16,
        DataType::Uint16 => ComponentType::U16,
        DataType::Uint32 => ComponentType::U32,
        DataType::Float32 => ComponentType::F32,
        other => return Err(format!("draco: unsupported attribute type {other:?}").into()),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Decoded> {
    let mut buffer = DecoderBuffer::new(bytes);
    let mut mesh = Mesh::new();
    MeshDecoder::new()
        .decode(&mut buffer, &mut mesh)
        .map_err(|e| format!("draco: {e:?}"))?;

    let point_count = mesh.num_points();
    let mut indices = Vec::with_capacity(mesh.num_faces() * 3);
    for f in 0..mesh.num_faces() {
        indices.extend(mesh.face(FaceIndex(f as u32)).iter().map(|p| p.0));
    }

    let mut attributes = HashMap::new();
    for id in 0..mesh.num_attributes() {
        let att = mesh.attribute(id);
        let c = component(att.data_type())?;
        let components = att.num_components() as usize;
        let size = c.size() * components;
        let stride = att.byte_stride() as usize;
        let src = att.buffer().data();
        let mut data = Vec::with_capacity(size * point_count);
        for p in 0..point_count {
            let value = att.mapped_index(PointIndex(p as u32)).0 as usize;
            let start = value * stride;
            data.extend_from_slice(src.get(start..start + size).ok_or("draco: attribute data out of range")?);
        }
        attributes.insert(
            att.unique_id(),
            Attribute { component: c, components, normalized: att.normalized(), data },
        );
    }
    Ok(Decoded { point_count, indices, attributes })
}
