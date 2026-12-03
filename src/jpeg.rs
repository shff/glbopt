//! Lossless JPEG optimization, like `jpegtran -copy all -optimize -progressive`.

use std::os::raw::{c_int, c_uint, c_ulong, c_void};
use std::{mem, ptr, slice};

use mozjpeg_sys::*;

const APP0: c_int = 0xE0;
const COM: c_int = 0xFE;

extern "C-unwind" fn error_exit(_cinfo: &mut jpeg_common_struct) {
    std::panic::resume_unwind(Box::new("libjpeg error"));
}

extern "C-unwind" fn silence(_cinfo: &mut jpeg_common_struct, _level: c_int) {}

/// The compressor writes its own JFIF and Adobe headers.
fn written_by_compressor(marker: &jpeg_marker_struct) -> bool {
    let data = unsafe { slice::from_raw_parts(marker.data, marker.data_length as usize) };
    (marker.marker == 0xE0 && data.starts_with(b"JFIF\0")) || (marker.marker == 0xEE && data.starts_with(b"Adobe"))
}

unsafe fn transcode(input: &[u8]) -> Vec<u8> {
    unsafe {
        let mut err: jpeg_error_mgr = mem::zeroed();
        jpeg_std_error(&mut err);
        err.error_exit = Some(error_exit);
        err.emit_message = Some(silence);

        let mut src: jpeg_decompress_struct = mem::zeroed();
        src.common.err = &mut err;
        jpeg_create_decompress(&mut src);
        jpeg_mem_src(&mut src, input.as_ptr(), input.len() as c_ulong);
        for m in 0..16 {
            jpeg_save_markers(&mut src, APP0 + m, 0xFFFF);
        }
        jpeg_save_markers(&mut src, COM, 0xFFFF);
        jpeg_read_header(&mut src, 1);
        let coefficients = jpeg_read_coefficients(&mut src);

        let mut dst: jpeg_compress_struct = mem::zeroed();
        dst.common.err = &mut err;
        jpeg_create_compress(&mut dst);
        jpeg_copy_critical_parameters(&src, &mut dst);
        dst.optimize_coding = 1;
        jpeg_simple_progression(&mut dst);

        let mut buffer: *mut u8 = ptr::null_mut();
        let mut size: c_ulong = 0;
        jpeg_mem_dest(&mut dst, &mut buffer, &mut size);
        jpeg_write_coefficients(&mut dst, coefficients);

        let mut marker = src.marker_list;
        while let Some(m) = marker.as_ref() {
            if !written_by_compressor(m) {
                jpeg_write_marker(&mut dst, m.marker as c_int, m.data, m.data_length as c_uint);
            }
            marker = m.next;
        }

        jpeg_finish_compress(&mut dst);
        jpeg_finish_decompress(&mut src);
        let out = slice::from_raw_parts(buffer, size as usize).to_vec();
        libc::free(buffer as *mut c_void);
        jpeg_destroy_compress(&mut dst);
        jpeg_destroy_decompress(&mut src);
        out
    }
}

/// Rewrites the JPEG with optimized Huffman tables and progressive scans,
/// without touching the image data. `None` if libjpeg rejects the input.
pub fn optimize_lossless(input: &[u8]) -> Option<Vec<u8>> {
    std::panic::catch_unwind(|| unsafe { transcode(input) }).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_pixels_and_shrinks() {
        let (w, h) = (96usize, 64usize);
        let rgb: Vec<u8> = (0..w * h).flat_map(|i| [(i % w * 2) as u8, (i / w * 3) as u8, ((i * 7) % 251) as u8]).collect();
        let mut c = mozjpeg::Compress::new(mozjpeg::ColorSpace::JCS_RGB);
        c.set_size(w, h);
        c.set_fastest_defaults();
        c.set_quality(90.0);
        let mut started = c.start_compress(Vec::new()).unwrap();
        started.write_scanlines(&rgb).unwrap();
        let baseline = started.finish().unwrap();

        let optimized = optimize_lossless(&baseline).expect("transcode");
        assert!(optimized.len() < baseline.len(), "{} >= {}", optimized.len(), baseline.len());
        let a = image::load_from_memory(&baseline).unwrap().to_rgb8();
        let b = image::load_from_memory(&optimized).unwrap().to_rgb8();
        assert_eq!(a.as_raw(), b.as_raw());
    }

    #[test]
    fn rejects_garbage() {
        assert!(optimize_lossless(b"not a jpeg").is_none());
    }
}
