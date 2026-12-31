//! Panic-safe C99 FFI bindings for `sub-tagpose-core`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_tagpose_core::{
    align_se3_huber, decode_tgp1, solve_planar_pose, AlignConfig, CameraIntrinsics, DetectConfig,
    Detector, PoseCorrespondence, Se3, TagFamily,
};

pub const SUB_TAGPOSE_OK: i32 = 0;
pub const SUB_TAGPOSE_ERR_NULL: i32 = -1;
pub const SUB_TAGPOSE_ERR_ARG: i32 = -2;
pub const SUB_TAGPOSE_ERR_CODEC: i32 = -3;
pub const SUB_TAGPOSE_ERR_MATH: i32 = -4;
pub const SUB_TAGPOSE_ERR_PANIC: i32 = -5;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

thread_local! {
    static LAST_ERR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_err(msg: impl ToString) {
    let clean = CString::new(msg.to_string()).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERR.with(|slot| *slot.borrow_mut() = Some(clean));
}

fn clear_err() {
    LAST_ERR.with(|slot| *slot.borrow_mut() = None);
}

/// Reject slice constructions that would violate `from_raw_parts` preconditions.
fn raw_slice_ok<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    if ptr.is_null() {
        return false;
    }
    let Some(bytes) = count.checked_mul(core::mem::size_of::<T>()) else {
        return false;
    };
    if bytes > isize::MAX as usize {
        return false;
    }
    (ptr as usize).is_multiple_of(core::mem::align_of::<T>())
}

pub struct SubTagDetector {
    inner: Detector,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubTagDetection {
    pub id: u16,
    pub hamming: u8,
    pub reserved: u8,
    pub decision_margin: f32,
    pub corners_px: [[f32; 2]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubTagIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubTagPose {
    pub t_m: [f32; 3],
    pub q_xyzw: [f32; 4],
    pub reproj_rmse_px: f32,
    pub pose_error_ratio: f32,
    pub ambiguous: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubTagCorrespondence {
    pub src_m: [f32; 3],
    pub dst_m: [f32; 3],
    pub weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubTagAlignFit {
    pub t_m: [f32; 3],
    pub q_xyzw: [f32; 4],
    pub rms_mm: f32,
    pub inlier_count: u16,
    pub rank: u8,
    pub iterations: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubTagBundleInfo {
    pub family_id: u8,
    pub bits_corrected: u8,
    pub reserved: u16,
    pub image_width: u32,
    pub image_height: u32,
    pub tag_count: u32,
    pub timestamp_ns: u64,
    pub tag_size_mm: f32,
    pub has_poses: bool,
    pub has_alignment: bool,
    pub has_covariance: bool,
}

#[no_mangle]
pub extern "C" fn sub_tagpose_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn sub_tagpose_last_error() -> *const c_char {
    LAST_ERR.with(|slot| match slot.borrow().as_ref() {
        Some(s) => s.as_ptr(),
        None => EMPTY_CSTR.as_ptr().cast(),
    })
}

#[no_mangle]
pub extern "C" fn sub_tagpose_detector_new(
    family_id: u8,
    bits_corrected: u8,
    decimate: u8,
    min_contrast: u8,
) -> *mut SubTagDetector {
    clear_err();
    let res = catch_unwind(|| {
        let Some(family) = TagFamily::from_u8(family_id) else {
            set_err("unsupported tag family");
            return ptr::null_mut();
        };
        let cfg = DetectConfig {
            family,
            bits_corrected,
            decimate,
            min_contrast,
        };
        match Detector::new(cfg) {
            Ok(inner) => Box::into_raw(Box::new(SubTagDetector { inner })),
            Err(e) => {
                set_err(e);
                ptr::null_mut()
            }
        }
    });
    match res {
        Ok(p) => p,
        Err(_) => {
            LAST_ERR.with(|slot| {
                *slot.borrow_mut() = CString::new(&PANIC_CSTR[..PANIC_CSTR.len() - 1]).ok()
            });
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `det` must be null or a pointer returned by `sub_tagpose_detector_new`.
#[no_mangle]
pub unsafe extern "C" fn sub_tagpose_detector_free(det: *mut SubTagDetector) {
    if !det.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(det));
        }));
    }
}

/// # Safety
/// Pointers must be valid for their declared lengths and `out_ptr` must be freed via `sub_tagpose_free`.
#[no_mangle]
pub unsafe extern "C" fn sub_tagpose_detect_gray(
    det: *mut SubTagDetector,
    gray: *const u8,
    width: u32,
    height: u32,
    out_ptr: *mut *mut SubTagDetection,
    out_len: *mut usize,
) -> i32 {
    clear_err();
    if det.is_null() || gray.is_null() || out_ptr.is_null() || out_len.is_null() {
        set_err("null pointer argument");
        return SUB_TAGPOSE_ERR_NULL;
    }
    let Some(n) = (width as usize).checked_mul(height as usize) else {
        set_err("dimension overflow");
        return SUB_TAGPOSE_ERR_ARG;
    };
    if !raw_slice_ok(gray, n) {
        set_err("invalid gray slice length or alignment");
        return SUB_TAGPOSE_ERR_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let buf = slice::from_raw_parts(gray, n);
        let found = (*det).inner.detect_gray(buf, width, height)?;
        let boxed: Box<[SubTagDetection]> = found
            .into_iter()
            .map(|d| SubTagDetection {
                id: d.id,
                hamming: d.hamming,
                reserved: 0,
                decision_margin: d.decision_margin,
                corners_px: d.corners_px,
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let len = boxed.len();
        let raw = if len == 0 {
            ptr::null_mut()
        } else {
            Box::into_raw(boxed).cast::<SubTagDetection>()
        };
        *out_ptr = raw;
        *out_len = len;
        Ok::<(), sub_tagpose_core::TagError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_TAGPOSE_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_TAGPOSE_ERR_ARG
        }
        Err(_) => {
            set_err("internal panic");
            SUB_TAGPOSE_ERR_PANIC
        }
    }
}

/// # Safety
/// All pointers must be valid for reads/writes of the declared types.
#[no_mangle]
pub unsafe extern "C" fn sub_tagpose_solve_pose(
    corners_px: *const [f32; 2],
    tag_size_m: f64,
    intrinsics: *const SubTagIntrinsics,
    out_pose: *mut SubTagPose,
) -> i32 {
    clear_err();
    if corners_px.is_null() || intrinsics.is_null() || out_pose.is_null() {
        set_err("null pointer argument");
        return SUB_TAGPOSE_ERR_NULL;
    }
    if !raw_slice_ok(corners_px, 4) {
        set_err("invalid corners slice alignment");
        return SUB_TAGPOSE_ERR_ARG;
    }
    if !raw_slice_ok(intrinsics, 1) || !raw_slice_ok(out_pose, 1) {
        set_err("invalid pose pointer alignment");
        return SUB_TAGPOSE_ERR_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let cs = slice::from_raw_parts(corners_px, 4);
        let arr = [cs[0], cs[1], cs[2], cs[3]];
        let k = &*intrinsics;
        let intr = CameraIntrinsics {
            fx: k.fx,
            fy: k.fy,
            cx: k.cx,
            cy: k.cy,
            width: k.width,
            height: k.height,
        };
        let est = solve_planar_pose(&arr, tag_size_m, &intr)?;
        *out_pose = SubTagPose {
            t_m: est.pose.t_m,
            q_xyzw: est.pose.q_xyzw,
            reproj_rmse_px: est.reproj_rmse_px,
            pose_error_ratio: est.pose_error_ratio,
            ambiguous: est.ambiguous,
        };
        Ok::<(), sub_tagpose_core::TagError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_TAGPOSE_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_TAGPOSE_ERR_MATH
        }
        Err(_) => {
            set_err("internal panic");
            SUB_TAGPOSE_ERR_PANIC
        }
    }
}

/// # Safety
/// Pointers must be valid for `count` items and `out_fit` write.
#[no_mangle]
pub unsafe extern "C" fn sub_tagpose_align_se3(
    corrs: *const SubTagCorrespondence,
    count: usize,
    huber_delta_m: f32,
    out_fit: *mut SubTagAlignFit,
) -> i32 {
    clear_err();
    if corrs.is_null() || out_fit.is_null() {
        set_err("null pointer argument");
        return SUB_TAGPOSE_ERR_NULL;
    }
    if !raw_slice_ok(corrs, count) || !raw_slice_ok(out_fit, 1) {
        set_err("invalid correspondence slice length or alignment");
        return SUB_TAGPOSE_ERR_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let raw = slice::from_raw_parts(corrs, count);
        let list: Vec<PoseCorrespondence> = raw
            .iter()
            .map(|c| PoseCorrespondence {
                src_m: c.src_m,
                dst_m: c.dst_m,
                weight: c.weight,
            })
            .collect();
        let cfg = AlignConfig {
            huber_delta_m,
            ..AlignConfig::default()
        };
        let fit = align_se3_huber(&list, &Se3::default(), &cfg)?;
        *out_fit = SubTagAlignFit {
            t_m: fit.transform.t_m,
            q_xyzw: fit.transform.q_xyzw,
            rms_mm: fit.rms_mm,
            inlier_count: fit.inlier_count,
            rank: fit.rank,
            iterations: fit.iterations,
        };
        Ok::<(), sub_tagpose_core::AlignError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_TAGPOSE_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_TAGPOSE_ERR_MATH
        }
        Err(_) => {
            set_err("internal panic");
            SUB_TAGPOSE_ERR_PANIC
        }
    }
}

/// # Safety
/// `bytes` must be valid for `len` bytes; output detections must be freed via `sub_tagpose_free`.
#[no_mangle]
pub unsafe extern "C" fn sub_tagpose_decode_tgp1(
    bytes: *const u8,
    len: usize,
    out_info: *mut SubTagBundleInfo,
    out_dets: *mut *mut SubTagDetection,
    out_det_len: *mut usize,
) -> i32 {
    clear_err();
    if bytes.is_null() || out_info.is_null() || out_dets.is_null() || out_det_len.is_null() {
        set_err("null pointer argument");
        return SUB_TAGPOSE_ERR_NULL;
    }
    if !raw_slice_ok(bytes, len) {
        set_err("invalid TGP1 slice length or alignment");
        return SUB_TAGPOSE_ERR_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let slice = slice::from_raw_parts(bytes, len);
        let b = decode_tgp1(slice)?;
        *out_info = SubTagBundleInfo {
            family_id: b.family as u8,
            bits_corrected: b.bits_corrected,
            reserved: 0,
            image_width: b.image_width,
            image_height: b.image_height,
            tag_count: b.detections.len() as u32,
            timestamp_ns: b.timestamp_ns,
            tag_size_mm: b.tag_size_mm,
            has_poses: b.poses.is_some(),
            has_alignment: b.alignment.is_some(),
            has_covariance: b.covariances.is_some(),
        };
        let boxed: Box<[SubTagDetection]> = b
            .detections
            .into_iter()
            .map(|d| SubTagDetection {
                id: d.id,
                hamming: d.hamming,
                reserved: 0,
                decision_margin: d.decision_margin,
                corners_px: d.corners_px,
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let dlen = boxed.len();
        let raw = if dlen == 0 {
            ptr::null_mut()
        } else {
            Box::into_raw(boxed).cast::<SubTagDetection>()
        };
        *out_dets = raw;
        *out_det_len = dlen;
        Ok::<(), sub_tagpose_core::TagError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_TAGPOSE_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_TAGPOSE_ERR_CODEC
        }
        Err(_) => {
            set_err("internal panic");
            SUB_TAGPOSE_ERR_PANIC
        }
    }
}

/// # Safety
/// `ptr`, `len`, and `elem_size` must match an allocation returned by this library.
#[no_mangle]
pub unsafe extern "C" fn sub_tagpose_free(
    ptr: *mut core::ffi::c_void,
    len: usize,
    elem_size: usize,
) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // This library only returns `SubTagDetection` arrays. Reconstruct with the
        // known element type so a wrong `elem_size` cannot leak the allocation.
        let typed = ptr.cast::<SubTagDetection>();
        if !raw_slice_ok(typed, len) {
            return;
        }
        let _ = elem_size;
        let s = slice::from_raw_parts_mut(typed, len);
        drop(Box::from_raw(s));
    }));
}
