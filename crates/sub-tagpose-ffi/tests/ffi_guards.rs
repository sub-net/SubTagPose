use sub_tagpose::{
    sub_tagpose_align_se3, sub_tagpose_decode_tgp1, sub_tagpose_detect_gray,
    sub_tagpose_detector_free, sub_tagpose_detector_new, sub_tagpose_free, sub_tagpose_solve_pose,
    SubTagAlignFit, SubTagBundleInfo, SubTagCorrespondence, SubTagDetection, SubTagIntrinsics,
    SubTagPose, SUB_TAGPOSE_ERR_ARG, SUB_TAGPOSE_OK,
};
use sub_tagpose_core::detector::render_tag36h11;

#[test]
fn detect_rejects_overflowing_or_oversize_slice_lengths() {
    let det = sub_tagpose_detector_new(0, 2, 2, 5);
    assert!(!det.is_null());
    let gray = [0u8; 16];
    let mut out_ptr: *mut SubTagDetection = core::ptr::null_mut();
    let mut out_len = 0usize;
    let rc = unsafe {
        sub_tagpose_detect_gray(
            det,
            gray.as_ptr(),
            u32::MAX,
            u32::MAX,
            &mut out_ptr,
            &mut out_len,
        )
    };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
    unsafe { sub_tagpose_detector_free(det) };
}

#[test]
fn align_rejects_unaligned_correspondence_pointer() {
    let mut fit = SubTagAlignFit::default();
    let mut raw = [0u8; 64];
    let bad = unsafe { raw.as_mut_ptr().add(1).cast::<SubTagCorrespondence>() };
    let rc = unsafe { sub_tagpose_align_se3(bad, 1, 0.02, &mut fit) };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
}

#[test]
fn decode_rejects_len_above_isize_max() {
    let bytes = [0u8; 8];
    let mut info = SubTagBundleInfo::default();
    let mut out_ptr: *mut SubTagDetection = core::ptr::null_mut();
    let mut out_len = 0usize;
    let rc = unsafe {
        sub_tagpose_decode_tgp1(
            bytes.as_ptr(),
            (isize::MAX as usize).saturating_add(1),
            &mut info,
            &mut out_ptr,
            &mut out_len,
        )
    };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
}

#[test]
fn align_rejects_count_that_overflows_isize() {
    let corr = SubTagCorrespondence::default();
    let mut fit = SubTagAlignFit::default();
    let huge = (isize::MAX as usize) / core::mem::size_of::<SubTagCorrespondence>() + 1;
    let rc = unsafe { sub_tagpose_align_se3(&corr, huge, 0.02, &mut fit) };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
}

#[test]
fn free_accepts_wrong_elem_size_without_leaking_or_crashing() {
    let det = sub_tagpose_detector_new(0, 2, 2, 5);
    let w = 320u32;
    let h = 240u32;
    let mut gray = vec![240u8; (w * h) as usize];
    render_tag36h11(&mut gray, w, h, 0, [80, 40], 120, 0).unwrap();
    let mut out_ptr: *mut SubTagDetection = core::ptr::null_mut();
    let mut out_len = 0usize;
    let rc =
        unsafe { sub_tagpose_detect_gray(det, gray.as_ptr(), w, h, &mut out_ptr, &mut out_len) };
    assert_eq!(rc, SUB_TAGPOSE_OK);
    assert!(out_len >= 1);
    assert!(!out_ptr.is_null());
    // Wrong elem_size must still release a library allocation.
    unsafe { sub_tagpose_free(out_ptr.cast(), out_len, 1) };
    unsafe { sub_tagpose_detector_free(det) };
}

#[test]
fn align_rejects_misaligned_zero_length_correspondence_pointer() {
    let mut fit = SubTagAlignFit::default();
    let mut raw = [0u8; 64];
    let bad = unsafe { raw.as_mut_ptr().add(1).cast::<SubTagCorrespondence>() };
    let rc = unsafe { sub_tagpose_align_se3(bad, 0, 0.02, &mut fit) };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
}

#[test]
fn detect_rejects_unaligned_output_pointers() {
    let det = sub_tagpose_detector_new(0, 2, 2, 5);
    assert!(!det.is_null());
    let gray = [0u8; 16];
    let mut out_ptr: *mut SubTagDetection = core::ptr::null_mut();
    let mut out_len = 0usize;
    let mut raw_ptr = [0u8; 32];
    let bad_out = unsafe { raw_ptr.as_mut_ptr().add(1).cast::<*mut SubTagDetection>() };
    let rc = unsafe { sub_tagpose_detect_gray(det, gray.as_ptr(), 4, 4, bad_out, &mut out_len) };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
    let mut raw_len = [0u8; 32];
    let bad_len = unsafe { raw_len.as_mut_ptr().add(1).cast::<usize>() };
    let rc = unsafe { sub_tagpose_detect_gray(det, gray.as_ptr(), 4, 4, &mut out_ptr, bad_len) };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
    unsafe { sub_tagpose_detector_free(det) };
}

#[test]
fn decode_rejects_unaligned_output_pointers() {
    let bytes = [0u8; 8];
    let mut info = SubTagBundleInfo::default();
    let mut out_ptr: *mut SubTagDetection = core::ptr::null_mut();
    let mut out_len = 0usize;
    let mut raw_info = [0u8; 64];
    let bad_info = unsafe { raw_info.as_mut_ptr().add(1).cast::<SubTagBundleInfo>() };
    let rc = unsafe {
        sub_tagpose_decode_tgp1(
            bytes.as_ptr(),
            bytes.len(),
            bad_info,
            &mut out_ptr,
            &mut out_len,
        )
    };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
    let mut raw_dets = [0u8; 32];
    let bad_dets = unsafe { raw_dets.as_mut_ptr().add(1).cast::<*mut SubTagDetection>() };
    let rc = unsafe {
        sub_tagpose_decode_tgp1(
            bytes.as_ptr(),
            bytes.len(),
            &mut info,
            bad_dets,
            &mut out_len,
        )
    };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
}

#[test]
fn solve_pose_writes_uninitialized_output_without_reading_it() {
    let corners = [
        [900.0f32, 480.0],
        [1020.0, 480.0],
        [1020.0, 600.0],
        [900.0, 600.0],
    ];
    let intr = SubTagIntrinsics {
        fx: 1200.0,
        fy: 1200.0,
        cx: 960.0,
        cy: 540.0,
        width: 1920,
        height: 1080,
    };
    let mut pose = core::mem::MaybeUninit::<SubTagPose>::uninit();
    let rc = unsafe { sub_tagpose_solve_pose(corners.as_ptr(), 0.15, &intr, pose.as_mut_ptr()) };
    assert_eq!(rc, SUB_TAGPOSE_OK);
    let pose = unsafe { pose.assume_init() };
    assert!((pose.t_m[2] - 1.5).abs() < 0.05);
}

#[test]
fn detect_rejects_overlapping_output_pointers() {
    let det = sub_tagpose_detector_new(0, 2, 2, 5);
    assert!(!det.is_null());
    let gray = [0u8; 16];
    let mut slot = 0usize;
    let out_ptr = (&mut slot as *mut usize).cast::<*mut SubTagDetection>();
    let out_len = &mut slot as *mut usize;
    let rc = unsafe { sub_tagpose_detect_gray(det, gray.as_ptr(), 4, 4, out_ptr, out_len) };
    assert_eq!(rc, SUB_TAGPOSE_ERR_ARG);
    unsafe { sub_tagpose_detector_free(det) };
}
