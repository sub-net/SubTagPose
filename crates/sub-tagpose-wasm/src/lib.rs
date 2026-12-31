//! WebAssembly (`wasm-bindgen`) bindings for `sub-tagpose-core`.

use std::fmt::Write;
use sub_tagpose_core::{
    decode_tgp1, solve_planar_pose, CameraIntrinsics, DetectConfig, Detector, TagFamily,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn detect_gray_json(
    gray: &[u8],
    width: u32,
    height: u32,
    decimate: u8,
) -> Result<String, JsValue> {
    let mut det = Detector::new(DetectConfig {
        family: TagFamily::Tag36h11,
        bits_corrected: 2,
        decimate,
        min_contrast: 5,
    })
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let found = det
        .detect_gray(gray, width, height)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = String::from("[");
    for (i, d) in found.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let c = d.corners_px;
        let _ = write!(
            out,
            "{{\"id\":{},\"hamming\":{},\"margin\":{:.3},\"corners\":[[{:.3},{:.3}],[{:.3},{:.3}],[{:.3},{:.3}],[{:.3},{:.3}]]}}",
            d.id,
            d.hamming,
            d.decision_margin,
            c[0][0],
            c[0][1],
            c[1][0],
            c[1][1],
            c[2][0],
            c[2][1],
            c[3][0],
            c[3][1]
        );
    }
    out.push(']');
    Ok(out)
}

#[wasm_bindgen]
pub fn solve_pose_json(
    corners_flat: &[f32],
    tag_size_m: f64,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
) -> Result<String, JsValue> {
    if corners_flat.len() != 8 {
        return Err(JsValue::from_str("corners_flat must hold 8 floats"));
    }
    let corners = [
        [corners_flat[0], corners_flat[1]],
        [corners_flat[2], corners_flat[3]],
        [corners_flat[4], corners_flat[5]],
        [corners_flat[6], corners_flat[7]],
    ];
    let intr = CameraIntrinsics {
        fx,
        fy,
        cx,
        cy,
        width: 0,
        height: 0,
    };
    let est = solve_planar_pose(&corners, tag_size_m, &intr)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"t_m\":[{:.6},{:.6},{:.6}],\"q_xyzw\":[{:.6},{:.6},{:.6},{:.6}],\"reproj_rmse_px\":{:.4},\"pose_error_ratio\":{:.3},\"ambiguous\":{}}}",
        est.pose.t_m[0],
        est.pose.t_m[1],
        est.pose.t_m[2],
        est.pose.q_xyzw[0],
        est.pose.q_xyzw[1],
        est.pose.q_xyzw[2],
        est.pose.q_xyzw[3],
        est.reproj_rmse_px,
        est.pose_error_ratio,
        est.ambiguous
    );
    Ok(out)
}

#[wasm_bindgen]
pub fn decode_tgp1_json(bytes: &[u8]) -> Result<String, JsValue> {
    let b = decode_tgp1(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"width\":{},\"height\":{},\"tag_count\":{},\"tag_size_mm\":{:.3},\"has_poses\":{},\"has_alignment\":{},\"has_covariance\":{}}}",
        b.image_width,
        b.image_height,
        b.detections.len(),
        b.tag_size_mm,
        b.poses.is_some(),
        b.alignment.is_some(),
        b.covariances.is_some()
    );
    Ok(out)
}
