//! Little-endian `TGP1` binary wire format codec with CRC32C and allocation-bomb guards.

use alloc::vec::Vec;

use crate::crc32c::crc32c;
use crate::error::TagError;
use crate::tag36h11_codes::TAG36H11_COUNT;
use crate::types::{AlignmentRecord, Detection, Se3, TagBundle, TagFamily, WirePose};

pub const TGP1_MAGIC: [u8; 4] = *b"TGP1";
pub const TGP1_VERSION: u8 = 1;
pub const TGP1_HEADER_SIZE: usize = 48;

pub const FLAG_HAS_POSES: u8 = 1 << 0;
pub const FLAG_HAS_ALIGNMENT: u8 = 1 << 1;
pub const FLAG_HAS_COVARIANCE: u8 = 1 << 2;
pub const FLAG_SORTED_BY_ID: u8 = 1 << 3;

pub const DET_FLAG_HAS_POSE: u8 = 1 << 0;
pub const DET_FLAG_AMBIGUOUS: u8 = 1 << 1;

pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_TAGS: u32 = 4_096;
pub const MAX_PAYLOAD_BYTES: usize = 1_048_576;

pub const DET_RECORD_BYTES: usize = 40;
pub const POSE_RECORD_BYTES: usize = 36;
pub const COV_RECORD_BYTES: usize = 84;
pub const ALIGN_RECORD_BYTES: usize = 40;

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
fn read_f32(b: &[u8], off: usize) -> Result<f32, TagError> {
    let v = f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
    if !v.is_finite() {
        return Err(TagError::MalformedPayload);
    }
    Ok(v)
}

fn unit_quat(q: [f32; 4]) -> bool {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    n2.is_finite() && (n2 - 1.0).abs() <= 1.0e-3
}

fn valid_tag_id(family: TagFamily, id: u16) -> bool {
    match family {
        TagFamily::Tag36h11 => usize::from(id) < TAG36H11_COUNT,
        _ => true,
    }
}

fn validate_detection_record(
    family: TagFamily,
    bits_corrected: u8,
    bundle_has_poses: bool,
    id: u16,
    hamming: u8,
    det_flags: u8,
) -> Result<(), TagError> {
    if !valid_tag_id(family, id) {
        return Err(TagError::MalformedPayload);
    }
    if hamming > bits_corrected || hamming > 3 {
        return Err(TagError::MalformedPayload);
    }
    if det_flags & !(DET_FLAG_HAS_POSE | DET_FLAG_AMBIGUOUS) != 0 {
        return Err(TagError::MalformedPayload);
    }
    let has_pose = det_flags & DET_FLAG_HAS_POSE != 0;
    if has_pose != bundle_has_poses {
        return Err(TagError::MalformedPayload);
    }
    if det_flags & DET_FLAG_AMBIGUOUS != 0 && !has_pose {
        return Err(TagError::MalformedPayload);
    }
    Ok(())
}

fn expected_payload_len(tag_count: usize, flags: u8) -> Result<usize, TagError> {
    let per_tag = DET_RECORD_BYTES
        + if flags & FLAG_HAS_POSES != 0 {
            POSE_RECORD_BYTES
        } else {
            0
        }
        + if flags & FLAG_HAS_COVARIANCE != 0 {
            COV_RECORD_BYTES
        } else {
            0
        };
    let base = tag_count
        .checked_mul(per_tag)
        .ok_or(TagError::LimitExceeded)?;
    let total = base
        .checked_add(if flags & FLAG_HAS_ALIGNMENT != 0 {
            ALIGN_RECORD_BYTES
        } else {
            0
        })
        .ok_or(TagError::LimitExceeded)?;
    if total > MAX_PAYLOAD_BYTES {
        return Err(TagError::LimitExceeded);
    }
    Ok(total)
}

/// Encode a `TagBundle` into a validated little-endian `TGP1` byte buffer.
pub fn encode_tgp1(bundle: &TagBundle) -> Result<Vec<u8>, TagError> {
    if bundle.image_width == 0
        || bundle.image_height == 0
        || bundle.image_width > MAX_IMAGE_DIM
        || bundle.image_height > MAX_IMAGE_DIM
    {
        return Err(TagError::InvalidDimensions);
    }
    if bundle.bits_corrected > 3 {
        return Err(TagError::InvalidBitsCorrected(bundle.bits_corrected));
    }
    if !bundle.tag_size_mm.is_finite() || bundle.tag_size_mm <= 0.0 {
        return Err(TagError::InvalidTagSize);
    }
    let tag_count = bundle.detections.len();
    if tag_count > MAX_TAGS as usize {
        return Err(TagError::LimitExceeded);
    }
    if let Some(ref poses) = bundle.poses {
        if poses.len() != tag_count {
            return Err(TagError::LengthMismatch);
        }
    }
    if let Some(ref covs) = bundle.covariances {
        if covs.len() != tag_count {
            return Err(TagError::LengthMismatch);
        }
    }

    let mut flags = 0u8;
    if bundle.poses.is_some() {
        flags |= FLAG_HAS_POSES;
    }
    if bundle.alignment.is_some() {
        flags |= FLAG_HAS_ALIGNMENT;
    }
    if bundle.covariances.is_some() {
        flags |= FLAG_HAS_COVARIANCE;
    }
    if bundle.sorted_by_id {
        flags |= FLAG_SORTED_BY_ID;
    }

    let payload_len = expected_payload_len(tag_count, flags)?;
    let mut payload = Vec::with_capacity(payload_len);

    if bundle.sorted_by_id {
        for pair in bundle.detections.windows(2) {
            if pair[0].id > pair[1].id {
                return Err(TagError::MalformedPayload);
            }
        }
    }
    for (i, d) in bundle.detections.iter().enumerate() {
        if !d.decision_margin.is_finite() {
            return Err(TagError::MalformedPayload);
        }
        let mut det_flags = 0u8;
        if let Some(ref poses) = bundle.poses {
            det_flags |= DET_FLAG_HAS_POSE;
            if poses[i].ambiguous {
                det_flags |= DET_FLAG_AMBIGUOUS;
            }
        }
        validate_detection_record(
            bundle.family,
            bundle.bits_corrected,
            bundle.poses.is_some(),
            d.id,
            d.hamming,
            det_flags,
        )?;
        push_u16(&mut payload, d.id);
        payload.push(d.hamming);
        payload.push(det_flags);
        push_f32(&mut payload, d.decision_margin);
        for c in &d.corners_px {
            if !c[0].is_finite() || !c[1].is_finite() {
                return Err(TagError::MalformedPayload);
            }
            push_f32(&mut payload, c[0]);
            push_f32(&mut payload, c[1]);
        }
    }

    if let Some(ref poses) = bundle.poses {
        for p in poses {
            for &v in &p.pose.t_m {
                if !v.is_finite() {
                    return Err(TagError::MalformedPayload);
                }
                push_f32(&mut payload, v);
            }
            if !unit_quat(p.pose.q_xyzw) {
                return Err(TagError::MalformedPayload);
            }
            for &v in &p.pose.q_xyzw {
                if !v.is_finite() {
                    return Err(TagError::MalformedPayload);
                }
                push_f32(&mut payload, v);
            }
            if !p.reproj_rmse_px.is_finite() || !p.pose_error_ratio.is_finite() {
                return Err(TagError::MalformedPayload);
            }
            push_f32(&mut payload, p.reproj_rmse_px);
            push_f32(&mut payload, p.pose_error_ratio);
        }
    }

    if let Some(ref covs) = bundle.covariances {
        for cov in covs {
            for &v in cov {
                if !v.is_finite() {
                    return Err(TagError::MalformedPayload);
                }
                push_f32(&mut payload, v);
            }
        }
    }

    if let Some(ref a) = bundle.alignment {
        for &v in &a.transform.t_m {
            if !v.is_finite() {
                return Err(TagError::MalformedPayload);
            }
            push_f32(&mut payload, v);
        }
        if !unit_quat(a.transform.q_xyzw) {
            return Err(TagError::MalformedPayload);
        }
        for &v in &a.transform.q_xyzw {
            if !v.is_finite() {
                return Err(TagError::MalformedPayload);
            }
            push_f32(&mut payload, v);
        }
        if !a.rms_mm.is_finite() || !a.huber_delta_mm.is_finite() {
            return Err(TagError::MalformedPayload);
        }
        push_f32(&mut payload, a.rms_mm);
        push_u16(&mut payload, a.inlier_count);
        payload.push(a.rank);
        payload.push(a.iterations);
        push_f32(&mut payload, a.huber_delta_mm);
    }

    let payload_crc = crc32c(&payload);
    let mut out = Vec::with_capacity(TGP1_HEADER_SIZE + payload.len());
    out.extend_from_slice(&TGP1_MAGIC);
    out.push(TGP1_VERSION);
    out.push(bundle.family as u8);
    out.push(flags);
    out.push(bundle.bits_corrected);
    push_u32(&mut out, bundle.image_width);
    push_u32(&mut out, bundle.image_height);
    push_u32(&mut out, tag_count as u32);
    push_u64(&mut out, bundle.timestamp_ns);
    push_f32(&mut out, bundle.tag_size_mm);
    push_u32(&mut out, payload.len() as u32);
    push_u32(&mut out, 0); // reserved
    push_u32(&mut out, payload_crc);
    let header_crc = crc32c(&out[0..44]);
    push_u32(&mut out, header_crc);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Strictly decode and verify a `TGP1` buffer.
pub fn decode_tgp1(bytes: &[u8]) -> Result<TagBundle, TagError> {
    if bytes.len() < TGP1_HEADER_SIZE {
        return Err(TagError::LengthMismatch);
    }
    if bytes[0..4] != TGP1_MAGIC {
        return Err(TagError::InvalidMagic);
    }
    if bytes[4] != TGP1_VERSION {
        return Err(TagError::UnsupportedVersion(bytes[4]));
    }
    let header_crc = read_u32(bytes, 44);
    if crc32c(&bytes[0..44]) != header_crc {
        return Err(TagError::ChecksumMismatch);
    }
    let family = TagFamily::from_u8(bytes[5]).ok_or(TagError::UnsupportedFamily(bytes[5]))?;
    let flags = bytes[6];
    if flags & !0x0F != 0 {
        return Err(TagError::MalformedPayload);
    }
    let bits_corrected = bytes[7];
    if bits_corrected > 3 {
        return Err(TagError::InvalidBitsCorrected(bits_corrected));
    }
    let image_width = read_u32(bytes, 8);
    let image_height = read_u32(bytes, 12);
    if image_width == 0
        || image_height == 0
        || image_width > MAX_IMAGE_DIM
        || image_height > MAX_IMAGE_DIM
    {
        return Err(TagError::InvalidDimensions);
    }
    let tag_count = read_u32(bytes, 16);
    if tag_count > MAX_TAGS {
        return Err(TagError::LimitExceeded);
    }
    let timestamp_ns = read_u64(bytes, 20);
    let tag_size_mm = read_f32(bytes, 28)?;
    if tag_size_mm <= 0.0 {
        return Err(TagError::InvalidTagSize);
    }
    let payload_len = read_u32(bytes, 32) as usize;
    let reserved = read_u32(bytes, 36);
    if reserved != 0 {
        return Err(TagError::NonZeroReserved);
    }
    let payload_crc = read_u32(bytes, 40);

    let expected = expected_payload_len(tag_count as usize, flags)?;
    if payload_len != expected {
        return Err(TagError::LengthMismatch);
    }
    let total_len = TGP1_HEADER_SIZE
        .checked_add(payload_len)
        .ok_or(TagError::LimitExceeded)?;
    if bytes.len() != total_len {
        return Err(TagError::LengthMismatch);
    }
    let payload = &bytes[TGP1_HEADER_SIZE..total_len];
    if crc32c(payload) != payload_crc {
        return Err(TagError::ChecksumMismatch);
    }

    let n = tag_count as usize;
    let mut off = 0usize;
    let mut detections = Vec::with_capacity(n);
    let mut amb_flags = Vec::with_capacity(n);
    for _ in 0..n {
        let id = read_u16(payload, off);
        let hamming = payload[off + 2];
        let det_flags = payload[off + 3];
        validate_detection_record(
            family,
            bits_corrected,
            flags & FLAG_HAS_POSES != 0,
            id,
            hamming,
            det_flags,
        )?;
        let decision_margin = read_f32(payload, off + 4)?;
        let mut corners_px = [[0.0_f32; 2]; 4];
        for (ci, corner) in corners_px.iter_mut().enumerate() {
            let coff = off + 8 + ci * 8;
            corner[0] = read_f32(payload, coff)?;
            corner[1] = read_f32(payload, coff + 4)?;
        }
        amb_flags.push(det_flags & DET_FLAG_AMBIGUOUS != 0);
        detections.push(Detection {
            id,
            hamming,
            decision_margin,
            corners_px,
        });
        off += DET_RECORD_BYTES;
    }
    if flags & FLAG_SORTED_BY_ID != 0 {
        for pair in detections.windows(2) {
            if pair[0].id > pair[1].id {
                return Err(TagError::MalformedPayload);
            }
        }
    }

    let poses = if flags & FLAG_HAS_POSES != 0 {
        let mut list = Vec::with_capacity(n);
        for amb in amb_flags {
            let t_m = [
                read_f32(payload, off)?,
                read_f32(payload, off + 4)?,
                read_f32(payload, off + 8)?,
            ];
            let q_xyzw = [
                read_f32(payload, off + 12)?,
                read_f32(payload, off + 16)?,
                read_f32(payload, off + 20)?,
                read_f32(payload, off + 24)?,
            ];
            if !unit_quat(q_xyzw) {
                return Err(TagError::MalformedPayload);
            }
            let reproj_rmse_px = read_f32(payload, off + 28)?;
            let pose_error_ratio = read_f32(payload, off + 32)?;
            list.push(WirePose {
                pose: Se3 { t_m, q_xyzw },
                reproj_rmse_px,
                pose_error_ratio,
                ambiguous: amb,
            });
            off += POSE_RECORD_BYTES;
        }
        Some(list)
    } else {
        None
    };

    let covariances = if flags & FLAG_HAS_COVARIANCE != 0 {
        let mut list = Vec::with_capacity(n);
        for _ in 0..n {
            let mut cov = [0.0_f32; 21];
            for (k, v) in cov.iter_mut().enumerate() {
                *v = read_f32(payload, off + k * 4)?;
            }
            list.push(cov);
            off += COV_RECORD_BYTES;
        }
        Some(list)
    } else {
        None
    };

    let alignment = if flags & FLAG_HAS_ALIGNMENT != 0 {
        let t_m = [
            read_f32(payload, off)?,
            read_f32(payload, off + 4)?,
            read_f32(payload, off + 8)?,
        ];
        let q_xyzw = [
            read_f32(payload, off + 12)?,
            read_f32(payload, off + 16)?,
            read_f32(payload, off + 20)?,
            read_f32(payload, off + 24)?,
        ];
        if !unit_quat(q_xyzw) {
            return Err(TagError::MalformedPayload);
        }
        let rms_mm = read_f32(payload, off + 28)?;
        let inlier_count = read_u16(payload, off + 32);
        let rank = payload[off + 34];
        let iterations = payload[off + 35];
        let huber_delta_mm = read_f32(payload, off + 36)?;
        off += ALIGN_RECORD_BYTES;
        Some(AlignmentRecord {
            transform: Se3 { t_m, q_xyzw },
            rms_mm,
            inlier_count,
            rank,
            iterations,
            huber_delta_mm,
        })
    } else {
        None
    };

    debug_assert_eq!(off, payload_len);
    Ok(TagBundle {
        family,
        bits_corrected,
        image_width,
        image_height,
        timestamp_ns,
        tag_size_mm,
        sorted_by_id: flags & FLAG_SORTED_BY_ID != 0,
        detections,
        poses,
        covariances,
        alignment,
    })
}
