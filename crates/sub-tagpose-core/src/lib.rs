//! `SubTagPose` core crate (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` by default).
//!
//! Provides pure-Rust `tag36h11` fiducial detection, deterministic `PnP-ProCay78` planar pose
//! estimation, optional Lie-group kinetic particle flow sampling, multi-tag Huber `SE(3)` /
//! `SE(2)` alignment with rank checks, Split Covariance Intersection filtering, and the `TGP1`
//! binary wire format.

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod align;
pub mod crc32c;
pub mod detector;
pub mod error;
pub mod linalg;
pub mod pnp;
pub mod simd;
pub mod tag36h11_codes;
pub mod types;
pub mod wire;

pub use align::{align_se2_huber, align_se3_huber};
pub use crc32c::{crc32c, crc32c_update, crc32c_update_scalar};
pub use detector::{detect_batch, render_tag36h11, Detector, MAX_BITS_CORRECTED, MAX_IMAGE_DIM};
pub use error::{AlignError, TagError};
pub use pnp::{
    sample_lie_flow_pnp, solve_planar_pose, tag_object_corners, MAX_LIE_PARTICLES, MAX_LIE_STEPS,
};
pub use simd::simd_backend_name;
pub use types::{
    AlignConfig, AlignmentFit, AlignmentRecord, CameraIntrinsics, DetectConfig, Detection,
    LieFlowConfig, PlanarCorrespondence, PlanarFit, PoseCorrespondence, PoseEstimate, PoseParticle,
    Se2, Se3, SplitCifState, TagBundle, TagFamily, WirePose,
};
pub use wire::{
    decode_tgp1, encode_tgp1, ALIGN_RECORD_BYTES, COV_RECORD_BYTES, DET_FLAG_AMBIGUOUS,
    DET_FLAG_HAS_POSE, DET_RECORD_BYTES, FLAG_HAS_ALIGNMENT, FLAG_HAS_COVARIANCE, FLAG_HAS_POSES,
    FLAG_SORTED_BY_ID, MAX_PAYLOAD_BYTES, MAX_TAGS, POSE_RECORD_BYTES, TGP1_HEADER_SIZE,
    TGP1_MAGIC, TGP1_VERSION,
};
