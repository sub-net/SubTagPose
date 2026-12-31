//! Public data structures and constants for `SubTagPose`.

use alloc::vec::Vec;

/// Supported fiducial tag family identifiers matching the `TGP1` wire format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TagFamily {
    /// AprilTag `tag36h11` (IDs `0..=586`, 6x6 data inside 8x8 border).
    Tag36h11 = 0,
    /// Reserved slot for `tag25h9`.
    Tag25h9 = 1,
    /// Reserved slot for `tag16h5`.
    Tag16h5 = 2,
    /// Reserved slot for `tagStandard41h12`.
    TagStandard41h12 = 3,
    /// Reserved slot for `tagCircle21h7`.
    TagCircle21h7 = 4,
}

impl TagFamily {
    /// Decode wire family ID.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Tag36h11),
            1 => Some(Self::Tag25h9),
            2 => Some(Self::Tag16h5),
            3 => Some(Self::TagStandard41h12),
            4 => Some(Self::TagCircle21h7),
            _ => None,
        }
    }
}

/// Pinhole camera intrinsics in OpenCV convention (`+X` right, `+Y` down, `+Z` forward).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
}

/// Configuration for the pure-Rust fiducial detector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetectConfig {
    pub family: TagFamily,
    /// Maximum Hamming bit errors corrected (`0..=3`, default `2`).
    pub bits_corrected: u8,
    /// Quad-search decimation factor (`1` or `2`, default `2`). Corners and bits use full resolution.
    pub decimate: u8,
    /// Minimum local contrast (`max - min` in 8-bit luma) for adaptive thresholding (default `5`).
    pub min_contrast: u8,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            family: TagFamily::Tag36h11,
            bits_corrected: 2,
            decimate: 2,
            min_contrast: 5,
        }
    }
}

/// One detected fiducial marker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// Marker ID within the family (`0..=586` for `tag36h11`).
    pub id: u16,
    /// Hamming distance to the matched codeword (`0` is exact).
    pub hamming: u8,
    /// Bit-intensity separation score (higher is more confident).
    pub decision_margin: f32,
    /// Quad corners `[TL, TR, BR, BL]` clockwise in image pixels (`+X` right, `+Y` down).
    pub corners_px: [[f32; 2]; 4],
}

impl Detection {
    /// Mean corner location in image pixels.
    #[inline]
    pub fn center_px(&self) -> [f32; 2] {
        let c = self.corners_px;
        [
            (c[0][0] + c[1][0] + c[2][0] + c[3][0]) * 0.25,
            (c[0][1] + c[1][1] + c[2][1] + c[3][1]) * 0.25,
        ]
    }
}

/// 3D rigid transform (`SE(3)`): `p_dst = R(q_xyzw) * p_src + t_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Se3 {
    /// Translation in metres.
    pub t_m: [f32; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub q_xyzw: [f32; 4],
}

impl Default for Se3 {
    fn default() -> Self {
        Self {
            t_m: [0.0, 0.0, 0.0],
            q_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// 2D planar rigid transform (`SE(2)`) matching floor-plan calibration (`dx, dz, dyaw`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Se2 {
    /// Translation offset `[x, z]` in metres.
    pub offset_m: [f32; 2],
    /// Yaw angle in radians.
    pub yaw_rad: f32,
}

/// Planar PnP pose output with mirror-branch ambiguity ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseEstimate {
    /// Best-fit camera-from-tag rigid transform.
    pub pose: Se3,
    /// Reprojection root-mean-square error in pixels.
    pub reproj_rmse_px: f32,
    /// Optional secondary mirror solution from canonical-vector initialization.
    pub secondary_pose: Option<Se3>,
    /// Secondary-to-primary reprojection error ratio (`E_2 / E_1`). Larger means less ambiguous.
    pub pose_error_ratio: f32,
    /// True when `pose_error_ratio < 1.5`.
    pub ambiguous: bool,
}

/// Weighted 3D point correspondence for Huber `SE(3)` alignment (`src` -> `dst`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseCorrespondence {
    pub src_m: [f32; 3],
    pub dst_m: [f32; 3],
    pub weight: f32,
}

/// Planar point or wall-normal correspondence for Huber `SE(2)` alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlanarCorrespondence {
    /// 2D point-to-point corner match (`world_xy` mapped into `plan_xy`).
    Point {
        world_m: [f32; 2],
        plan_m: [f32; 2],
        weight: f32,
    },
    /// Point-to-line normal constraint (`n . (T(world) - anchor) = 0`).
    Line {
        world_m: [f32; 2],
        anchor_m: [f32; 2],
        normal: [f32; 2],
        weight: f32,
    },
}

/// Configuration for multi-tag Huber IRLS alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignConfig {
    /// Huber threshold in metres (default `0.020` m).
    pub huber_delta_m: f32,
    /// Weak translation prior standard deviation in metres (default `20.0` m).
    pub prior_sigma_m: f32,
    /// Weak rotation prior standard deviation in radians (default `20.0` rad).
    pub prior_sigma_rad: f32,
    /// Maximum Gauss-Newton iterations (default `12`).
    pub max_iterations: u8,
    /// Gram-Schmidt rank threshold (default `1e-2`).
    pub rank_eps: f32,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            huber_delta_m: 0.020,
            prior_sigma_m: 20.0,
            prior_sigma_rad: 20.0,
            max_iterations: 12,
            rank_eps: 1e-2,
        }
    }
}

/// Solved 6-DoF rigid alignment summary.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignmentFit {
    pub transform: Se3,
    pub rms_mm: f32,
    pub inlier_count: u16,
    pub rank: u8,
    pub iterations: u8,
    pub huber_delta_mm: f32,
    pub outliers: Vec<usize>,
}

/// Solved 3-DoF planar alignment summary.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarFit {
    pub transform: Se2,
    pub delta_m: [f32; 2],
    pub delta_yaw_rad: f32,
    pub rms_mm: f32,
    pub inlier_count: u16,
    pub rank: u8,
    pub iterations: u8,
    pub outliers: Vec<usize>,
}

/// Serialized `TGP1` alignment footer record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignmentRecord {
    pub transform: Se3,
    pub rms_mm: f32,
    pub inlier_count: u16,
    pub rank: u8,
    pub iterations: u8,
    pub huber_delta_mm: f32,
}

/// Serialized `TGP1` per-tag pose record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WirePose {
    pub pose: Se3,
    pub reproj_rmse_px: f32,
    pub pose_error_ratio: f32,
    pub ambiguous: bool,
}

/// Complete `TGP1` frame bundle holding detections plus optional poses, covariances, and alignment.
#[derive(Clone, Debug, PartialEq)]
pub struct TagBundle {
    pub family: TagFamily,
    pub bits_corrected: u8,
    pub image_width: u32,
    pub image_height: u32,
    pub timestamp_ns: u64,
    pub tag_size_mm: f32,
    pub sorted_by_id: bool,
    pub detections: Vec<Detection>,
    /// Optional per-tag poses (`len == detections.len()` when `Some`).
    pub poses: Option<Vec<WirePose>>,
    /// Optional upper-triangular 6x6 `se(3)` covariance (`len == detections.len()` when `Some`).
    pub covariances: Option<Vec<[f32; 21]>>,
    /// Optional solved alignment summary.
    pub alignment: Option<AlignmentRecord>,
}

/// Split Covariance Intersection Filter state for temporally correlated tag observations.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitCifState {
    /// Pose estimate `[tx, ty, tz, rx, ry, rz]` in local tangent coordinates.
    pub state: [f64; 6],
    /// Correlated covariance component `P_c`.
    pub cov_corr: [[f64; 6]; 6],
    /// Independent covariance component `P_i`.
    pub cov_indep: [[f64; 6]; 6],
}

/// Configuration for optional Bayesian Lie-group kinetic particle flow PnP refinement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LieFlowConfig {
    pub particle_count: usize,
    pub steps: usize,
    pub step_size: f64,
    pub damping: f64,
    pub pixel_sigma: f64,
    pub seed: u64,
}

impl Default for LieFlowConfig {
    fn default() -> Self {
        Self {
            particle_count: 32,
            steps: 12,
            step_size: 0.08,
            damping: 0.85,
            pixel_sigma: 0.5,
            seed: 0x5E3F_10A0_2026_1231,
        }
    }
}

/// One weighted pose particle from `sample_lie_flow_pnp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseParticle {
    pub pose: Se3,
    pub reproj_rmse_px: f32,
    pub weight: f32,
}
