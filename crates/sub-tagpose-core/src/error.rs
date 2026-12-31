//! Error types for `sub-tagpose-core`.

use core::fmt;

/// Error returned by tag detection, planar pose estimation, and `TGP1` wire parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TagError {
    /// Image dimensions are zero or exceed `MAX_IMAGE_DIM`.
    InvalidDimensions,
    /// Input greyscale slice length does not match `width * height`.
    BufferLengthMismatch,
    /// Unsupported tag family ID or unimplemented codebook.
    UnsupportedFamily(u8),
    /// Requested bit-correction radius exceeds the maximum (`3`).
    InvalidBitsCorrected(u8),
    /// Decimation factor is not `1` or `2`.
    InvalidDecimate(u8),
    /// Internal component count exceeded bounded label capacity.
    LabelOverflow,
    /// Invalid camera intrinsics (non-finite or non-positive focal lengths).
    InvalidIntrinsics,
    /// Tag side length is non-finite or non-positive.
    InvalidTagSize,
    /// Observed corners are degenerate or fail chirality (`Z <= 0`).
    DegenerateGeometry,
    /// Solver failed to converge to a finite positive-depth pose.
    PoseConvergenceFailed,
    /// Lie-flow particle count, step count, or numeric parameter is invalid.
    InvalidLieFlow,
    /// `TGP1` buffer magic bytes did not match `*b"TGP1"`.
    InvalidMagic,
    /// Unsupported `TGP1` format version.
    UnsupportedVersion(u8),
    /// `TGP1` reserved field is nonzero.
    NonZeroReserved,
    /// `TGP1` header or payload CRC32C check failed.
    ChecksumMismatch,
    /// `TGP1` header declares more tags or bytes than allowed caps.
    LimitExceeded,
    /// `TGP1` buffer is truncated or `payload_len` does not match exact section sum.
    LengthMismatch,
    /// `TGP1` contains non-finite floating-point values or invalid flag combinations.
    MalformedPayload,
}

impl fmt::Display for TagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "invalid image dimensions"),
            Self::BufferLengthMismatch => write!(f, "greyscale buffer length mismatch"),
            Self::UnsupportedFamily(id) => write!(f, "unsupported tag family {id}"),
            Self::InvalidBitsCorrected(b) => write!(f, "invalid bits_corrected {b} (max 3)"),
            Self::InvalidDecimate(d) => write!(f, "invalid decimate factor {d} (expected 1 or 2)"),
            Self::LabelOverflow => write!(f, "connected-component label limit exceeded"),
            Self::InvalidIntrinsics => write!(f, "invalid camera intrinsics"),
            Self::InvalidTagSize => write!(f, "invalid tag size"),
            Self::DegenerateGeometry => write!(f, "degenerate quad geometry"),
            Self::PoseConvergenceFailed => write!(f, "planar pose solver failed to converge"),
            Self::InvalidLieFlow => write!(f, "invalid Lie-flow sampler configuration"),
            Self::InvalidMagic => write!(f, "invalid TGP1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported TGP1 version {v}"),
            Self::NonZeroReserved => write!(f, "nonzero TGP1 reserved field"),
            Self::ChecksumMismatch => write!(f, "TGP1 CRC32C mismatch"),
            Self::LimitExceeded => write!(f, "TGP1 allocation limit exceeded"),
            Self::LengthMismatch => write!(f, "TGP1 length mismatch"),
            Self::MalformedPayload => write!(f, "malformed TGP1 payload"),
        }
    }
}

impl core::error::Error for TagError {}

/// Error returned by multi-tag Huber `SE(3)` / `SE(2)` alignment solvers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AlignError {
    /// No correspondences supplied.
    NoSamples,
    /// Constraint directions do not fix all required degrees of freedom.
    UnderDetermined {
        /// Effective Jacobian rank.
        rank: u8,
        /// Required rank (`3` for `SE(2)`, `6` for `SE(3)`).
        required: u8,
    },
    /// Linear solve failed or produced non-finite values.
    SingularSystem,
    /// Invalid configuration parameter (non-finite or non-positive Huber delta or prior sigma).
    InvalidConfig,
    /// Correspondence coordinate is non-finite or weight is NaN or negative.
    InvalidSample,
}

impl fmt::Display for AlignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSamples => write!(f, "no alignment correspondences supplied"),
            Self::UnderDetermined { rank, required } => {
                write!(f, "under-determined alignment: rank {rank} < {required}")
            }
            Self::SingularSystem => write!(f, "singular normal equations"),
            Self::InvalidConfig => write!(f, "invalid alignment configuration"),
            Self::InvalidSample => write!(f, "invalid alignment correspondence"),
        }
    }
}

impl core::error::Error for AlignError {}
