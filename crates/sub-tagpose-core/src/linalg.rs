//! Pure `#![no_std]` `f64` linear algebra and `SO(3)`/`SE(3)` Lie-group primitives.

use libm::{acos, atan2, cos, sin, sqrt};

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn norm3(a: Vec3) -> f64 {
    sqrt(dot3(a, a))
}

#[inline]
pub fn mat3_mul_vec(m: &Mat3, v: Vec3) -> Vec3 {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[inline]
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub fn mat3_transpose(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
pub fn mat3_identity() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Cayley rotation map `R(c) = (I + [c]_x)(I - [c]_x)^{-1}` for `c in R^3`.
pub fn mat3_from_cayley(c: Vec3) -> Mat3 {
    let cx = c[0];
    let cy = c[1];
    let cz = c[2];
    let cc = cx * cx + cy * cy + cz * cz;
    let inv = 1.0 / (1.0 + cc);
    [
        [
            (1.0 + cx * cx - cy * cy - cz * cz) * inv,
            2.0 * (cx * cy - cz) * inv,
            2.0 * (cx * cz + cy) * inv,
        ],
        [
            2.0 * (cx * cy + cz) * inv,
            (1.0 - cx * cx + cy * cy - cz * cz) * inv,
            2.0 * (cy * cz - cx) * inv,
        ],
        [
            2.0 * (cx * cz - cy) * inv,
            2.0 * (cy * cz + cx) * inv,
            (1.0 - cx * cx - cy * cy + cz * cz) * inv,
        ],
    ]
}

/// Rodrigues exponential map `exp([w]_x) -> SO(3)`.
pub fn so3_exp(w: Vec3) -> Mat3 {
    let theta = norm3(w);
    if theta < 1e-12 {
        return [[1.0, -w[2], w[1]], [w[2], 1.0, -w[0]], [-w[1], w[0], 1.0]];
    }
    let u = scale3(w, 1.0 / theta);
    let s = sin(theta);
    let c = cos(theta);
    let one_m_c = 1.0 - c;
    [
        [
            c + u[0] * u[0] * one_m_c,
            u[0] * u[1] * one_m_c - u[2] * s,
            u[0] * u[2] * one_m_c + u[1] * s,
        ],
        [
            u[1] * u[0] * one_m_c + u[2] * s,
            c + u[1] * u[1] * one_m_c,
            u[1] * u[2] * one_m_c - u[0] * s,
        ],
        [
            u[2] * u[0] * one_m_c - u[1] * s,
            u[2] * u[1] * one_m_c + u[0] * s,
            c + u[2] * u[2] * one_m_c,
        ],
    ]
}

/// Logarithm map `SO(3) -> R^3` axis-angle vector.
pub fn so3_log(r: &Mat3) -> Vec3 {
    let tr = (r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5;
    let clamped = tr.clamp(-1.0, 1.0);
    let theta = acos(clamped);
    if theta < 1e-9 {
        return [
            0.5 * (r[2][1] - r[1][2]),
            0.5 * (r[0][2] - r[2][0]),
            0.5 * (r[1][0] - r[0][1]),
        ];
    }
    if core::f64::consts::PI - theta < 1e-4 {
        // Recover the axis from the largest diagonal so relative YZ signs stay
        // defined when the X component vanishes.
        let d0 = r[0][0];
        let d1 = r[1][1];
        let d2 = r[2][2];
        let mut axis = [0.0_f64; 3];
        if d0 >= d1 && d0 >= d2 {
            axis[0] = sqrt(((d0 + 1.0) * 0.5).max(0.0));
            let s = 4.0 * axis[0];
            if s > 1e-12 {
                axis[1] = (r[0][1] + r[1][0]) / s;
                axis[2] = (r[0][2] + r[2][0]) / s;
            }
        } else if d1 >= d2 {
            axis[1] = sqrt(((d1 + 1.0) * 0.5).max(0.0));
            let s = 4.0 * axis[1];
            if s > 1e-12 {
                axis[0] = (r[0][1] + r[1][0]) / s;
                axis[2] = (r[1][2] + r[2][1]) / s;
            }
        } else {
            axis[2] = sqrt(((d2 + 1.0) * 0.5).max(0.0));
            let s = 4.0 * axis[2];
            if s > 1e-12 {
                axis[0] = (r[0][2] + r[2][0]) / s;
                axis[1] = (r[1][2] + r[2][1]) / s;
            }
        }
        let n = norm3(axis).max(1e-12);
        let mut axis_u = scale3(axis, 1.0 / n);
        // Global sign from the skew-symmetric part (R - R^T)/2.
        // For theta in (0, pi), u · [R21-R12, R02-R20, R10-R01] >= 0.
        let skew = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
        if dot3(axis_u, skew) < 0.0 {
            axis_u = scale3(axis_u, -1.0);
        }
        return scale3(axis_u, theta);
    }
    let scale = theta / (2.0 * sin(theta));
    [
        (r[2][1] - r[1][2]) * scale,
        (r[0][2] - r[2][0]) * scale,
        (r[1][0] - r[0][1]) * scale,
    ]
}

/// Convert unit quaternion `[x, y, z, w]` to `Mat3`.
pub fn mat3_from_quat(q: [f64; 4]) -> Mat3 {
    let n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).max(1e-15);
    let (x, y, z, w) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Convert rotation matrix to unit quaternion `[x, y, z, w]` with `w >= 0`.
pub fn quat_from_mat3(r: &Mat3) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let mut q = if tr > 0.0 {
        let s = sqrt(tr + 1.0) * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
            0.25 * s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0;
        [
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[2][1] - r[1][2]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0;
        [
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
            (r[0][2] - r[2][0]) / s,
        ]
    } else {
        let s = sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0;
        [
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
            (r[1][0] - r[0][1]) / s,
        ]
    };
    let n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).max(1e-15);
    let sign = if q[3] < 0.0 { -1.0 } else { 1.0 };
    for v in &mut q {
        *v = (*v / n) * sign;
    }
    q
}

/// Re-orthonormalize a near-rotation matrix via Gram-Schmidt while preserving right-handedness.
pub fn orthonormalize_so3(m: &Mat3) -> Mat3 {
    let mut c0 = [m[0][0], m[1][0], m[2][0]];
    let n0 = norm3(c0).max(1e-15);
    c0 = scale3(c0, 1.0 / n0);
    let c1_raw = [m[0][1], m[1][1], m[2][1]];
    let mut c1 = sub3(c1_raw, scale3(c0, dot3(c0, c1_raw)));
    let n1 = norm3(c1).max(1e-15);
    c1 = scale3(c1, 1.0 / n1);
    let c2 = cross3(c0, c1);
    [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]
}

/// Solve an `N x N` linear system via Gaussian elimination with partial pivoting.
pub fn solve_linear<const N: usize>(
    mut a: [[f64; N]; N],
    mut b: [f64; N],
    eps: f64,
) -> Option<[f64; N]> {
    for col in 0..N {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                pivot_row = r;
            }
        }
        if !best.is_finite() || best < eps {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for r in (col + 1)..N {
            let factor = a[r][col] / piv;
            a[r][col] = 0.0;
            for c in (col + 1)..N {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0; N];
    for i in (0..N).rev() {
        let mut sum = b[i];
        for j in (i + 1)..N {
            sum -= a[i][j] * x[j];
        }
        let v = sum / a[i][i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

/// Invert a `6 x 6` matrix using Gaussian elimination with partial pivoting.
pub fn invert_6x6(m: &[[f64; 6]; 6], eps: f64) -> Option<[[f64; 6]; 6]> {
    let mut inv = [[0.0; 6]; 6];
    for col in 0..6 {
        let mut rhs = [0.0; 6];
        rhs[col] = 1.0;
        let sol = solve_linear(*m, rhs, eps)?;
        for r in 0..6 {
            inv[r][col] = sol[r];
        }
    }
    Some(inv)
}

/// Cholesky SPD solver for small symmetric positive-definite systems (`N x N`).
pub fn cholesky_solve<const N: usize>(a: &[[f64; N]; N], b: &[f64; N]) -> Option<[f64; N]> {
    let mut l = [[0.0; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return None;
                }
                l[i][j] = sqrt(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut y = [0.0; N];
    for i in 0..N {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    let mut x = [0.0; N];
    for i in (0..N).rev() {
        let mut sum = y[i];
        for k in (i + 1)..N {
            sum -= l[k][i] * x[k];
        }
        let v = sum / l[i][i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

/// Wrap angle in radians to `[-pi, pi]`.
#[inline]
pub fn wrap_angle(a: f64) -> f64 {
    atan2(sin(a), cos(a))
}

/// Gram-Schmidt effective rank of constraint Jacobian rows in `R^N`.
pub fn constraint_rank<const N: usize>(rows: &[[f64; N]], eps: f64) -> usize {
    let mut basis = alloc::vec::Vec::new();
    for &row in rows {
        if let Some(v) = orthogonalize(row, &basis, eps) {
            basis.push(v);
            if basis.len() == N {
                break;
            }
        }
    }
    basis.len()
}

pub(crate) fn orthogonalize<const N: usize>(
    mut v: [f64; N],
    basis: &[[f64; N]],
    eps: f64,
) -> Option<[f64; N]> {
    let len2: f64 = v.iter().map(|x| x * x).sum();
    if !len2.is_finite() || len2 < 1e-18 {
        return None;
    }
    // Orthogonal projection is linear. Apply the relative tolerance
    // before normalization so each accepted row needs just one sqrt.
    for b in basis {
        let d: f64 = v.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        for (x, y) in v.iter_mut().zip(b.iter()) {
            *x -= d * *y;
        }
    }
    let rem2: f64 = v.iter().map(|x| x * x).sum();
    if rem2 > eps * eps * len2 {
        let inv = 1.0 / sqrt(rem2);
        for x in &mut v {
            *x *= inv;
        }
        Some(v)
    } else {
        None
    }
}

/// Solve a 3x3 homography `H` (`h33 = 1`) mapping `src[i]` to `dst[i]` with Hartley normalization.
pub fn solve_homography_4pt(src: &[[f64; 2]; 4], dst: &[[f64; 2]; 4]) -> Option<Mat3> {
    fn norm_transform(pts: &[[f64; 2]; 4]) -> Option<(Mat3, [[f64; 2]; 4])> {
        let mx = (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) * 0.25;
        let my = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) * 0.25;
        let mut mean_d = 0.0;
        for p in pts {
            let dx = p[0] - mx;
            let dy = p[1] - my;
            mean_d += sqrt(dx * dx + dy * dy);
        }
        mean_d *= 0.25;
        if !mean_d.is_finite() || mean_d < 1e-9 {
            return None;
        }
        let s = sqrt(2.0) / mean_d;
        let t = [[s, 0.0, -s * mx], [0.0, s, -s * my], [0.0, 0.0, 1.0]];
        let mut np = [[0.0; 2]; 4];
        for i in 0..4 {
            np[i] = [(pts[i][0] - mx) * s, (pts[i][1] - my) * s];
        }
        Some((t, np))
    }

    let (ts, ns) = norm_transform(src)?;
    let (td, nd) = norm_transform(dst)?;

    let mut a = [[0.0; 8]; 8];
    let mut b = [0.0; 8];
    for i in 0..4 {
        let (x, y) = (ns[i][0], ns[i][1]);
        let (u, v) = (nd[i][0], nd[i][1]);
        let r0 = 2 * i;
        let r1 = r0 + 1;
        a[r0] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
        b[r0] = u;
        a[r1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
        b[r1] = v;
    }
    let h = solve_linear(a, b, 1e-12)?;
    let hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]];
    let sd = td[0][0];
    let tdx = td[0][2];
    let tdy = td[1][2];
    let td_inv = [
        [1.0 / sd, 0.0, -tdx / sd],
        [0.0, 1.0 / sd, -tdy / sd],
        [0.0, 0.0, 1.0],
    ];
    let mut res = mat3_mul(&td_inv, &mat3_mul(&hn, &ts));
    if res[2][2].abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / res[2][2];
    for row in &mut res {
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Some(res)
}

/// Project a 2D point through homography `H`.
#[inline]
pub fn project_homography(h: &Mat3, x: f64, y: f64) -> Option<[f64; 2]> {
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    if !w.is_finite() || w.abs() < 1e-12 {
        return None;
    }
    Some([
        (h[0][0] * x + h[0][1] * y + h[0][2]) / w,
        (h[1][0] * x + h[1][1] * y + h[1][2]) / w,
    ])
}
