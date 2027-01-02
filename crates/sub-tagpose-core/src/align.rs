//! Multi-tag robust Huber IRLS alignment (`SE(2)` and `SE(3)`) with Gram-Schmidt rank checking,
//! plus Split Covariance Intersection Filter (`SplitCifState`, `arxiv:2310.17879`).

use alloc::vec::Vec;
use libm::{cos, sin, sqrt};

use crate::error::AlignError;
use crate::linalg::{
    add3, constraint_rank, cross3, dot3, invert_6x6, mat3_from_quat, mat3_mul, mat3_mul_vec,
    mat3_transpose, orthogonalize, orthonormalize_so3, quat_from_mat3, scale3, so3_exp, so3_log,
    solve_linear, sub3, wrap_angle,
};
use crate::types::{
    AlignConfig, AlignmentFit, PlanarCorrespondence, PlanarFit, PoseCorrespondence, Se2, Se3,
    SplitCifState,
};

#[inline]
fn huber_weight(r: f64, delta: f64) -> f64 {
    if r <= delta {
        1.0
    } else {
        delta / r
    }
}

fn validate_config(cfg: &AlignConfig) -> Result<(), AlignError> {
    if !cfg.huber_delta_m.is_finite()
        || cfg.huber_delta_m <= 0.0
        || !cfg.prior_sigma_m.is_finite()
        || cfg.prior_sigma_m <= 0.0
        || !cfg.prior_sigma_rad.is_finite()
        || cfg.prior_sigma_rad <= 0.0
        || !cfg.rank_eps.is_finite()
        || cfg.rank_eps <= 0.0
    {
        return Err(AlignError::InvalidConfig);
    }
    Ok(())
}

fn finite2(p: [f32; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite()
}

fn finite3(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn validate_weight(weight: f32) -> Result<f64, AlignError> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(AlignError::InvalidSample);
    }
    Ok(f64::from(weight))
}

fn saturate_inliers(n: usize) -> u16 {
    n.min(u16::MAX as usize) as u16
}

/// Solve planar 3-DoF `(dx, dz, dyaw)` Huber IRLS alignment from point and wall-normal matches.
pub fn align_se2_huber(
    correspondences: &[PlanarCorrespondence],
    rough: &Se2,
    cfg: &AlignConfig,
) -> Result<PlanarFit, AlignError> {
    validate_config(cfg)?;
    if correspondences.is_empty() {
        return Err(AlignError::NoSamples);
    }
    if !finite2(rough.offset_m) || !rough.yaw_rad.is_finite() {
        return Err(AlignError::InvalidSample);
    }
    let delta = f64::from(cfg.huber_delta_m);
    let wp = 1.0 / (f64::from(cfg.prior_sigma_m) * f64::from(cfg.prior_sigma_m));
    let wy = 1.0 / (f64::from(cfg.prior_sigma_rad) * f64::from(cfg.prior_sigma_rad));

    let map_pt = |theta: [f64; 3], p: [f64; 2]| -> [f64; 2] {
        let yaw = f64::from(rough.yaw_rad) + theta[2];
        let c = cos(yaw);
        let s = sin(yaw);
        let dx = p[0] - (f64::from(rough.offset_m[0]) + theta[0]);
        let dz = p[1] - (f64::from(rough.offset_m[1]) + theta[1]);
        [c * dx + s * dz, -s * dx + c * dz]
    };

    let mut theta = [0.0_f64; 3];
    let mut rank_rows: Vec<[f64; 3]> = Vec::new();
    let mut iters = 0u8;
    let max_it = cfg.max_iterations;

    for round in 0..=max_it {
        iters = round;
        let mut m = [[0.0_f64; 3]; 3];
        let mut b = [0.0_f64; 3];
        rank_rows.clear();

        for corr in correspondences {
            match *corr {
                PlanarCorrespondence::Point {
                    world_m,
                    plan_m,
                    weight,
                } => {
                    if !finite2(world_m) || !finite2(plan_m) {
                        return Err(AlignError::InvalidSample);
                    }
                    let base_w = validate_weight(weight)?;
                    if base_w == 0.0 {
                        continue;
                    }
                    let wm = [f64::from(world_m[0]), f64::from(world_m[1])];
                    let pm = [f64::from(plan_m[0]), f64::from(plan_m[1])];
                    let q = map_pt(theta, wm);
                    let ex = q[0] - pm[0];
                    let ey = q[1] - pm[1];
                    let r = sqrt(ex * ex + ey * ey);
                    let w = base_w * huber_weight(r, delta);
                    let yaw = f64::from(rough.yaw_rad) + theta[2];
                    let c = cos(yaw);
                    let s = sin(yaw);
                    let r0 = [-c, -s, q[1]];
                    let r1 = [s, -c, -q[0]];
                    rank_rows.push(r0);
                    rank_rows.push(r1);
                    accum3(&mut m, &mut b, r0, ex, w);
                    accum3(&mut m, &mut b, r1, ey, w);
                }
                PlanarCorrespondence::Line {
                    world_m,
                    anchor_m,
                    normal,
                    weight,
                } => {
                    if !finite2(world_m) || !finite2(anchor_m) || !finite2(normal) {
                        return Err(AlignError::InvalidSample);
                    }
                    let base_w = validate_weight(weight)?;
                    if base_w == 0.0 {
                        continue;
                    }
                    let wm = [f64::from(world_m[0]), f64::from(world_m[1])];
                    let am = [f64::from(anchor_m[0]), f64::from(anchor_m[1])];
                    let nm = [f64::from(normal[0]), f64::from(normal[1])];
                    let q = map_pt(theta, wm);
                    let e = nm[0] * (q[0] - am[0]) + nm[1] * (q[1] - am[1]);
                    let w = base_w * huber_weight(e.abs(), delta);
                    let yaw = f64::from(rough.yaw_rad) + theta[2];
                    let c = cos(yaw);
                    let s = sin(yaw);
                    let row = [
                        nm[0] * (-c) + nm[1] * s,
                        nm[0] * (-s) + nm[1] * (-c),
                        nm[0] * q[1] + nm[1] * (-q[0]),
                    ];
                    rank_rows.push(row);
                    accum3(&mut m, &mut b, row, e, w);
                }
            }
        }

        m[0][0] += wp;
        m[1][1] += wp;
        m[2][2] += wy;
        b[0] -= wp * theta[0];
        b[1] -= wp * theta[1];
        b[2] -= wy * theta[2];

        let step = solve_linear(m, b, 1e-12).ok_or(AlignError::SingularSystem)?;
        for i in 0..3 {
            theta[i] += step[i];
        }
        let step_len = sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
        if step_len < 1e-6 {
            break;
        }
    }

    let rank = constraint_rank(&rank_rows, f64::from(cfg.rank_eps)) as u8;
    if rank < 3 {
        return Err(AlignError::UnderDetermined { rank, required: 3 });
    }

    let mut outliers = Vec::new();
    let mut sum2 = 0.0;
    let mut active = 0usize;
    for (idx, corr) in correspondences.iter().enumerate() {
        let weight = match *corr {
            PlanarCorrespondence::Point { weight, .. }
            | PlanarCorrespondence::Line { weight, .. } => weight,
        };
        if weight == 0.0 {
            continue;
        }
        active += 1;
        let r = match *corr {
            PlanarCorrespondence::Point {
                world_m, plan_m, ..
            } => {
                let q = map_pt(theta, [f64::from(world_m[0]), f64::from(world_m[1])]);
                let ex = q[0] - f64::from(plan_m[0]);
                let ey = q[1] - f64::from(plan_m[1]);
                sqrt(ex * ex + ey * ey)
            }
            PlanarCorrespondence::Line {
                world_m,
                anchor_m,
                normal,
                ..
            } => {
                let q = map_pt(theta, [f64::from(world_m[0]), f64::from(world_m[1])]);
                (f64::from(normal[0]) * (q[0] - f64::from(anchor_m[0]))
                    + f64::from(normal[1]) * (q[1] - f64::from(anchor_m[1])))
                .abs()
            }
        };
        if r > delta {
            outliers.push(idx);
        }
        sum2 += r * r;
    }
    if active == 0 {
        return Err(AlignError::NoSamples);
    }

    let inlier_count = saturate_inliers(active.saturating_sub(outliers.len()));
    let rms_mm = (sqrt(sum2 / active as f64) * 1e3) as f32;
    let transform = Se2 {
        offset_m: [
            rough.offset_m[0] + theta[0] as f32,
            rough.offset_m[1] + theta[1] as f32,
        ],
        yaw_rad: wrap_angle(f64::from(rough.yaw_rad) + theta[2]) as f32,
    };

    Ok(PlanarFit {
        transform,
        delta_m: [theta[0] as f32, theta[1] as f32],
        delta_yaw_rad: theta[2] as f32,
        rms_mm,
        inlier_count,
        rank,
        iterations: iters,
        outliers,
    })
}

fn accum3(m: &mut [[f64; 3]; 3], b: &mut [f64; 3], row: [f64; 3], e: f64, w: f64) {
    for a in 0..3 {
        for c in 0..3 {
            m[a][c] += w * row[a] * row[c];
        }
        b[a] -= w * row[a] * e;
    }
}

/// Solve 6-DoF rigid `SE(3)` Huber IRLS alignment mapping `src_m` to `dst_m`.
pub fn align_se3_huber(
    correspondences: &[PoseCorrespondence],
    rough: &Se3,
    cfg: &AlignConfig,
) -> Result<AlignmentFit, AlignError> {
    validate_config(cfg)?;
    if correspondences.is_empty() {
        return Err(AlignError::NoSamples);
    }
    if !finite3(rough.t_m)
        || !rough.q_xyzw[0].is_finite()
        || !rough.q_xyzw[1].is_finite()
        || !rough.q_xyzw[2].is_finite()
        || !rough.q_xyzw[3].is_finite()
    {
        return Err(AlignError::InvalidSample);
    }
    let q = [
        f64::from(rough.q_xyzw[0]),
        f64::from(rough.q_xyzw[1]),
        f64::from(rough.q_xyzw[2]),
        f64::from(rough.q_xyzw[3]),
    ];
    let q_norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !q_norm_sq.is_finite() || q_norm_sq <= 1e-12 {
        return Err(AlignError::InvalidSample);
    }
    let delta = f64::from(cfg.huber_delta_m);
    let wt = 1.0 / (f64::from(cfg.prior_sigma_m) * f64::from(cfg.prior_sigma_m));
    let wr = 1.0 / (f64::from(cfg.prior_sigma_rad) * f64::from(cfg.prior_sigma_rad));

    let r_rough = orthonormalize_so3(&mat3_from_quat(q));
    let t_rough = [
        f64::from(rough.t_m[0]),
        f64::from(rough.t_m[1]),
        f64::from(rough.t_m[2]),
    ];
    let mut r = r_rough;
    let mut t = t_rough;

    for corr in correspondences {
        if !finite3(corr.src_m) || !finite3(corr.dst_m) {
            return Err(AlignError::InvalidSample);
        }
        validate_weight(corr.weight)?;
    }
    let mut iters = 0u8;
    let mut rank_rotation = r;
    let rough_t = mat3_transpose(&r_rough);
    for round in 0..=cfg.max_iterations {
        iters = round;
        rank_rotation = r;
        // J = [I, -[p]x]. Accumulate only the nonzero blocks of J' W J.
        let mut weight = wt;
        let mut center = [0.0; 3];
        let mut bt = [0.0; 3];
        let mut br = [0.0; 3];
        let mut inertia = [[0.0; 3]; 3];
        for corr in correspondences {
            if corr.weight == 0.0 {
                continue;
            }
            let p = mat3_mul_vec(&r, corr.src_m.map(f64::from));
            let e = sub3(add3(p, t), corr.dst_m.map(f64::from));
            let d2 = dot3(e, e);
            let mut w = f64::from(corr.weight);
            if d2 > delta * delta {
                w *= delta / sqrt(d2);
            }
            let wp = scale3(p, w);
            weight += w;
            center = add3(center, wp);
            bt = sub3(bt, scale3(e, w));
            br = sub3(br, cross3(wp, e));
            let [xx, yy, zz] = [wp[0] * p[0], wp[1] * p[1], wp[2] * p[2]];
            inertia[0][0] += yy + zz;
            inertia[1][1] += xx + zz;
            inertia[2][2] += xx + yy;
            inertia[0][1] -= wp[0] * p[1];
            inertia[0][2] -= wp[0] * p[2];
            inertia[1][2] -= wp[1] * p[2];
        }
        if round != 0 {
            let w_err = so3_log(&mat3_mul(&r, &rough_t));
            bt = sub3(bt, scale3(sub3(t, t_rough), wt));
            br = sub3(br, scale3(w_err, wr));
        }

        // Eliminate the scalar translation block. The Schur complement
        // subtracts the inertia of the weighted centroid, including the prior.
        let inv = 1.0 / weight;
        let mean = scale3(center, inv);
        let [xx, yy, zz] = [
            center[0] * mean[0],
            center[1] * mean[1],
            center[2] * mean[2],
        ];
        inertia[0][0] += wr - (yy + zz);
        inertia[1][1] += wr - (xx + zz);
        inertia[2][2] += wr - (xx + yy);
        for i in 0..3 {
            for j in i + 1..3 {
                inertia[i][j] += center[i] * mean[j];
                inertia[j][i] = inertia[i][j];
            }
        }
        let rhs = sub3(br, cross3(mean, bt));
        let dw = solve_linear(inertia, rhs, 1e-12).ok_or(AlignError::SingularSystem)?;
        let dt = add3(scale3(bt, inv), cross3(mean, dw));
        t = add3(t, dt);
        // Each update is a rotation. Remove accumulated roundoff once
        // after the bounded iteration loop, before exporting the fit.
        r = mat3_mul(&so3_exp(dw), &r);
        if dot3(dt, dt) + dot3(dw, dw) < 1e-12 {
            break;
        }
    }

    r = orthonormalize_so3(&r);

    // Rank uses unweighted rows at the last linearization, before the step.
    let rows = correspondences
        .iter()
        .filter(|c| c.weight != 0.0)
        .flat_map(|corr| {
            let [x, y, z] = mat3_mul_vec(&rank_rotation, corr.src_m.map(f64::from));
            [
                [1., 0., 0., 0., z, -y],
                [0., 1., 0., -z, 0., x],
                [0., 0., 1., y, -x, 0.],
            ]
        });
    let mut basis = [[0.0; 6]; 6];
    let mut rank = 0;
    for row in rows {
        if let Some(v) = orthogonalize(row, &basis[..rank], f64::from(cfg.rank_eps)) {
            basis[rank] = v;
            rank += 1;
            if rank == 6 {
                break;
            }
        }
    }
    let rank = rank as u8;
    if rank < 6 {
        return Err(AlignError::UnderDetermined { rank, required: 6 });
    }

    let mut outliers = Vec::new();
    let mut sum2 = 0.0;
    let mut active = 0usize;
    for (idx, corr) in correspondences.iter().enumerate() {
        if corr.weight == 0.0 {
            continue;
        }
        active += 1;
        let p_src = [
            f64::from(corr.src_m[0]),
            f64::from(corr.src_m[1]),
            f64::from(corr.src_m[2]),
        ];
        let p_dst = [
            f64::from(corr.dst_m[0]),
            f64::from(corr.dst_m[1]),
            f64::from(corr.dst_m[2]),
        ];
        let e = sub3(add3(mat3_mul_vec(&r, p_src), t), p_dst);
        let d2 = dot3(e, e);
        if d2 > delta * delta {
            outliers.push(idx);
        }
        sum2 += d2;
    }
    if active == 0 {
        return Err(AlignError::NoSamples);
    }

    let inlier_count = saturate_inliers(active.saturating_sub(outliers.len()));
    let rms_mm = (sqrt(sum2 / active as f64) * 1e3) as f32;
    let q = quat_from_mat3(&r);
    Ok(AlignmentFit {
        transform: Se3 {
            t_m: [t[0] as f32, t[1] as f32, t[2] as f32],
            q_xyzw: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
        },
        rms_mm,
        inlier_count,
        rank,
        iterations: iters,
        huber_delta_mm: cfg.huber_delta_m * 1e3,
        outliers,
    })
}

impl SplitCifState {
    /// Initialize a Split Covariance Intersection Filter (`arxiv:2310.17879`) state.
    pub fn new(initial: [f64; 6], sigma_pos: f64, sigma_rot: f64) -> Self {
        let mut p = [[0.0_f64; 6]; 6];
        for i in 0..3 {
            p[i][i] = sigma_pos * sigma_pos;
            p[i + 3][i + 3] = sigma_rot * sigma_rot;
        }
        Self {
            state: initial,
            cov_corr: p,
            cov_indep: [[0.0; 6]; 6],
        }
    }

    /// Perform one conservative Split CIF measurement update with Mahalanobis outlier gating.
    ///
    /// Returns `Ok(true)` if accepted or `Ok(false)` if rejected by `chi2_gate`.
    pub fn update(
        &mut self,
        z: [f64; 6],
        r_meas: &[[f64; 6]; 6],
        omega: f64,
        chi2_gate: f64,
    ) -> Result<bool, AlignError> {
        if !omega.is_finite() || !chi2_gate.is_finite() || chi2_gate <= 0.0 {
            return Err(AlignError::InvalidConfig);
        }
        for v in z {
            if !v.is_finite() {
                return Err(AlignError::InvalidSample);
            }
        }
        for row in r_meas {
            for v in row {
                if !v.is_finite() {
                    return Err(AlignError::InvalidSample);
                }
            }
        }
        let w = omega.clamp(0.05, 0.95);
        let mut p1 = [[0.0_f64; 6]; 6];
        let p1_indep = self.cov_indep;
        for i in 0..6 {
            for j in 0..6 {
                p1[i][j] = self.cov_corr[i][j] / w + self.cov_indep[i][j];
            }
        }
        let mut s = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                s[i][j] = p1[i][j] + r_meas[i][j] / (1.0 - w);
            }
        }
        let s_inv = invert_6x6(&s, 1e-12).ok_or(AlignError::SingularSystem)?;
        let mut innov = [0.0_f64; 6];
        for i in 0..6 {
            innov[i] = z[i] - self.state[i];
        }
        let mut maha = 0.0;
        for i in 0..6 {
            let mut acc = 0.0;
            for j in 0..6 {
                acc += s_inv[i][j] * innov[j];
            }
            maha += innov[i] * acc;
        }
        if !maha.is_finite() || maha > chi2_gate {
            return Ok(false);
        }

        // K = P1 * S^{-1}
        let mut k = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut acc = 0.0;
                for m in 0..6 {
                    acc += p1[i][m] * s_inv[m][j];
                }
                k[i][j] = acc;
            }
        }
        for i in 0..6 {
            let mut delta = 0.0;
            for j in 0..6 {
                delta += k[i][j] * innov[j];
            }
            self.state[i] += delta;
        }
        // P_total = (I - K) * P1. Propagate the independent component through the
        // same linear map. The remainder stays correlated. This does not invent a
        // 50/50 split.
        let mut ik = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for m in 0..6 {
                ik[i][m] = (if i == m { 1.0 } else { 0.0 }) - k[i][m];
            }
        }
        let mut p_new = [[0.0_f64; 6]; 6];
        let mut pi_new = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut acc = 0.0;
                let mut acc_i = 0.0;
                for m in 0..6 {
                    acc += ik[i][m] * p1[m][j];
                    let mut inner = 0.0;
                    for n in 0..6 {
                        inner += p1_indep[m][n] * ik[j][n];
                    }
                    acc_i += ik[i][m] * inner;
                }
                p_new[i][j] = acc;
                pi_new[i][j] = acc_i;
            }
        }
        for i in 0..6 {
            for j in 0..6 {
                let pi = 0.5 * (pi_new[i][j] + pi_new[j][i]);
                let pt = 0.5 * (p_new[i][j] + p_new[j][i]);
                self.cov_indep[i][j] = pi;
                self.cov_corr[i][j] = pt - pi;
            }
        }
        Ok(true)
    }
}
