//! Planar `PnP-ProCay78` pose solver (`arxiv:2601.12567`) and optional Lie-group
//! kinetic particle flow pose sampler (`arxiv:2612.43084`).

use alloc::vec::Vec;
use libm::{cos, exp, sin, sqrt};

use crate::error::TagError;
use crate::linalg::{
    add3, cholesky_solve, cross3, dot3, mat3_from_cayley, mat3_from_quat, mat3_mul, mat3_mul_vec,
    mat3_transpose, norm3, orthonormalize_so3, quat_from_mat3, scale3, so3_exp, so3_log,
    solve_homography_4pt, sub3, Mat3, Vec3,
};
use crate::types::{CameraIntrinsics, LieFlowConfig, PoseEstimate, PoseParticle, Se3};

/// Canonical planar tag-frame corners (`[TL, TR, BR, BL]`, `+Z` out of tag face).
#[inline]
pub fn tag_object_corners(tag_size_m: f64) -> [Vec3; 4] {
    let h = 0.5 * tag_size_m;
    [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]]
}

/// Solve planar 4-corner pose using `PnP-ProCay78` (hybrid Cayley rotation parameterization,
/// analytically eliminated translation surrogate, and deterministic two-canonical-vector seeds).
pub fn solve_planar_pose(
    corners_px: &[[f32; 2]; 4],
    tag_size_m: f64,
    intrinsics: &CameraIntrinsics,
) -> Result<PoseEstimate, TagError> {
    if !tag_size_m.is_finite() || tag_size_m <= 0.0 {
        return Err(TagError::InvalidTagSize);
    }
    if !intrinsics.fx.is_finite()
        || !intrinsics.fy.is_finite()
        || !intrinsics.cx.is_finite()
        || !intrinsics.cy.is_finite()
        || intrinsics.fx <= 0.0
        || intrinsics.fy <= 0.0
    {
        return Err(TagError::InvalidIntrinsics);
    }

    let obj = tag_object_corners(tag_size_m);
    let mut img = [[0.0_f64; 2]; 4];
    let mut rays = [[0.0_f64; 3]; 4];
    for i in 0..4 {
        let u = f64::from(corners_px[i][0]);
        let v = f64::from(corners_px[i][1]);
        if !u.is_finite() || !v.is_finite() {
            return Err(TagError::DegenerateGeometry);
        }
        img[i] = [u, v];
        let q = [
            (u - intrinsics.cx) / intrinsics.fx,
            (v - intrinsics.cy) / intrinsics.fy,
            1.0,
        ];
        let n = norm3(q);
        rays[i] = scale3(q, 1.0 / n);
    }

    // Build planar homography in normalized image coords from tag XY plane `[-h, h]^2`.
    let h_half = 0.5 * tag_size_m;
    let src_plane = [
        [-h_half, h_half],
        [h_half, h_half],
        [h_half, -h_half],
        [-h_half, -h_half],
    ];
    let dst_norm = [
        [
            (img[0][0] - intrinsics.cx) / intrinsics.fx,
            (img[0][1] - intrinsics.cy) / intrinsics.fy,
        ],
        [
            (img[1][0] - intrinsics.cx) / intrinsics.fx,
            (img[1][1] - intrinsics.cy) / intrinsics.fy,
        ],
        [
            (img[2][0] - intrinsics.cx) / intrinsics.fx,
            (img[2][1] - intrinsics.cy) / intrinsics.fy,
        ],
        [
            (img[3][0] - intrinsics.cx) / intrinsics.fx,
            (img[3][1] - intrinsics.cy) / intrinsics.fy,
        ],
    ];
    let hmat = solve_homography_4pt(&src_plane, &dst_norm).ok_or(TagError::DegenerateGeometry)?;

    // Deterministic two-canonical-vector seeds (`e1 = [1,0,0]`, `e2 = [0,1,0]`) plus planar flip.
    let seeds = build_canonical_seeds(&hmat)?;
    let mut solved: Vec<(Mat3, Vec3, f64)> = Vec::with_capacity(seeds.len());
    for (r0, t0) in seeds {
        if let Some((r, t, sse)) = refine_procay78(r0, t0, &obj, &img, &rays, intrinsics) {
            if check_chirality(&r, t, &obj) {
                solved.push((r, t, sse));
            }
        }
    }
    if solved.is_empty() {
        return Err(TagError::PoseConvergenceFailed);
    }

    solved.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (r1, t1, sse1) = solved[0];
    let rmse1 = sqrt(sse1 / 4.0) as f32;

    // Look for a genuinely distinct secondary mirror pose (>= 15 deg rotation separation).
    let mut secondary: Option<(Mat3, Vec3, f64)> = None;
    for cand in solved.iter().skip(1) {
        let dr = mat3_mul(&mat3_transpose(&r1), &cand.0);
        let ang = norm3(so3_log(&dr));
        if ang > 0.25 {
            secondary = Some(*cand);
            break;
        }
    }

    let (secondary_pose, ratio) = match secondary {
        Some((r2, t2, sse2)) => {
            let ratio = if sse1 > 1e-12 {
                (sse2 / sse1) as f32
            } else if sse2 > 1e-6 {
                1e6
            } else {
                1.0
            };
            (Some(to_se3(&r2, t2)), ratio)
        }
        None => (None, 1e6),
    };

    Ok(PoseEstimate {
        pose: to_se3(&r1, t1),
        reproj_rmse_px: rmse1,
        secondary_pose,
        pose_error_ratio: ratio,
        ambiguous: secondary_pose.is_some() && ratio < 1.5,
    })
}

fn to_se3(r: &Mat3, t: Vec3) -> Se3 {
    let q = quat_from_mat3(r);
    Se3 {
        t_m: [t[0] as f32, t[1] as f32, t[2] as f32],
        q_xyzw: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
    }
}

fn build_canonical_seeds(hmat: &Mat3) -> Result<Vec<(Mat3, Vec3)>, TagError> {
    let mut c1 = [hmat[0][0], hmat[1][0], hmat[2][0]];
    let mut c2 = [hmat[0][1], hmat[1][1], hmat[2][1]];
    let mut t = [hmat[0][2], hmat[1][2], hmat[2][2]];
    let n1 = norm3(c1);
    let n2 = norm3(c2);
    let s = sqrt(n1 * n2);
    if !s.is_finite() || s < 1e-9 {
        return Err(TagError::DegenerateGeometry);
    }
    let sign = if t[2] < 0.0 { -1.0 } else { 1.0 };
    c1 = scale3(c1, sign / n1);
    c2 = scale3(c2, sign / n2);
    t = scale3(t, sign / s);

    // Seed 0: canonical column-1 dominant frame.
    let c3_a = cross3(c1, c2);
    let r_a = orthonormalize_so3(&[
        [c1[0], c2[0], c3_a[0]],
        [c1[1], c2[1], c3_a[1]],
        [c1[2], c2[2], c3_a[2]],
    ]);

    // Seed 1: canonical column-2 dominant frame (symmetry balancing when foreshortened).
    let c1_b = sub3(c1, scale3(c2, dot3(c1, c2)));
    let c1_bn = norm3(c1_b).max(1e-12);
    let c1_bu = scale3(c1_b, 1.0 / c1_bn);
    let c3_b = cross3(c1_bu, c2);
    let r_b = orthonormalize_so3(&[
        [c1_bu[0], c2[0], c3_b[0]],
        [c1_bu[1], c2[1], c3_b[1]],
        [c1_bu[2], c2[2], c3_b[2]],
    ]);

    // Seed 2: planar mirror branch reflection across the view ray through the tag center.
    let t_dir = scale3(t, 1.0 / norm3(t).max(1e-12));
    let n_vec = [r_a[0][2], r_a[1][2], r_a[2][2]];
    let proj = dot3(n_vec, t_dir);
    let n_flip = sub3(n_vec, scale3(t_dir, 2.0 * proj));
    let r_flip = reflection_seed(&r_a, n_flip);

    Ok(alloc::vec![(r_a, t), (r_b, t), (r_flip, t)])
}

fn reflection_seed(r_a: &Mat3, n_flip: Vec3) -> Mat3 {
    let mut c3 = scale3(n_flip, 1.0 / norm3(n_flip).max(1e-12));
    let x0 = [r_a[0][0], r_a[1][0], r_a[2][0]];
    let mut c1 = sub3(x0, scale3(c3, dot3(x0, c3)));
    let l1 = norm3(c1);
    if l1 < 1e-6 {
        let y0 = [r_a[0][1], r_a[1][1], r_a[2][1]];
        c1 = sub3(y0, scale3(c3, dot3(y0, c3)));
    }
    c1 = scale3(c1, 1.0 / norm3(c1).max(1e-12));
    let c2 = cross3(c3, c1);
    if c3[2] > 0.0 {
        c3 = scale3(c3, -1.0);
        let c2_neg = scale3(c2, -1.0);
        return [
            [c1[0], c2_neg[0], c3[0]],
            [c1[1], c2_neg[1], c3[1]],
            [c1[2], c2_neg[2], c3[2]],
        ];
    }
    [
        [c1[0], c2[0], c3[0]],
        [c1[1], c2[1], c3[1]],
        [c1[2], c2[2], c3[2]],
    ]
}

/// Cached Cholesky factor of the ray-only translation normal matrix.
struct RayFactor {
    l: [[f64; 3]; 3],
}

fn factor_ray_system(rays: &[Vec3; 4]) -> Option<RayFactor> {
    let mut m = [[0.0_f64; 3]; 3];
    for q in rays {
        for row in 0..3 {
            for col in 0..3 {
                let id = if row == col { 1.0 } else { 0.0 };
                m[row][col] += id - q[row] * q[col];
            }
        }
    }
    let mut l = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut sum = m[i][j];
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
    Some(RayFactor { l })
}

fn solve_ray_factor(factor: &RayFactor, b: &[f64; 3]) -> Option<Vec3> {
    let l = &factor.l;
    let mut y = [0.0; 3];
    for i in 0..3 {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = y[i];
        for k in (i + 1)..3 {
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

/// Analytically eliminate translation `t(R)` via the cached ray-system factor.
fn eliminate_translation(
    r: &Mat3,
    obj: &[Vec3; 4],
    rays: &[Vec3; 4],
    factor: &RayFactor,
) -> Option<Vec3> {
    let mut b = [0.0_f64; 3];
    // SoA layout of the four rotated object points.
    let mut rx = [[0.0_f64; 4]; 3];
    for i in 0..4 {
        let p = mat3_mul_vec(r, obj[i]);
        rx[0][i] = p[0];
        rx[1][i] = p[1];
        rx[2][i] = p[2];
    }
    for i in 0..4 {
        let q = rays[i];
        let p = [rx[0][i], rx[1][i], rx[2][i]];
        let q_dot_rx = dot3(q, p);
        for row in 0..3 {
            b[row] -= p[row] - q[row] * q_dot_rx;
        }
    }
    solve_ray_factor(factor, &b)
}

fn reprojection_residuals(
    r: &Mat3,
    t: Vec3,
    obj: &[Vec3; 4],
    img: &[[f64; 2]; 4],
    intr: &CameraIntrinsics,
) -> Option<([f64; 8], f64)> {
    let mut res = [0.0_f64; 8];
    let mut sse = 0.0;
    for i in 0..4 {
        let p = add3(mat3_mul_vec(r, obj[i]), t);
        if !p[2].is_finite() || p[2] <= 1e-6 {
            return None;
        }
        let u = intr.fx * (p[0] / p[2]) + intr.cx;
        let v = intr.fy * (p[1] / p[2]) + intr.cy;
        let ru = u - img[i][0];
        let rv = v - img[i][1];
        res[2 * i] = ru;
        res[2 * i + 1] = rv;
        sse += ru * ru + rv * rv;
    }
    Some((res, sse))
}

fn check_chirality(r: &Mat3, t: Vec3, obj: &[Vec3; 4]) -> bool {
    obj.iter().all(|&x| add3(mat3_mul_vec(r, x), t)[2] > 1e-4)
}

fn refine_procay78(
    mut r_base: Mat3,
    t_init: Vec3,
    obj: &[Vec3; 4],
    img: &[[f64; 2]; 4],
    rays: &[Vec3; 4],
    intr: &CameraIntrinsics,
) -> Option<(Mat3, Vec3, f64)> {
    // Phase 1: Cayley 3-DoF optimization with analytically eliminated translation `t(R(c))`.
    let factor = factor_ray_system(rays)?;
    let mut c = [0.0_f64; 3];
    let mut t = eliminate_translation(&r_base, obj, rays, &factor).unwrap_or(t_init);
    let (_, mut sse) = reprojection_residuals(&r_base, t, obj, img, intr)?;
    let mut lambda = 1e-3;
    let eps = 1e-6;

    for _ in 0..16 {
        let r_cur = mat3_mul(&r_base, &mat3_from_cayley(c));
        let t_cur = eliminate_translation(&r_cur, obj, rays, &factor)?;
        let (res0, sse0) = reprojection_residuals(&r_cur, t_cur, obj, img, intr)?;
        sse = sse0;
        t = t_cur;

        let mut j = [[0.0_f64; 3]; 8];
        let mut ok = true;
        // Batched SoA perturbations of the three Cayley axes.
        let mut pert_r = [r_cur; 3];
        for k in 0..3 {
            let mut cp = c;
            cp[k] += eps;
            pert_r[k] = mat3_mul(&r_base, &mat3_from_cayley(cp));
        }
        for k in 0..3 {
            let rp = pert_r[k];
            let Some(tp) = eliminate_translation(&rp, obj, rays, &factor) else {
                ok = false;
                break;
            };
            let Some((resp, _)) = reprojection_residuals(&rp, tp, obj, img, intr) else {
                ok = false;
                break;
            };
            for r in 0..8 {
                j[r][k] = (resp[r] - res0[r]) / eps;
            }
        }
        if !ok {
            break;
        }
        let mut h = [[0.0_f64; 3]; 3];
        let mut g = [0.0_f64; 3];
        for r in 0..8 {
            for a in 0..3 {
                g[a] -= j[r][a] * res0[r];
                for b in 0..3 {
                    h[a][b] += j[r][a] * j[r][b];
                }
            }
        }
        for (a, row) in h.iter_mut().enumerate() {
            row[a] += lambda * row[a].max(1.0);
        }
        let Some(dc) = cholesky_solve(&h, &g) else {
            lambda *= 10.0;
            continue;
        };
        let c_try = [c[0] + dc[0], c[1] + dc[1], c[2] + dc[2]];
        let r_try = mat3_mul(&r_base, &mat3_from_cayley(c_try));
        if let Some(t_try) = eliminate_translation(&r_try, obj, rays, &factor) {
            if let Some((_, sse_try)) = reprojection_residuals(&r_try, t_try, obj, img, intr) {
                if sse_try < sse0 {
                    c = c_try;
                    t = t_try;
                    sse = sse_try;
                    lambda = (lambda * 0.3).max(1e-7);
                    // Re-center Cayley frame well before 180-deg singularity (`||c|| -> inf`).
                    if norm3(c) > 1.0 {
                        r_base = orthonormalize_so3(&r_try);
                        c = [0.0; 3];
                    }
                    if norm3(dc) < 1e-9 {
                        break;
                    }
                    continue;
                }
            }
        }
        lambda *= 10.0;
        if lambda > 1e8 {
            break;
        }
    }

    // Phase 2: Polish full 6-DoF `[w, dt]` in tangent space to hit exact ML reprojection minimum.
    let mut r = orthonormalize_so3(&mat3_mul(&r_base, &mat3_from_cayley(c)));
    let mut lam6 = 1e-3;
    for _ in 0..10 {
        let Some((res0, sse0)) = reprojection_residuals(&r, t, obj, img, intr) else {
            break;
        };
        sse = sse0;
        let mut j = [[0.0_f64; 6]; 8];
        for i in 0..4 {
            let p = add3(mat3_mul_vec(&r, obj[i]), t);
            let inv_z = 1.0 / p[2];
            let inv_z2 = inv_z * inv_z;
            let j_proj = [
                [intr.fx * inv_z, 0.0, -intr.fx * p[0] * inv_z2],
                [0.0, intr.fy * inv_z, -intr.fy * p[1] * inv_z2],
            ];
            let rx = mat3_mul_vec(&r, obj[i]);
            // Left perturbation: (I + [dw]_x) R x + t + dt => dP/dw = -[Rx]_x, dP/dt = I.
            let dp_dw = [
                [0.0, rx[2], -rx[1]],
                [-rx[2], 0.0, rx[0]],
                [rx[1], -rx[0], 0.0],
            ];
            for row in 0..2 {
                for k in 0..3 {
                    j[2 * i + row][k] = dot3(j_proj[row], [dp_dw[0][k], dp_dw[1][k], dp_dw[2][k]]);
                    j[2 * i + row][k + 3] = j_proj[row][k];
                }
            }
        }
        let mut h = [[0.0_f64; 6]; 6];
        let mut g = [0.0_f64; 6];
        for row in 0..8 {
            for a in 0..6 {
                g[a] -= j[row][a] * res0[row];
                for b in 0..6 {
                    h[a][b] += j[row][a] * j[row][b];
                }
            }
        }
        for (a, row) in h.iter_mut().enumerate() {
            row[a] += lam6 * row[a].max(1.0);
        }
        let Some(dx) = cholesky_solve(&h, &g) else {
            lam6 *= 10.0;
            continue;
        };
        let r_try = orthonormalize_so3(&mat3_mul(&so3_exp([dx[0], dx[1], dx[2]]), &r));
        let t_try = [t[0] + dx[3], t[1] + dx[4], t[2] + dx[5]];
        if let Some((_, sse_try)) = reprojection_residuals(&r_try, t_try, obj, img, intr) {
            if sse_try < sse0 {
                r = r_try;
                t = t_try;
                sse = sse_try;
                lam6 = (lam6 * 0.3).max(1e-7);
                let step2: f64 = dx.iter().map(|v| v * v).sum();
                if step2 < 1e-18 {
                    break;
                }
                continue;
            }
        }
        lam6 *= 10.0;
        if lam6 > 1e8 {
            break;
        }
    }

    if !sse.is_finite() {
        return None;
    }
    Some((r, t, sse))
}

/// Maximum particle count accepted by [`sample_lie_flow_pnp`].
pub const MAX_LIE_PARTICLES: usize = 256;
/// Maximum flow steps accepted by [`sample_lie_flow_pnp`].
pub const MAX_LIE_STEPS: usize = 64;

fn validate_lie_flow(cfg: &LieFlowConfig) -> Result<(), TagError> {
    if cfg.particle_count > MAX_LIE_PARTICLES || cfg.steps > MAX_LIE_STEPS {
        return Err(TagError::InvalidLieFlow);
    }
    if !cfg.step_size.is_finite()
        || cfg.step_size <= 0.0
        || !cfg.damping.is_finite()
        || cfg.damping < 0.0
        || !cfg.pixel_sigma.is_finite()
        || cfg.pixel_sigma <= 0.0
    {
        return Err(TagError::InvalidLieFlow);
    }
    Ok(())
}

/// Optional Bayesian Lie-group kinetic particle flow sampler for ambiguous/multi-modal PnP
/// (`arxiv:2612.43084`). Evolves particles in `se(3)` phase space from the `PnP-ProCay78` seeds.
pub fn sample_lie_flow_pnp(
    corners_px: &[[f32; 2]; 4],
    tag_size_m: f64,
    intrinsics: &CameraIntrinsics,
    cfg: &LieFlowConfig,
) -> Result<Vec<PoseParticle>, TagError> {
    validate_lie_flow(cfg)?;
    let base = solve_planar_pose(corners_px, tag_size_m, intrinsics)?;
    let obj = tag_object_corners(tag_size_m);
    let mut img = [[0.0_f64; 2]; 4];
    for i in 0..4 {
        img[i] = [f64::from(corners_px[i][0]), f64::from(corners_px[i][1])];
    }
    let count = cfg.particle_count.max(2);
    let sigma2 = (cfg.pixel_sigma * cfg.pixel_sigma).max(1e-4);
    let mut rng = cfg.seed.max(1);
    let mut next_unit = || -> f64 {
        // SplitMix64 deterministic uniform in [-1, 1].
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };

    let mut poses: Vec<(Mat3, Vec3)> = Vec::with_capacity(count);
    let mut vels: Vec<[f64; 6]> = alloc::vec![[0.0; 6]; count];
    let r1 = mat3_from_quat([
        f64::from(base.pose.q_xyzw[0]),
        f64::from(base.pose.q_xyzw[1]),
        f64::from(base.pose.q_xyzw[2]),
        f64::from(base.pose.q_xyzw[3]),
    ]);
    let t1 = [
        f64::from(base.pose.t_m[0]),
        f64::from(base.pose.t_m[1]),
        f64::from(base.pose.t_m[2]),
    ];
    let sec = base.secondary_pose.map(|p| {
        (
            mat3_from_quat([
                f64::from(p.q_xyzw[0]),
                f64::from(p.q_xyzw[1]),
                f64::from(p.q_xyzw[2]),
                f64::from(p.q_xyzw[3]),
            ]),
            [
                f64::from(p.t_m[0]),
                f64::from(p.t_m[1]),
                f64::from(p.t_m[2]),
            ],
        )
    });

    for i in 0..count {
        let (r0, t0) = if let Some((r2, t2)) = sec {
            if i % 2 == 1 {
                (r2, t2)
            } else {
                (r1, t1)
            }
        } else {
            (r1, t1)
        };
        let dw = [next_unit() * 0.03, next_unit() * 0.03, next_unit() * 0.03];
        let dt = [next_unit() * 0.01, next_unit() * 0.01, next_unit() * 0.01];
        poses.push((
            orthonormalize_so3(&mat3_mul(&so3_exp(dw), &r0)),
            add3(t0, dt),
        ));
    }

    let eps = 1e-5;
    for _ in 0..cfg.steps {
        for i in 0..count {
            let (r, t) = poses[i];
            let Some((_, sse0)) = reprojection_residuals(&r, t, &obj, &img, intrinsics) else {
                continue;
            };
            let mut grad = [0.0_f64; 6];
            for k in 0..3 {
                let mut dw = [0.0; 3];
                dw[k] = eps;
                if let Some((_, ssep)) =
                    reprojection_residuals(&mat3_mul(&so3_exp(dw), &r), t, &obj, &img, intrinsics)
                {
                    grad[k] = (ssep - sse0) / (2.0 * sigma2 * eps);
                }
                let mut dt = [0.0; 3];
                dt[k] = eps;
                if let Some((_, ssep)) =
                    reprojection_residuals(&r, add3(t, dt), &obj, &img, intrinsics)
                {
                    grad[k + 3] = (ssep - sse0) / (2.0 * sigma2 * eps);
                }
            }
            for k in 0..6 {
                let clipped = grad[k].clamp(-10.0, 10.0);
                vels[i][k] = cfg.damping * vels[i][k] - cfg.step_size * clipped;
            }
            let r_new = orthonormalize_so3(&mat3_mul(
                &so3_exp([
                    vels[i][0] * cfg.step_size,
                    vels[i][1] * cfg.step_size,
                    vels[i][2] * cfg.step_size,
                ]),
                &r,
            ));
            let t_new = [
                t[0] + vels[i][3] * cfg.step_size,
                t[1] + vels[i][4] * cfg.step_size,
                (t[2] + vels[i][5] * cfg.step_size).max(1e-3),
            ];
            poses[i] = (r_new, t_new);
        }
    }

    let mut sses = Vec::with_capacity(count);
    let mut min_sse = f64::INFINITY;
    for &(r, t) in &poses {
        let sse = reprojection_residuals(&r, t, &obj, &img, intrinsics)
            .map(|(_, s)| s)
            .unwrap_or(1e12);
        min_sse = min_sse.min(sse);
        sses.push(sse);
    }

    let mut wsum = 0.0;
    let mut weights = Vec::with_capacity(count);
    for &sse in &sses {
        let w = exp(-0.5 * (sse - min_sse) / sigma2);
        weights.push(w);
        wsum += w;
    }
    let inv = 1.0 / wsum.max(1e-30);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(PoseParticle {
            pose: to_se3(&poses[i].0, poses[i].1),
            reproj_rmse_px: sqrt(sses[i] / 4.0) as f32,
            weight: (weights[i] * inv) as f32,
        });
    }
    let _ = (cos(0.0), sin(0.0));
    Ok(out)
}
