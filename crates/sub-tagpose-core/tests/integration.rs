use sub_tagpose_core::detector::render_tag36h11;
use sub_tagpose_core::linalg::{
    add3, mat3_from_quat, mat3_mul, mat3_mul_vec, mat3_transpose, norm3, quat_from_mat3, so3_exp,
    so3_log,
};
use sub_tagpose_core::{
    align_se2_huber, align_se3_huber, decode_tgp1, encode_tgp1, sample_lie_flow_pnp,
    solve_planar_pose, tag_object_corners, AlignConfig, AlignError, AlignmentRecord,
    CameraIntrinsics, DetectConfig, Detection, LieFlowConfig, PlanarCorrespondence,
    PoseCorrespondence, Se2, Se3, SplitCifState, TagBundle, TagError, TagFamily, WirePose,
    FLAG_HAS_ALIGNMENT, FLAG_HAS_POSES, TGP1_HEADER_SIZE,
};

#[test]
fn detects_upright_337px_and_size_sweep_1920x1080() {
    let w = 1920u32;
    let h = 1080u32;
    let mut canvas = vec![240u8; (w * h) as usize];
    let sizes = [
        24u32, 32, 48, 64, 96, 128, 200, 300, 336, 337, 338, 344, 480, 600,
    ];

    for decimate in [2u8, 1u8] {
        let mut det = sub_tagpose_core::Detector::new(DetectConfig {
            family: TagFamily::Tag36h11,
            bits_corrected: 2,
            decimate,
            min_contrast: 5,
        })
        .unwrap();

        for (i, &side) in sizes.iter().enumerate() {
            // Test decimate=1 on key regression sizes to keep debug test fast.
            if decimate == 1 && !matches!(side, 24 | 300 | 337 | 344) {
                continue;
            }
            canvas.fill(240u8);
            let id = (i % 8) as u16;
            let x0 = (w - side) / 2;
            let y0 = (h - side) / 2;
            render_tag36h11(&mut canvas, w, h, id, [x0, y0], side, 0).unwrap();

            let found = det.detect_gray(&canvas, w, h).unwrap();
            assert_eq!(
                found.len(),
                1,
                "decimate={decimate} side={side} id={id}: expected 1 tag, got {found:?}"
            );
            assert_eq!(found[0].id, id, "wrong id for side={side}");
            assert_eq!(found[0].hamming, 0, "unexpected hamming for side={side}");
            let expected = [
                [x0 as f32, y0 as f32],
                [(x0 + side) as f32, y0 as f32],
                [(x0 + side) as f32, (y0 + side) as f32],
                [x0 as f32, (y0 + side) as f32],
            ];
            for c in 0..4 {
                let dx = (found[0].corners_px[c][0] - expected[c][0]).abs();
                let dy = (found[0].corners_px[c][1] - expected[c][1]).abs();
                assert!(
                    dx < 2.0 && dy < 2.0,
                    "decimate={decimate} side={side} corner {c}: got {:?}, expected {:?}",
                    found[0].corners_px[c],
                    expected[c]
                );
            }
        }
    }
}

#[test]
fn detects_1280x720_and_all_four_rotations() {
    let w = 1280u32;
    let h = 720u32;
    let mut canvas = vec![235u8; (w * h) as usize];
    let mut det = sub_tagpose_core::Detector::new(DetectConfig::default()).unwrap();
    let side = 200u32;
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;

    for rot in 0u8..4 {
        canvas.fill(235u8);
        let id = u16::from(rot);
        render_tag36h11(&mut canvas, w, h, id, [x0, y0], side, rot).unwrap();
        let found = det.detect_gray(&canvas, w, h).unwrap();
        assert_eq!(found.len(), 1, "rot={rot} failed");
        assert_eq!(found[0].id, id, "rot={rot} wrong id");
        // Verify corner 0 tracks the rotated canonical TL corner.
        let tl_expected = match rot {
            0 => [x0 as f32, y0 as f32],
            1 => [(x0 + side) as f32, y0 as f32],
            2 => [(x0 + side) as f32, (y0 + side) as f32],
            _ => [x0 as f32, (y0 + side) as f32],
        };
        let err = ((found[0].corners_px[0][0] - tl_expected[0]).powi(2)
            + (found[0].corners_px[0][1] - tl_expected[1]).powi(2))
        .sqrt();
        assert!(
            err < 2.0,
            "rot={rot}: TL corner {:?} far from expected {:?}",
            found[0].corners_px[0],
            tl_expected
        );
    }
}

#[test]
fn detects_multiple_tags_and_ignores_blank_frame() {
    let w = 1024u32;
    let h = 768u32;
    let mut canvas = vec![245u8; (w * h) as usize];
    let mut det = sub_tagpose_core::Detector::new(DetectConfig::default()).unwrap();
    assert!(det.detect_gray(&canvas, w, h).unwrap().is_empty());

    render_tag36h11(&mut canvas, w, h, 3, [120, 120], 140, 0).unwrap();
    render_tag36h11(&mut canvas, w, h, 7, [600, 320], 180, 2).unwrap();
    let found = det.detect_gray(&canvas, w, h).unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found[0].id, 3);
    assert_eq!(found[1].id, 7);
}

#[test]
fn pnp_procay78_recovers_planar_pose_and_handles_180deg_rotation() {
    let intr = CameraIntrinsics {
        fx: 1200.0,
        fy: 1200.0,
        cx: 960.0,
        cy: 540.0,
        width: 1920,
        height: 1080,
    };
    let tag_size = 0.15_f64;
    let obj = tag_object_corners(tag_size);

    let cases: &[([f64; 3], [f64; 3])] = &[
        ([0.1, -0.05, 1.5], [0.25, -0.35, 0.1]),
        ([-0.4, 0.2, 3.2], [0.6, 0.4, -0.8]),
        // Near-180-degree Z-roll to exercise Cayley singularity re-centering.
        (
            [0.05, 0.05, 2.0],
            [0.15, -0.2, core::f64::consts::PI - 0.01],
        ),
    ];

    for (t_true, w_true) in cases {
        let r_true = so3_exp(*w_true);
        let mut corners = [[0.0_f32; 2]; 4];
        for (i, &p) in obj.iter().enumerate() {
            let pc = add3(mat3_mul_vec(&r_true, p), *t_true);
            corners[i] = [
                (intr.fx * pc[0] / pc[2] + intr.cx) as f32,
                (intr.fy * pc[1] / pc[2] + intr.cy) as f32,
            ];
        }
        let est = solve_planar_pose(&corners, tag_size, &intr).unwrap();
        assert!(est.reproj_rmse_px < 0.05, "rmse={}", est.reproj_rmse_px);
        let dt = [
            f64::from(est.pose.t_m[0]) - t_true[0],
            f64::from(est.pose.t_m[1]) - t_true[1],
            f64::from(est.pose.t_m[2]) - t_true[2],
        ];
        assert!(norm3(dt) < 0.005, "translation error {:?}", dt);
        let r_est = mat3_from_quat([
            f64::from(est.pose.q_xyzw[0]),
            f64::from(est.pose.q_xyzw[1]),
            f64::from(est.pose.q_xyzw[2]),
            f64::from(est.pose.q_xyzw[3]),
        ]);
        let ang_err = norm3(so3_log(&mat3_mul(&mat3_transpose(&r_true), &r_est)));
        assert!(ang_err < 0.02, "rot error rad={ang_err}");
    }

    // Smoke test Bayesian Lie-group particle flow sampler.
    let r_true = so3_exp([0.1, -0.2, 0.3]);
    let t_true = [0.0, 0.0, 2.0];
    let mut corners = [[0.0_f32; 2]; 4];
    for (i, &p) in obj.iter().enumerate() {
        let pc = add3(mat3_mul_vec(&r_true, p), t_true);
        corners[i] = [
            (intr.fx * pc[0] / pc[2] + intr.cx) as f32,
            (intr.fy * pc[1] / pc[2] + intr.cy) as f32,
        ];
    }
    let particles =
        sample_lie_flow_pnp(&corners, tag_size, &intr, &LieFlowConfig::default()).unwrap();
    assert_eq!(particles.len(), 32);
    let wsum: f32 = particles.iter().map(|p| p.weight).sum();
    assert!((wsum - 1.0).abs() < 1e-4);
}

#[test]
fn huber_se3_and_se2_reject_outliers_and_refuse_rank_deficiency() {
    let r_true = so3_exp([0.05, -0.1, 0.25]);
    let t_true = [0.4, -0.2, 0.8];
    let pts = [
        [0.0_f64, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.5],
        [-0.5, 0.8, 0.3],
    ];
    let mut corrs: Vec<PoseCorrespondence> = pts
        .iter()
        .map(|&p| {
            let d = add3(mat3_mul_vec(&r_true, p), t_true);
            PoseCorrespondence {
                src_m: [p[0] as f32, p[1] as f32, p[2] as f32],
                dst_m: [d[0] as f32, d[1] as f32, d[2] as f32],
                weight: 1.0,
            }
        })
        .collect();
    // Inject one 0.5 m outlier.
    corrs[5].dst_m[0] += 0.5;
    let fit = align_se3_huber(&corrs, &Se3::default(), &AlignConfig::default()).unwrap();
    assert_eq!(fit.rank, 6);
    assert!(fit.outliers.contains(&5));
    let t_err = norm3([
        f64::from(fit.transform.t_m[0]) - t_true[0],
        f64::from(fit.transform.t_m[1]) - t_true[1],
        f64::from(fit.transform.t_m[2]) - t_true[2],
    ]);
    assert!(t_err < 0.05, "huber se3 t_err={t_err}");

    // Single point is rank-deficient for SE(3).
    assert!(matches!(
        align_se3_huber(&corrs[..1], &Se3::default(), &AlignConfig::default()),
        Err(AlignError::UnderDetermined { required: 6, .. })
    ));

    // SE(2) planar alignment with two points and one wall line.
    let plan_corrs = [
        PlanarCorrespondence::Point {
            world_m: [1.0, 0.0],
            plan_m: [0.8, -0.2],
            weight: 1.0,
        },
        PlanarCorrespondence::Point {
            world_m: [0.0, 2.0],
            plan_m: [-0.2, 1.8],
            weight: 1.0,
        },
        PlanarCorrespondence::Line {
            world_m: [2.0, 1.0],
            anchor_m: [1.8, 0.0],
            normal: [1.0, 0.0],
            weight: 1.0,
        },
    ];
    let pfit = align_se2_huber(&plan_corrs, &Se2::default(), &AlignConfig::default()).unwrap();
    assert_eq!(pfit.rank, 3);
    assert!((pfit.delta_m[0] - 0.2).abs() < 0.01);
    assert!((pfit.delta_m[1] - 0.2).abs() < 0.01);
    assert!(matches!(
        align_se2_huber(&plan_corrs[2..3], &Se2::default(), &AlignConfig::default()),
        Err(AlignError::UnderDetermined { required: 3, .. })
    ));

    // Split CIF update accepts inlier and rejects gross outlier.
    let mut cif = SplitCifState::new([0.0; 6], 0.1, 0.05);
    let mut r_meas = [[0.0; 6]; 6];
    for (i, row) in r_meas.iter_mut().enumerate() {
        row[i] = 0.01;
    }
    assert!(cif
        .update([0.01, -0.01, 0.02, 0.0, 0.0, 0.0], &r_meas, 0.5, 16.0)
        .unwrap());
    assert!(!cif
        .update([5.0, 0.0, 0.0, 0.0, 0.0, 0.0], &r_meas, 0.5, 16.0)
        .unwrap());
    let _ = quat_from_mat3(&r_true);
}

#[test]
fn tgp1_roundtrip_and_adversarial_rejection() {
    let bundle = TagBundle {
        family: TagFamily::Tag36h11,
        bits_corrected: 2,
        image_width: 1920,
        image_height: 1080,
        timestamp_ns: 123_456_789,
        tag_size_mm: 150.0,
        sorted_by_id: true,
        detections: vec![Detection {
            id: 4,
            hamming: 0,
            decision_margin: 82.5,
            corners_px: [[10.0, 20.0], [110.0, 20.0], [110.0, 120.0], [10.0, 120.0]],
        }],
        poses: Some(vec![WirePose {
            pose: Se3 {
                t_m: [0.1, -0.2, 1.5],
                q_xyzw: [0.0, 0.0, 0.0, 1.0],
            },
            reproj_rmse_px: 0.12,
            pose_error_ratio: 12.4,
            ambiguous: false,
        }]),
        covariances: Some(vec![[0.01; 21]]),
        alignment: Some(AlignmentRecord {
            transform: Se3::default(),
            rms_mm: 1.8,
            inlier_count: 4,
            rank: 6,
            iterations: 3,
            huber_delta_mm: 20.0,
        }),
    };

    let wire = encode_tgp1(&bundle).unwrap();
    assert_eq!(wire[0..4], *b"TGP1");
    assert_eq!(
        wire[6] & (FLAG_HAS_POSES | FLAG_HAS_ALIGNMENT),
        FLAG_HAS_POSES | FLAG_HAS_ALIGNMENT
    );
    assert_eq!(wire.len(), TGP1_HEADER_SIZE + 40 + 36 + 84 + 40);
    let decoded = decode_tgp1(&wire).unwrap();
    assert_eq!(decoded, bundle);

    // Bad magic.
    let mut bad = wire.clone();
    bad[0] = b'X';
    assert_eq!(decode_tgp1(&bad), Err(TagError::InvalidMagic));

    // Corrupted header CRC.
    let mut bad = wire.clone();
    bad[8] ^= 0x01;
    assert_eq!(decode_tgp1(&bad), Err(TagError::ChecksumMismatch));

    // Corrupted payload CRC.
    let mut bad = wire.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xFF;
    assert_eq!(decode_tgp1(&bad), Err(TagError::ChecksumMismatch));

    // Truncated payload.
    assert_eq!(
        decode_tgp1(&wire[..wire.len() - 4]),
        Err(TagError::LengthMismatch)
    );

    // Nonzero reserved field with valid header CRC.
    let mut bad = wire.clone();
    bad[36] = 1;
    let hcrc = sub_tagpose_core::crc32c(&bad[0..44]);
    bad[44..48].copy_from_slice(&hcrc.to_le_bytes());
    assert_eq!(decode_tgp1(&bad), Err(TagError::NonZeroReserved));

    // Allocation bomb tag_count > 4096 with valid header CRC.
    let mut bad = wire.clone();
    bad[16..20].copy_from_slice(&9999u32.to_le_bytes());
    let hcrc = sub_tagpose_core::crc32c(&bad[0..44]);
    bad[44..48].copy_from_slice(&hcrc.to_le_bytes());
    assert_eq!(decode_tgp1(&bad), Err(TagError::LimitExceeded));

    // Non-finite tag_size_mm with valid header CRC.
    let mut bad = wire;
    bad[28..32].copy_from_slice(&f32::NAN.to_le_bytes());
    let hcrc = sub_tagpose_core::crc32c(&bad[0..44]);
    bad[44..48].copy_from_slice(&hcrc.to_le_bytes());
    assert_eq!(decode_tgp1(&bad), Err(TagError::MalformedPayload));
}
