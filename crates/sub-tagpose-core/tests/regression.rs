use sub_tagpose_core::detector::render_tag36h11;
use sub_tagpose_core::linalg::{mat3_mul, mat3_transpose, norm3, so3_exp, so3_log};
use sub_tagpose_core::{
    align_se2_huber, align_se3_huber, crc32c, decode_tgp1, encode_tgp1, sample_lie_flow_pnp,
    AlignConfig, AlignError, CameraIntrinsics, Detection, LieFlowConfig, PlanarCorrespondence,
    PoseCorrespondence, Se2, Se3, SplitCifState, TagBundle, TagError, TagFamily, WirePose,
    MAX_IMAGE_DIM, MAX_LIE_PARTICLES, MAX_LIE_STEPS,
};

fn rewrite_payload_crc(buf: &mut [u8]) {
    let payload_crc = crc32c(&buf[48..]);
    buf[40..44].copy_from_slice(&payload_crc.to_le_bytes());
    let header_crc = crc32c(&buf[0..44]);
    buf[44..48].copy_from_slice(&header_crc.to_le_bytes());
}

fn se3_points() -> Vec<PoseCorrespondence> {
    let pts = [
        [0.0_f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.5],
        [-0.4, 0.7, 0.3],
    ];
    pts.iter()
        .map(|&p| PoseCorrespondence {
            src_m: p,
            dst_m: [p[0] + 1.0, p[1], p[2]],
            weight: 1.0,
        })
        .collect()
}

#[test]
fn se3_prior_rhs_pulls_toward_rough() {
    let corrs = se3_points();
    let weak = AlignConfig::default();
    let tight = AlignConfig {
        prior_sigma_m: 0.01,
        prior_sigma_rad: 0.01,
        ..AlignConfig::default()
    };
    let weak_fit = align_se3_huber(&corrs, &Se3::default(), &weak).unwrap();
    let tight_fit = align_se3_huber(&corrs, &Se3::default(), &tight).unwrap();
    assert!(
        weak_fit.transform.t_m[0] > 0.8,
        "weak prior should follow the data, got {}",
        weak_fit.transform.t_m[0]
    );
    assert!(
        tight_fit.transform.t_m[0].abs() < 0.2,
        "tight prior must restore toward rough, got {}",
        tight_fit.transform.t_m[0]
    );
}

#[test]
fn zero_weight_constraints_do_not_count_toward_rank() {
    let zeros: Vec<PoseCorrespondence> = (0..3)
        .map(|i| PoseCorrespondence {
            src_m: [i as f32, 0.0, 0.0],
            dst_m: [i as f32, 0.0, 0.0],
            weight: 0.0,
        })
        .collect();
    assert!(matches!(
        align_se3_huber(&zeros, &Se3::default(), &AlignConfig::default()),
        Err(AlignError::NoSamples | AlignError::UnderDetermined { .. })
    ));

    let se2 = [
        PlanarCorrespondence::Point {
            world_m: [0.0, 0.0],
            plan_m: [0.0, 0.0],
            weight: 0.0,
        },
        PlanarCorrespondence::Point {
            world_m: [1.0, 0.0],
            plan_m: [1.0, 0.0],
            weight: 0.0,
        },
        PlanarCorrespondence::Line {
            world_m: [0.0, 1.0],
            anchor_m: [0.0, 0.0],
            normal: [1.0, 0.0],
            weight: 0.0,
        },
    ];
    assert!(matches!(
        align_se2_huber(&se2, &Se2::default(), &AlignConfig::default()),
        Err(AlignError::NoSamples | AlignError::UnderDetermined { .. })
    ));
}

#[test]
fn alignment_rejects_nan_and_negative_weights() {
    let mut corrs = se3_points();
    corrs[0].weight = f32::NAN;
    assert_eq!(
        align_se3_huber(&corrs, &Se3::default(), &AlignConfig::default()),
        Err(AlignError::InvalidSample)
    );
    corrs[0].weight = -1.0;
    assert_eq!(
        align_se3_huber(&corrs, &Se3::default(), &AlignConfig::default()),
        Err(AlignError::InvalidSample)
    );
    corrs[0].weight = 1.0;
    corrs[0].src_m[0] = f32::NAN;
    assert_eq!(
        align_se3_huber(&corrs, &Se3::default(), &AlignConfig::default()),
        Err(AlignError::InvalidSample)
    );

    let mut se2 = [PlanarCorrespondence::Point {
        world_m: [0.0, 0.0],
        plan_m: [0.0, 0.0],
        weight: f32::NAN,
    }];
    assert_eq!(
        align_se2_huber(&se2, &Se2::default(), &AlignConfig::default()),
        Err(AlignError::InvalidSample)
    );
    se2[0] = PlanarCorrespondence::Point {
        world_m: [0.0, 0.0],
        plan_m: [0.0, 0.0],
        weight: -0.5,
    };
    assert_eq!(
        align_se2_huber(&se2, &Se2::default(), &AlignConfig::default()),
        Err(AlignError::InvalidSample)
    );
}

#[test]
fn so3_log_near_pi_preserves_yz_signs_when_x_vanishes() {
    let axis = {
        let s = core::f64::consts::FRAC_1_SQRT_2;
        [0.0, s, -s]
    };
    let w = [
        axis[0] * core::f64::consts::PI,
        axis[1] * core::f64::consts::PI,
        axis[2] * core::f64::consts::PI,
    ];
    let r = so3_exp(w);
    let logged = so3_log(&r);
    let r2 = so3_exp(logged);
    let err = mat3_mul(&mat3_transpose(&r), &r2);
    let ang = norm3(so3_log(&err));
    assert!(ang < 1e-6, "exp(log(R)) drifted by {ang} rad");
    // Relative YZ signs must match the source axis (Y positive, Z negative).
    assert!(logged[1] * logged[2] < 0.0, "YZ signs flipped: {logged:?}");
    assert!(logged[1] > 0.0 && logged[2] < 0.0, "axis {logged:?}");
}

fn assert_so3_log_near_pi(axis: [f64; 3]) {
    let theta = core::f64::consts::PI - 5e-5;
    let w = [axis[0] * theta, axis[1] * theta, axis[2] * theta];
    let r = so3_exp(w);
    let logged = so3_log(&r);
    for i in 0..3 {
        assert!(
            (logged[i] - w[i]).abs() < 1e-6,
            "axis {axis:?} recovered {logged:?}, expected {w:?}"
        );
    }
}

#[test]
fn so3_log_near_pi_recovers_signed_axes() {
    let s = core::f64::consts::FRAC_1_SQRT_2;
    for axis in [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, s, -s],
        [-1.0, 0.0, 0.0],
    ] {
        assert_so3_log_near_pi(axis);
    }
}

#[test]
fn lie_flow_rejects_unbounded_and_nonfinite_config() {
    let intr = CameraIntrinsics {
        fx: 1200.0,
        fy: 1200.0,
        cx: 960.0,
        cy: 540.0,
        width: 1920,
        height: 1080,
    };
    let corners = [
        [900.0, 480.0],
        [1020.0, 480.0],
        [1020.0, 600.0],
        [900.0, 600.0],
    ];
    let cfg = LieFlowConfig {
        particle_count: MAX_LIE_PARTICLES + 1,
        ..LieFlowConfig::default()
    };
    assert_eq!(
        sample_lie_flow_pnp(&corners, 0.15, &intr, &cfg),
        Err(TagError::InvalidLieFlow)
    );
    let cfg = LieFlowConfig {
        steps: MAX_LIE_STEPS + 1,
        ..LieFlowConfig::default()
    };
    assert_eq!(
        sample_lie_flow_pnp(&corners, 0.15, &intr, &cfg),
        Err(TagError::InvalidLieFlow)
    );
    let cfg = LieFlowConfig {
        step_size: f64::NAN,
        ..LieFlowConfig::default()
    };
    assert_eq!(
        sample_lie_flow_pnp(&corners, 0.15, &intr, &cfg),
        Err(TagError::InvalidLieFlow)
    );
    let cfg = LieFlowConfig {
        particle_count: usize::MAX,
        ..LieFlowConfig::default()
    };
    assert_eq!(
        sample_lie_flow_pnp(&corners, 0.15, &intr, &cfg),
        Err(TagError::InvalidLieFlow)
    );
}

#[test]
fn split_cif_does_not_invent_independence_on_repeat() {
    let mut cif = SplitCifState::new([0.0; 6], 1.0, 1.0);
    // Force a fully correlated unit covariance.
    cif.cov_corr = [[0.0; 6]; 6];
    cif.cov_indep = [[0.0; 6]; 6];
    for (i, row) in cif.cov_corr.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut r_meas = [[0.0; 6]; 6];
    for (i, row) in r_meas.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    assert!(cif.update([0.0; 6], &r_meas, 0.5, 100.0).unwrap());
    let p1 = cif.cov_corr[0][0] + cif.cov_indep[0][0];
    assert!(cif.update([0.0; 6], &r_meas, 0.5, 100.0).unwrap());
    let p2 = cif.cov_corr[0][0] + cif.cov_indep[0][0];
    // A fabricated 50/50 split drops the second fully correlated update to 6/7.
    assert!(
        (p2 - 6.0 / 7.0).abs() > 0.02,
        "covariance collapsed as if independence was invented: p2={p2}"
    );
    assert!(
        cif.cov_indep[0][0].abs() < 1e-9,
        "independent component invented: {}",
        cif.cov_indep[0][0]
    );
    let _ = p1;
}

#[test]
fn render_tag36h11_rejects_overflow_and_bad_dims() {
    let mut tiny = [0u8; 4];
    assert_eq!(
        render_tag36h11(&mut tiny, 0, 2, 0, [0, 0], 8, 0),
        Err(TagError::InvalidDimensions)
    );
    assert_eq!(
        render_tag36h11(&mut tiny, MAX_IMAGE_DIM + 1, 1, 0, [0, 0], 8, 0),
        Err(TagError::InvalidDimensions)
    );
    assert_eq!(render_tag36h11(&mut tiny, 2, 2, 0, [0, 0], 8, 0), Ok(()));
    assert_eq!(
        render_tag36h11(&mut tiny, 3, 3, 0, [0, 0], 8, 0),
        Err(TagError::BufferLengthMismatch)
    );
}

#[test]
fn wire_rejects_bad_ids_hamming_flags_and_quaternions() {
    let bundle = TagBundle {
        family: TagFamily::Tag36h11,
        bits_corrected: 2,
        image_width: 64,
        image_height: 64,
        timestamp_ns: 0,
        tag_size_mm: 150.0,
        sorted_by_id: true,
        detections: vec![Detection {
            id: 4,
            hamming: 0,
            decision_margin: 10.0,
            corners_px: [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]],
        }],
        poses: Some(vec![WirePose {
            pose: Se3::default(),
            reproj_rmse_px: 0.1,
            pose_error_ratio: 10.0,
            ambiguous: false,
        }]),
        covariances: None,
        alignment: None,
    };
    let wire = encode_tgp1(&bundle).unwrap();
    assert_eq!(decode_tgp1(&wire).unwrap(), bundle);

    let mut bad_id = bundle.clone();
    bad_id.detections[0].id = 600;
    assert_eq!(encode_tgp1(&bad_id), Err(TagError::MalformedPayload));

    let mut bad_h = bundle.clone();
    bad_h.detections[0].hamming = 3;
    assert_eq!(encode_tgp1(&bad_h), Err(TagError::MalformedPayload));

    let mut bad_q = bundle.clone();
    bad_q.poses.as_mut().unwrap()[0].pose.q_xyzw = [0.0, 0.0, 0.0, 2.0];
    assert_eq!(encode_tgp1(&bad_q), Err(TagError::MalformedPayload));

    // Decode path: corrupt ID in an otherwise valid payload and refresh CRCs.
    let mut tampered = wire.clone();
    tampered[48..50].copy_from_slice(&600u16.to_le_bytes());
    rewrite_payload_crc(&mut tampered);
    assert_eq!(decode_tgp1(&tampered), Err(TagError::MalformedPayload));

    let mut tampered = wire.clone();
    tampered[50] = 9; // hamming
    rewrite_payload_crc(&mut tampered);
    assert_eq!(decode_tgp1(&tampered), Err(TagError::MalformedPayload));

    let mut tampered = wire.clone();
    tampered[51] = 0; // clear HAS_POSE while bundle still has poses
    rewrite_payload_crc(&mut tampered);
    assert_eq!(decode_tgp1(&tampered), Err(TagError::MalformedPayload));

    let mut tampered = wire;
    // Pose quaternion starts after the 40-byte detection record: t(12) then q.
    let q_off = 48 + 40 + 12;
    tampered[q_off..q_off + 4].copy_from_slice(&0.0f32.to_le_bytes());
    tampered[q_off + 4..q_off + 8].copy_from_slice(&0.0f32.to_le_bytes());
    tampered[q_off + 8..q_off + 12].copy_from_slice(&0.0f32.to_le_bytes());
    tampered[q_off + 12..q_off + 16].copy_from_slice(&2.0f32.to_le_bytes());
    rewrite_payload_crc(&mut tampered);
    assert_eq!(decode_tgp1(&tampered), Err(TagError::MalformedPayload));
}

#[test]
fn detect_accepts_4k_decimate1_label_budget() {
    // 4096×2160 exceeds the old 8,388,608 label cap at decimate=1.
    let w = 64u32;
    let h = 64u32;
    let mut canvas = vec![240u8; (w * h) as usize];
    render_tag36h11(&mut canvas, w, h, 1, [8, 8], 40, 0).unwrap();
    let mut det = sub_tagpose_core::Detector::new(sub_tagpose_core::DetectConfig {
        family: TagFamily::Tag36h11,
        bits_corrected: 2,
        decimate: 1,
        min_contrast: 5,
    })
    .unwrap();
    let found = det.detect_gray(&canvas, w, h).unwrap();
    assert_eq!(found.len(), 1);
    const {
        assert!(sub_tagpose_core::detector::MAX_LABELS >= 4096 * 2160);
    }
}
