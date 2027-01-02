//! `sub-tagpose` CLI: `detect`, `pose`, `align`, `verify`, `bench`.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use sub_tagpose_core::detector::render_tag36h11;
use sub_tagpose_core::linalg::{add3, mat3_mul_vec, so3_exp};
use sub_tagpose_core::{
    align_se3_huber, crc32c, decode_tgp1, encode_tgp1, simd_backend_name, solve_planar_pose,
    tag_object_corners, AlignConfig, CameraIntrinsics, DetectConfig, Detector, PoseCorrespondence,
    Se3, TagBundle, TagFamily, WirePose, MAX_PAYLOAD_BYTES, TGP1_HEADER_SIZE,
};

const MAX_PGM_INPUT_BYTES: usize = 64 * 1024 * 1024;

fn read_bounded(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let max_read = (limit as u64).saturating_add(1);
    fs::File::open(path)
        .and_then(|f| f.take(max_read).read_to_end(&mut bytes))
        .map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() > limit {
        return Err(format!("input too large (exceeds {limit} bytes)"));
    }
    Ok(bytes)
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let dest = Path::new(path);
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = dest
        .file_name()
        .ok_or_else(|| format!("invalid output path: {path}"))?;
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp_path = None;
    let mut file = None;
    for attempt in 0..16u32 {
        let mut tmp_name = OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(format!(".{pid}.{nanos}.{attempt}.tmp"));
        let candidate = parent.join(tmp_name);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                tmp_path = Some(candidate);
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file for {path}: {e}")),
        }
    }
    let tmp = tmp_path.ok_or_else(|| format!("could not create unique temp file for {path}"))?;
    let mut f = file.ok_or_else(|| format!("could not open temp file for {path}"))?;
    let io_res = f.write_all(bytes).and_then(|()| f.sync_all());
    drop(f);
    if let Err(e) = io_res.and_then(|()| fs::rename(&tmp, dest)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {path}: {e}"));
    }
    Ok(())
}

fn read_pgm_p5(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut idx = 0usize;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx < bytes.len() && bytes[idx] == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        let start = idx;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if start == idx {
            return Err("truncated PGM header".into());
        }
        tokens.push(std::str::from_utf8(&bytes[start..idx]).map_err(|_| "invalid PGM header")?);
    }
    if tokens[0] != "P5" {
        return Err("expected binary P5 PGM".into());
    }
    let w: u32 = tokens[1].parse().map_err(|_| "bad PGM width")?;
    let h: u32 = tokens[2].parse().map_err(|_| "bad PGM height")?;
    let maxval: u32 = tokens[3].parse().map_err(|_| "bad PGM maxval")?;
    if maxval != 255 {
        return Err("PGM maxval must be 255".into());
    }
    if idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    let need = (w as usize)
        .checked_mul(h as usize)
        .ok_or("PGM size overflow")?;
    if bytes.len() - idx < need {
        return Err("truncated PGM pixel data".into());
    }
    Ok((w, h, bytes[idx..idx + need].to_vec()))
}

fn cmd_detect(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut synthetic = false;
    let mut decimate = 2u8;
    let mut tag_size_mm = 150.0_f32;
    let mut fx: Option<f64> = None;
    let mut fy: Option<f64> = None;
    let mut cx: Option<f64> = None;
    let mut cy: Option<f64> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--output" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--synthetic" => synthetic = true,
            "--decimate" => {
                i += 1;
                decimate = args
                    .get(i)
                    .ok_or("missing --decimate value")?
                    .parse()
                    .map_err(|_| "bad --decimate")?;
            }
            "--tag-size-mm" => {
                i += 1;
                tag_size_mm = args
                    .get(i)
                    .ok_or("missing --tag-size-mm value")?
                    .parse()
                    .map_err(|_| "bad --tag-size-mm")?;
            }
            "--fx" => {
                i += 1;
                fx = Some(
                    args.get(i)
                        .ok_or("missing --fx value")?
                        .parse()
                        .map_err(|_| "bad --fx")?,
                );
            }
            "--fy" => {
                i += 1;
                fy = Some(
                    args.get(i)
                        .ok_or("missing --fy value")?
                        .parse()
                        .map_err(|_| "bad --fy")?,
                );
            }
            "--cx" => {
                i += 1;
                cx = Some(
                    args.get(i)
                        .ok_or("missing --cx value")?
                        .parse()
                        .map_err(|_| "bad --cx")?,
                );
            }
            "--cy" => {
                i += 1;
                cy = Some(
                    args.get(i)
                        .ok_or("missing --cy value")?
                        .parse()
                        .map_err(|_| "bad --cy")?,
                );
            }
            other => return Err(format!("unknown detect arg: {other}")),
        }
        i += 1;
    }

    let synthetic_frame = synthetic || input.is_none();
    let (w, h, gray) = match (synthetic, input) {
        (true, _) | (_, None) => {
            let (w, h) = (1920u32, 1080u32);
            let mut buf = vec![240u8; (w * h) as usize];
            render_tag36h11(&mut buf, w, h, 0, [(w - 337) / 2, (h - 337) / 2], 337, 0)
                .map_err(|e| e.to_string())?;
            (w, h, buf)
        }
        (false, Some(path)) => {
            let raw = read_bounded(&path, MAX_PGM_INPUT_BYTES)?;
            read_pgm_p5(&raw)?
        }
    };

    let mut det = Detector::new(DetectConfig {
        family: TagFamily::Tag36h11,
        bits_corrected: 2,
        decimate,
        min_contrast: 5,
    })
    .map_err(|e| e.to_string())?;
    let found = det.detect_gray(&gray, w, h).map_err(|e| e.to_string())?;

    println!("detected {} tag(s) in {w}x{h}", found.len());
    for t in &found {
        println!(
            "  id={} hamming={} margin={:.1} center=({:.2},{:.2})",
            t.id,
            t.hamming,
            t.decision_margin,
            t.center_px()[0],
            t.center_px()[1]
        );
    }

    if let Some(out_path) = output {
        let calib = match (fx, fy, cx, cy) {
            (Some(fx), Some(fy), Some(cx), Some(cy)) => Some(CameraIntrinsics {
                fx,
                fy,
                cx,
                cy,
                width: w,
                height: h,
            }),
            (None, None, None, None) if synthetic_frame => Some(CameraIntrinsics {
                // Documented synthetic camera for `--synthetic` frames only.
                fx: 1200.0,
                fy: 1200.0,
                cx: f64::from(w) * 0.5,
                cy: f64::from(h) * 0.5,
                width: w,
                height: h,
            }),
            (None, None, None, None) => None,
            _ => return Err("real-image pose export requires --fx --fy --cx --cy together".into()),
        };
        let poses = if let Some(intr) = calib {
            let mut poses = Vec::with_capacity(found.len());
            for d in &found {
                let p = solve_planar_pose(&d.corners_px, f64::from(tag_size_mm) * 1e-3, &intr)
                    .map_err(|e| e.to_string())?;
                poses.push(WirePose {
                    pose: p.pose,
                    reproj_rmse_px: p.reproj_rmse_px,
                    pose_error_ratio: p.pose_error_ratio,
                    ambiguous: p.ambiguous,
                });
            }
            Some(poses)
        } else {
            println!("no camera calibration supplied; writing detections without poses");
            None
        };
        let bundle = TagBundle {
            family: TagFamily::Tag36h11,
            bits_corrected: 2,
            image_width: w,
            image_height: h,
            timestamp_ns: 0,
            tag_size_mm,
            sorted_by_id: true,
            detections: found,
            poses,
            covariances: None,
            alignment: None,
        };
        let bytes = encode_tgp1(&bundle).map_err(|e| e.to_string())?;
        write_atomic(&out_path, &bytes)?;
        println!("wrote {} bytes to {out_path}", bytes.len());
    }
    Ok(())
}

fn cmd_pose() -> Result<(), String> {
    let intr = CameraIntrinsics {
        fx: 1200.0,
        fy: 1200.0,
        cx: 960.0,
        cy: 540.0,
        width: 1920,
        height: 1080,
    };
    let obj = tag_object_corners(0.15);
    let r = so3_exp([0.2, -0.3, 0.15]);
    let t = [0.1, -0.05, 1.8];
    let mut corners = [[0.0_f32; 2]; 4];
    for (i, &p) in obj.iter().enumerate() {
        let pc = add3(mat3_mul_vec(&r, p), t);
        corners[i] = [
            (intr.fx * pc[0] / pc[2] + intr.cx) as f32,
            (intr.fy * pc[1] / pc[2] + intr.cy) as f32,
        ];
    }
    let est = solve_planar_pose(&corners, 0.15, &intr).map_err(|e| e.to_string())?;
    println!(
        "pose t=({:.4},{:.4},{:.4}) m q=({:.4},{:.4},{:.4},{:.4}) rmse={:.4} px ratio={:.2}",
        est.pose.t_m[0],
        est.pose.t_m[1],
        est.pose.t_m[2],
        est.pose.q_xyzw[0],
        est.pose.q_xyzw[1],
        est.pose.q_xyzw[2],
        est.pose.q_xyzw[3],
        est.reproj_rmse_px,
        est.pose_error_ratio
    );
    Ok(())
}

fn cmd_align() -> Result<(), String> {
    let r = so3_exp([0.04, -0.08, 0.2]);
    let t = [0.3, -0.15, 0.5];
    let pts = [
        [0.0_f64, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.2],
        [-0.4, 0.7, 0.5],
    ];
    let mut corrs: Vec<PoseCorrespondence> = pts
        .iter()
        .map(|&p| {
            let d = add3(mat3_mul_vec(&r, p), t);
            PoseCorrespondence {
                src_m: [p[0] as f32, p[1] as f32, p[2] as f32],
                dst_m: [d[0] as f32, d[1] as f32, d[2] as f32],
                weight: 1.0,
            }
        })
        .collect();
    corrs[5].dst_m[0] += 0.5;
    let fit = align_se3_huber(&corrs, &Se3::default(), &AlignConfig::default())
        .map_err(|e| e.to_string())?;
    println!(
        "align rank={} inliers={} outliers={} rms={:.2} mm t=({:.4},{:.4},{:.4}) m",
        fit.rank,
        fit.inlier_count,
        fit.outliers.len(),
        fit.rms_mm,
        fit.transform.t_m[0],
        fit.transform.t_m[1],
        fit.transform.t_m[2]
    );
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: sub-tagpose verify <file.tgp1>")?;
    let bytes = read_bounded(path, TGP1_HEADER_SIZE + MAX_PAYLOAD_BYTES)?;
    let bundle = decode_tgp1(&bytes).map_err(|e| e.to_string())?;
    println!(
        "valid TGP1: {}x{} tags={} poses={} cov={} align={}",
        bundle.image_width,
        bundle.image_height,
        bundle.detections.len(),
        bundle.poses.is_some(),
        bundle.covariances.is_some(),
        bundle.alignment.is_some()
    );
    Ok(())
}

fn time_detect(
    det: &mut Detector,
    buf: &[u8],
    w: u32,
    h: u32,
    frames: u32,
) -> Result<(f64, usize), String> {
    let t0 = Instant::now();
    let mut total_tags = 0usize;
    for _ in 0..frames {
        let found = det.detect_gray(buf, w, h).map_err(|e| e.to_string())?;
        total_tags += found.len();
    }
    Ok((
        t0.elapsed().as_secs_f64() * 1e3 / f64::from(frames),
        total_tags,
    ))
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a != "--json") {
        return Err("usage: sub-tagpose bench [--json]".into());
    }

    let (w, h) = (1920u32, 1080u32);
    let mut buf = vec![240u8; (w * h) as usize];
    render_tag36h11(&mut buf, w, h, 0, [(w - 337) / 2, (h - 337) / 2], 337, 0)
        .map_err(|e| e.to_string())?;
    let mut det = Detector::new(DetectConfig::default()).map_err(|e| e.to_string())?;
    let (dt, total_tags) = time_detect(&mut det, &buf, w, h, 10)?;
    if !json {
        println!(
            "bench detect 1920x1080 (decimate=2, 337px): {dt:.2} ms/frame (tags={total_tags})"
        );
    }

    let intr = CameraIntrinsics {
        fx: 1200.0,
        fy: 1200.0,
        cx: 960.0,
        cy: 540.0,
        width: w,
        height: h,
    };
    let obj = tag_object_corners(0.15);
    let r = so3_exp([0.15, -0.25, 0.35]);
    let t = [0.2, -0.1, 1.9];
    let mut corners = [[0.0_f32; 2]; 4];
    for (i, &p) in obj.iter().enumerate() {
        let pc = add3(mat3_mul_vec(&r, p), t);
        corners[i] = [
            (intr.fx * pc[0] / pc[2] + intr.cx) as f32,
            (intr.fy * pc[1] / pc[2] + intr.cy) as f32,
        ];
    }
    let iters = 1_000u32;
    let t1 = Instant::now();
    let mut rmse_acc = 0.0_f64;
    for _ in 0..iters {
        let est = solve_planar_pose(&corners, 0.15, &intr).map_err(|e| e.to_string())?;
        rmse_acc += f64::from(est.reproj_rmse_px);
    }
    let dt_pnp = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
    let mean_rmse = rmse_acc / f64::from(iters);
    if !json {
        println!("bench PnP-ProCay78: {dt_pnp:.2} us/tag (mean_rmse={mean_rmse:.4} px)");
    }

    // Extra cases: CRC, multi-tag, decimate=1, 4K, alignment.
    let crc_buf: Vec<u8> = (0..1_048_576).map(|i| (i * 73) as u8).collect();
    let tcrc = Instant::now();
    let mut crc_acc = 0u32;
    for _ in 0..8 {
        crc_acc ^= crc32c(&crc_buf);
    }
    let dt_crc = tcrc.elapsed().as_secs_f64() * 1e3 / 8.0;
    if !json {
        println!("bench crc32c 1MiB: {dt_crc:.2} ms (crc={crc_acc:#010x})");
    }

    let mut multi = vec![240u8; (w * h) as usize];
    render_tag36h11(&mut multi, w, h, 3, [120, 120], 180, 0).map_err(|e| e.to_string())?;
    render_tag36h11(&mut multi, w, h, 7, [900, 400], 220, 2).map_err(|e| e.to_string())?;
    render_tag36h11(&mut multi, w, h, 11, [1500, 700], 160, 1).map_err(|e| e.to_string())?;
    let (dt_multi, tags_multi) = time_detect(&mut det, &multi, w, h, 8)?;
    if !json {
        println!("bench detect 1920x1080 multi-tag: {dt_multi:.2} ms/frame (tags={tags_multi})");
    }

    let mut det1 = Detector::new(DetectConfig {
        decimate: 1,
        ..DetectConfig::default()
    })
    .map_err(|e| e.to_string())?;
    let (dt_d1, tags_d1) = time_detect(&mut det1, &buf, w, h, 6)?;
    if !json {
        println!(
            "bench detect 1920x1080 (decimate=1, 337px): {dt_d1:.2} ms/frame (tags={tags_d1})"
        );
    }

    let (w4, h4) = (3840u32, 2160u32);
    let mut buf4 = vec![240u8; (w4 * h4) as usize];
    render_tag36h11(
        &mut buf4,
        w4,
        h4,
        0,
        [(w4 - 337) / 2, (h4 - 337) / 2],
        337,
        0,
    )
    .map_err(|e| e.to_string())?;
    let mut det4 = Detector::new(DetectConfig::default()).map_err(|e| e.to_string())?;
    let (dt_4k, tags_4k) = time_detect(&mut det4, &buf4, w4, h4, 4)?;
    if !json {
        println!(
            "bench detect 3840x2160 (decimate=2, 337px): {dt_4k:.2} ms/frame (tags={tags_4k})"
        );
    }

    let pts = [
        [0.0_f64, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.2],
        [-0.4, 0.7, 0.5],
    ];
    let r_al = so3_exp([0.04, -0.08, 0.2]);
    let t_al = [0.3, -0.15, 0.5];
    let corrs: Vec<PoseCorrespondence> = pts
        .iter()
        .map(|&p| {
            let d = add3(mat3_mul_vec(&r_al, p), t_al);
            PoseCorrespondence {
                src_m: [p[0] as f32, p[1] as f32, p[2] as f32],
                dst_m: [d[0] as f32, d[1] as f32, d[2] as f32],
                weight: 1.0,
            }
        })
        .collect();
    let tal = Instant::now();
    let mut align_ok = 0u32;
    for _ in 0..200 {
        if align_se3_huber(&corrs, &Se3::default(), &AlignConfig::default()).is_ok() {
            align_ok += 1;
        }
    }
    let dt_align = tal.elapsed().as_secs_f64() * 1e6 / 200.0;
    if !json {
        println!("bench align_se3_huber: {dt_align:.2} us/solve (ok={align_ok})");
    }

    if json {
        println!(
            "{{\"backend\":\"{}\",\"detect_1080_dec2_ms\":{dt:.4},\"detect_1080_tags\":{total_tags},\"pnp_us\":{dt_pnp:.4},\"pnp_rmse\":{mean_rmse:.6},\"crc32c_1mib_ms\":{dt_crc:.4},\"detect_multi_ms\":{dt_multi:.4},\"detect_1080_dec1_ms\":{dt_d1:.4},\"detect_4k_ms\":{dt_4k:.4},\"align_us\":{dt_align:.4}}}",
            simd_backend_name()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("detect") => cmd_detect(&args[1..]),
        Some("pose") => cmd_pose(),
        Some("align") => cmd_align(),
        Some("verify") => cmd_verify(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        _ => {
            eprintln!("usage: sub-tagpose <detect|pose|align|verify|bench> [options]");
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
