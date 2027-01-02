//! Pure-safe-Rust (`#![forbid(unsafe_code)]`) AprilTag `tag36h11` detector.
//!
//! Pipeline:
//! 1. Optional 2x2 decimation for quad search (corners and codewords always use full resolution).
//! 2. `4x4`-cell adaptive thresholding with `3x3` tile min/max smoothing.
//! 3. Bounded union-find connected components and deterministic sorted boundary-edge grouping.
//! 4. Circular-moment line fitting with scale-adaptive peak smoothing (handles 24 px..600 px
//!    upright and oblique quads at 1920x1080, including the 337 px upright regression case).
//! 5. Full-resolution normal-gradient sub-pixel edge refinement, Hartley DLT homography,
//!    bilinear black/white threshold models, and `tag36h11` Hamming decoding.

use alloc::vec::Vec;
use libm::{atan2, fabs, sqrt};

use crate::error::TagError;
use crate::linalg::{cross3, project_homography, solve_homography_4pt, solve_linear, Mat3};
use crate::tag36h11_codes::{
    TAG36H11_BITS, TAG36H11_BIT_X, TAG36H11_BIT_Y, TAG36H11_CODES, TAG36H11_COUNT,
    TAG36H11_WIDTH_AT_BORDER,
};
use crate::types::{DetectConfig, Detection, TagFamily};

/// Maximum supported image dimension in pixels per axis.
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Hard bound on connected-component label slots.
/// Covers every frame that `MAX_IMAGE_DIM` admits, including 4096×2160 at `decimate=1`.
pub const MAX_LABELS: usize = (MAX_IMAGE_DIM as usize) * (MAX_IMAGE_DIM as usize);
/// Maximum allowed Hamming bit corrections.
pub const MAX_BITS_CORRECTED: u8 = 3;

/// Reusable `tag36h11` detector holding scratch buffers to minimize per-frame allocations.
pub struct Detector {
    cfg: DetectConfig,
    decim_buf: Vec<u8>,
    thresh_buf: Vec<u8>,
    tile_min: Vec<u8>,
    tile_max: Vec<u8>,
    tile_min_s: Vec<u8>,
    tile_max_s: Vec<u8>,
    uf_parent: Vec<u32>,
    uf_rank: Vec<u8>,
    edges: Vec<EdgeRecord>,
    run_ends: Vec<usize>,
    prev_runs: Vec<Run>,
    runs: Vec<Run>,
    quad_pts: Vec<[f64; 2]>,
    quad_ordered: Vec<(f64, f64, [f64; 2])>,
    quad_pref: Vec<Moment>,
    quad_err: Vec<f64>,
    quad_err_s: Vec<f64>,
    quad_peaks: Vec<(usize, f64)>,
    quad_filtered: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Run {
    start: usize,
    end: usize,
    label: u32,
    color: u8,
}

impl Run {
    fn edge(self, other: Self, x2: usize, y2: usize) -> EdgeRecord {
        let (dark, light) = if self.color == 0 {
            (self.label, other.label)
        } else {
            (other.label, self.label)
        };
        EdgeRecord {
            key: (u64::from(dark) << 32) | u64::from(light),
            x2: x2 as u16,
            y2: y2 as u16,
        }
    }
}

#[derive(Clone, Copy)]
struct EdgeRecord {
    key: u64,
    x2: u16,
    y2: u16,
}

impl Detector {
    /// Create a detector for the configured family and parameters.
    pub fn new(cfg: DetectConfig) -> Result<Self, TagError> {
        if cfg.family != TagFamily::Tag36h11 {
            return Err(TagError::UnsupportedFamily(cfg.family as u8));
        }
        if cfg.bits_corrected > MAX_BITS_CORRECTED {
            return Err(TagError::InvalidBitsCorrected(cfg.bits_corrected));
        }
        if cfg.decimate != 1 && cfg.decimate != 2 {
            return Err(TagError::InvalidDecimate(cfg.decimate));
        }
        Ok(Self {
            cfg,
            decim_buf: Vec::new(),
            thresh_buf: Vec::new(),
            tile_min: Vec::new(),
            tile_max: Vec::new(),
            tile_min_s: Vec::new(),
            tile_max_s: Vec::new(),
            uf_parent: Vec::new(),
            uf_rank: Vec::new(),
            edges: Vec::new(),
            run_ends: Vec::new(),
            prev_runs: Vec::new(),
            runs: Vec::new(),
            quad_pts: Vec::new(),
            quad_ordered: Vec::new(),
            quad_pref: Vec::new(),
            quad_err: Vec::new(),
            quad_err_s: Vec::new(),
            quad_peaks: Vec::new(),
            quad_filtered: Vec::new(),
        })
    }

    /// Return detector configuration.
    pub fn config(&self) -> DetectConfig {
        self.cfg
    }

    /// Detect `tag36h11` markers in a packed row-major 8-bit greyscale image.
    pub fn detect_gray(
        &mut self,
        gray: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<Detection>, TagError> {
        if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
            return Err(TagError::InvalidDimensions);
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or(TagError::InvalidDimensions)?;
        if gray.len() != expected {
            return Err(TagError::BufferLengthMismatch);
        }
        if width < 10 || height < 10 {
            return Ok(Vec::new());
        }

        let use_decim = self.cfg.decimate == 2 && width >= 40 && height >= 40;
        let (qw, qh, scale) = if use_decim {
            let dw = (width / 2) as usize;
            let dh = (height / 2) as usize;
            self.decim_buf.resize(dw * dh, 0);
            crate::simd::decimate_2x2(gray, width as usize, height as usize, &mut self.decim_buf);
            (dw, dh, 2.0_f64)
        } else {
            (width as usize, height as usize, 1.0_f64)
        };

        let n_pix = qw.checked_mul(qh).ok_or(TagError::InvalidDimensions)?;
        if n_pix > MAX_LABELS {
            return Err(TagError::LabelOverflow);
        }

        let q_gray = if use_decim { None } else { Some(gray) };
        self.adaptive_threshold(q_gray, qw, qh);
        self.build_components_and_edges(qw, qh);

        let mut detections = Vec::new();
        self.edges.sort_unstable_by_key(|e| e.key);

        let mut start = 0;
        while start < self.edges.len() {
            let key = self.edges[start].key;
            let mut end = start + 1;
            while end < self.edges.len() && self.edges[end].key == key {
                end += 1;
            }
            let count = end - start;
            if count >= 20 {
                let mut min_x = u16::MAX;
                let mut max_x = 0u16;
                let mut min_y = u16::MAX;
                let mut max_y = 0u16;
                for e in &self.edges[start..end] {
                    min_x = min_x.min(e.x2);
                    max_x = max_x.max(e.x2);
                    min_y = min_y.min(e.y2);
                    max_y = max_y.max(e.y2);
                }
                let bw = f64::from(max_x - min_x) * 0.5 * scale;
                let bh = f64::from(max_y - min_y) * 0.5 * scale;
                if bw >= 7.0 && bh >= 7.0 {
                    self.quad_pts.clear();
                    self.quad_pts.reserve(count);
                    for e in &self.edges[start..end] {
                        self.quad_pts
                            .push([f64::from(e.x2) * 0.5 * scale, f64::from(e.y2) * 0.5 * scale]);
                    }
                    if let Some(mut corners) = fit_quad(
                        &self.quad_pts,
                        &mut self.quad_ordered,
                        &mut self.quad_pref,
                        &mut self.quad_err,
                        &mut self.quad_err_s,
                        &mut self.quad_peaks,
                        &mut self.quad_filtered,
                    ) {
                        corners = ensure_clockwise(corners);
                        if let Some(refined) =
                            refine_corners_fullres(gray, width as usize, height as usize, corners)
                        {
                            let refined = ensure_clockwise(refined);
                            if let Some(det) = decode_quad(
                                gray,
                                width as usize,
                                height as usize,
                                refined,
                                self.cfg.bits_corrected,
                                self.cfg.min_contrast,
                            ) {
                                push_dedup(&mut detections, det);
                            }
                        } else if let Some(det) = decode_quad(
                            gray,
                            width as usize,
                            height as usize,
                            corners,
                            self.cfg.bits_corrected,
                            self.cfg.min_contrast,
                        ) {
                            push_dedup(&mut detections, det);
                        }
                    }
                }
            }
            start = end;
        }

        // Deterministic output ordering (id ascending, then top-left pixel coordinates).
        detections.sort_unstable_by(|a, b| {
            a.id.cmp(&b.id)
                .then_with(|| a.corners_px[0][1].total_cmp(&b.corners_px[0][1]))
                .then_with(|| a.corners_px[0][0].total_cmp(&b.corners_px[0][0]))
        });
        Ok(detections)
    }

    fn adaptive_threshold(&mut self, img_opt: Option<&[u8]>, w: usize, h: usize) {
        let img = img_opt.unwrap_or(&self.decim_buf);
        let tw = w / 4;
        let th = h / 4;
        self.thresh_buf.resize(w * h, 127);
        if tw == 0 || th == 0 {
            return;
        }
        let tiles = tw * th;
        self.tile_min.resize(tiles, 255);
        self.tile_max.resize(tiles, 0);
        crate::simd::tile_minmax(img, w, tw, th, &mut self.tile_min, &mut self.tile_max);
        self.tile_min_s.resize(tiles, 255);
        self.tile_max_s.resize(tiles, 0);
        // Contiguous spans let LLVM vectorize the 3x3 reduction. At borders
        // repeated neighbours do not affect either extremum.
        for ty in 0..th {
            let at = ty * tw;
            let lo = &mut self.tile_min_s[at..at + tw];
            let hi = &mut self.tile_max_s[at..at + tw];
            lo.copy_from_slice(&self.tile_min[at..at + tw]);
            hi.copy_from_slice(&self.tile_max[at..at + tw]);
            for ny in ty.saturating_sub(1)..=(ty + 1).min(th - 1) {
                let src_lo = &self.tile_min[ny * tw..(ny + 1) * tw];
                let src_hi = &self.tile_max[ny * tw..(ny + 1) * tw];
                for x in 1..tw - 1 {
                    lo[x] = lo[x].min(src_lo[x - 1].min(src_lo[x]).min(src_lo[x + 1]));
                    hi[x] = hi[x].max(src_hi[x - 1].max(src_hi[x]).max(src_hi[x + 1]));
                }
                for x in [0, tw - 1] {
                    let other = if x == 0 { 1.min(tw - 1) } else { x - 1 };
                    lo[x] = lo[x].min(src_lo[x]).min(src_lo[other]);
                    hi[x] = hi[x].max(src_hi[x]).max(src_hi[other]);
                }
            }
        }

        crate::simd::threshold_mask(
            img,
            w,
            h,
            tw,
            th,
            &self.tile_min_s,
            &self.tile_max_s,
            self.cfg.min_contrast,
            &mut self.thresh_buf,
        );
    }

    fn build_components_and_edges(&mut self, w: usize, h: usize) {
        self.uf_parent.clear();
        self.uf_rank.clear();
        self.edges.clear();
        self.prev_runs.clear();
        for y in 0..h {
            let row = &self.thresh_buf[y * w..(y + 1) * w];
            crate::simd::run_ends(row, &mut self.run_ends);
            self.runs.clear();
            let mut first = 0;
            let mut start = 0;
            for &end in &self.run_ends {
                let color = row[start];
                let left = start;
                start = end;
                if color == 127 {
                    continue;
                }
                // At most one label per pixel, bounded by MAX_LABELS.
                let label = self.uf_parent.len() as u32;
                self.uf_parent.push(label);
                self.uf_rank.push(0);
                let run = Run {
                    start: left,
                    end,
                    label,
                    color,
                };
                if let Some(&prev) = self.runs.last() {
                    if prev.end == left {
                        self.edges.push(run.edge(prev, 2 * left, 2 * y + 1));
                    }
                }
                // Only overlapping runs are 4-connected. Record each boundary
                // once, at its exact midpoint in half-pixel units.
                while first < self.prev_runs.len() && self.prev_runs[first].end <= left {
                    first += 1;
                }
                for &above in &self.prev_runs[first..] {
                    if above.start >= end {
                        break;
                    }
                    if above.color == color {
                        uf_union(&mut self.uf_parent, &mut self.uf_rank, label, above.label);
                    } else {
                        for x in left.max(above.start)..end.min(above.end) {
                            self.edges.push(run.edge(above, 2 * x + 1, 2 * y));
                        }
                    }
                }
                self.runs.push(run);
            }
            core::mem::swap(&mut self.prev_runs, &mut self.runs);
        }
        // Later rows can join components whose boundary we already recorded.
        for edge in &mut self.edges {
            let dark = uf_find(&mut self.uf_parent, (edge.key >> 32) as u32);
            let light = uf_find(&mut self.uf_parent, edge.key as u32);
            edge.key = (u64::from(dark) << 32) | u64::from(light);
        }
    }
}

#[test]
fn later_run_joins_dark_regions_across_a_vector_boundary() {
    // At x=32 a white pixel splits a dark run. The next row joins its
    // two halves. An unknown gap must keep the last pair separate.
    let mut detector = Detector::new(DetectConfig::default()).unwrap();
    detector.thresh_buf.resize(37 * 2, 127);
    detector.thresh_buf[31..37].copy_from_slice(&[0, 255, 0, 127, 255, 0]);
    detector.thresh_buf[37 + 31..37 + 34].fill(0);
    detector.build_components_and_edges(37, 2);
    let edges = &mut detector.edges;
    edges.sort_unstable_by_key(|e| e.x2);
    let points: Vec<_> = edges.iter().map(|e| (e.x2, e.y2)).collect();
    assert_eq!(points, [(64, 1), (65, 2), (66, 1), (72, 1)]);
    assert_eq!(edges[0].key, edges[1].key);
    assert_eq!(edges[0].key, edges[2].key);
    assert_ne!(edges[0].key, edges[3].key);
}

#[inline]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    let mut root = x;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[x as usize] != root {
        let next = parent[x as usize];
        parent[x as usize] = root;
        x = next;
    }
    root
}

#[inline]
fn uf_union(parent: &mut [u32], rank: &mut [u8], a: u32, b: u32) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return;
    }
    let ka = rank[ra as usize];
    let kb = rank[rb as usize];
    if ka < kb {
        parent[ra as usize] = rb;
    } else if ka > kb {
        parent[rb as usize] = ra;
    } else {
        parent[rb as usize] = ra;
        rank[ra as usize] = ka.saturating_add(1);
    }
}

#[derive(Clone, Copy)]
struct Moment {
    n: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
}

impl Moment {
    fn zero() -> Self {
        Self {
            n: 0.0,
            sx: 0.0,
            sy: 0.0,
            sxx: 0.0,
            sxy: 0.0,
            syy: 0.0,
        }
    }

    fn sub(self, o: Self) -> Self {
        Self {
            n: self.n - o.n,
            sx: self.sx - o.sx,
            sy: self.sy - o.sy,
            sxx: self.sxx - o.sxx,
            sxy: self.sxy - o.sxy,
            syy: self.syy - o.syy,
        }
    }

    /// Smallest eigenvalue of the 2x2 covariance matrix (mean squared orthogonal line error).
    fn line_mse(self) -> f64 {
        if self.n <= 2.0 {
            return 0.0;
        }
        let inv = 1.0 / self.n;
        let mx = self.sx * inv;
        let my = self.sy * inv;
        let cxx = (self.sxx * inv - mx * mx).max(0.0);
        let cyy = (self.syy * inv - my * my).max(0.0);
        let cxy = self.sxy * inv - mx * my;
        let tr = cxx + cyy;
        let disc = sqrt(((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).max(0.0));
        ((tr - disc) * 0.5).max(0.0)
    }

    /// Line equation `nx * x + ny * y + c = 0` with unit normal `(nx, ny)`.
    fn fit_line(self) -> Option<[f64; 3]> {
        if self.n < 2.0 {
            return None;
        }
        let inv = 1.0 / self.n;
        let mx = self.sx * inv;
        let my = self.sy * inv;
        let cxx = self.sxx * inv - mx * mx;
        let cyy = self.syy * inv - my * my;
        let cxy = self.sxy * inv - mx * my;
        let tr = cxx + cyy;
        if tr <= 1e-12 {
            return None;
        }
        // Eigenvector for largest eigenvalue gives tangent; perpendicular gives unit normal.
        let lam_max = (tr + sqrt(((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).max(0.0))) * 0.5;
        let (tx, ty) = if fabs(cxy) > 1e-12 {
            (cxy, lam_max - cxx)
        } else if cxx >= cyy {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let tn = sqrt(tx * tx + ty * ty);
        if tn < 1e-12 {
            return None;
        }
        let nx = -ty / tn;
        let ny = tx / tn;
        let c = -(nx * mx + ny * my);
        Some([nx, ny, c])
    }
}

fn fit_quad(
    pts: &[[f64; 2]],
    ordered: &mut Vec<(f64, f64, [f64; 2])>,
    pref: &mut Vec<Moment>,
    err: &mut Vec<f64>,
    err_s: &mut Vec<f64>,
    peaks: &mut Vec<(usize, f64)>,
    filtered: &mut Vec<usize>,
) -> Option<[[f64; 2]; 4]> {
    let n = pts.len();
    if n < 20 {
        return None;
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n as f64;
    cy /= n as f64;

    ordered.clear();
    ordered.reserve(n);
    for &p in pts {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        ordered.push((atan2(dy, dx), dx * dx + dy * dy, p));
    }
    ordered.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    // Build circular prefix sums of length 2*n + 1.
    pref.clear();
    pref.reserve(2 * n + 1);
    pref.push(Moment::zero());
    let mut acc = Moment::zero();
    for pass in 0..2 {
        let _ = pass;
        for &(_, _, p) in ordered.iter() {
            acc.n += 1.0;
            acc.sx += p[0];
            acc.sy += p[1];
            acc.sxx += p[0] * p[0];
            acc.sxy += p[0] * p[1];
            acc.syy += p[1] * p[1];
            pref.push(acc);
        }
    }

    let ksz = (n / 16).clamp(3, 24);
    if 2 * ksz >= n {
        return None;
    }
    err.clear();
    err.reserve(n);
    for i in 0..n {
        let i0 = if i >= ksz { i - ksz } else { i + n - ksz };
        let i1 = i0 + 2 * ksz + 1;
        let seg = pref[i1].sub(pref[i0]);
        err.push(seg.line_mse());
    }

    let smooth_r = (n / 80).clamp(1, 12);
    // Pad the circular window once. Accumulate across adjacent centers
    // in parallel, preserving the original summation order for every center.
    err.extend_from_within(..2 * smooth_r);
    err_s.resize(n, 0.0);
    err_s.fill(0.0);
    for d in 0..=2 * smooth_r {
        for (sum, &v) in err_s.iter_mut().zip(&err[d..d + n]) {
            *sum += v;
        }
    }
    err_s.rotate_right(smooth_r);
    let inv_w = 1.0 / (2 * smooth_r + 1) as f64;
    for v in err_s.iter_mut() {
        *v *= inv_w;
    }

    let max_e = err_s.iter().copied().fold(0.0_f64, f64::max);
    if max_e < 1e-4 {
        return None;
    }
    let peak_thresh = max_e * 0.08;
    let nms_r = (n / 16).clamp(3, 20);

    // Collect local maxima with circular plateau center tie-breaking.
    peaks.clear();
    let mut i = 0;
    while i < n {
        let val = err_s[i];
        if val <= peak_thresh {
            i += 1;
            continue;
        }
        let mut is_max = true;
        for d in 1..=nms_r {
            let left = err_s[(i + n - d) % n];
            let right = err_s[(i + d) % n];
            if left > val || right > val {
                is_max = false;
                break;
            }
        }
        if is_max {
            // Skip contiguous equal-height plateau and record its midpoint.
            let p0 = i;
            let mut p1 = i;
            while p1 + 1 < n && (err_s[p1 + 1] - val).abs() <= 1e-12 {
                p1 += 1;
            }
            peaks.push(((p0 + p1) / 2, val));
            i = p1 + 1;
        } else {
            i += 1;
        }
    }

    // Keep at most 10 strongest peaks, then suppress close duplicates keeping strongest.
    peaks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    filtered.clear();
    let min_gap = (n / 20).max(4);
    for &(idx, _) in peaks.iter() {
        let too_close = filtered.iter().any(|&f| {
            let d = idx.abs_diff(f);
            d.min(n - d) < min_gap
        });
        if !too_close {
            filtered.push(idx);
            if filtered.len() == 8 {
                break;
            }
        }
    }
    if filtered.len() < 4 {
        return None;
    }
    filtered.sort_unstable();

    let mut best_score = f64::INFINITY;
    let mut best_corners: Option<[[f64; 2]; 4]> = None;
    let m = filtered.len();
    for a in 0..m {
        for b in (a + 1)..m {
            for c in (b + 1)..m {
                for d in (c + 1)..m {
                    let idxs = [filtered[a], filtered[b], filtered[c], filtered[d]];
                    let mut total_mse = 0.0;
                    let mut lines = [[0.0; 3]; 4];
                    let mut valid = true;
                    for s in 0..4 {
                        let s0 = idxs[s];
                        let s1 = idxs[(s + 1) % 4];
                        let span = if s1 >= s0 { s1 - s0 } else { s1 + n - s0 };
                        if span < 5 {
                            valid = false;
                            break;
                        }
                        let trim = (span / 8).max(1);
                        let i0 = s0 + trim;
                        let i1 = s0 + span - trim;
                        if i1 <= i0 + 2 {
                            valid = false;
                            break;
                        }
                        let seg = pref[i1].sub(pref[i0]);
                        total_mse += seg.line_mse() * seg.n;
                        match seg.fit_line() {
                            Some(l) => lines[s] = l,
                            None => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if !valid || total_mse >= best_score {
                        continue;
                    }
                    if let Some(quad) = intersect_quad_lines(&lines) {
                        if validate_quad(&quad) {
                            best_score = total_mse;
                            best_corners = Some(quad);
                        }
                    }
                }
            }
        }
    }

    best_corners
}

fn intersect_lines(l0: [f64; 3], l1: [f64; 3]) -> Option<[f64; 2]> {
    let p = cross3(l0, l1);
    if !p[2].is_finite() || fabs(p[2]) < 1e-9 {
        return None;
    }
    Some([p[0] / p[2], p[1] / p[2]])
}

fn intersect_quad_lines(lines: &[[f64; 3]; 4]) -> Option<[[f64; 2]; 4]> {
    let mut corners = [[0.0; 2]; 4];
    for i in 0..4 {
        corners[i] = intersect_lines(lines[(i + 3) % 4], lines[i])?;
    }
    Some(corners)
}

fn validate_quad(q: &[[f64; 2]; 4]) -> bool {
    let mut min_side = f64::INFINITY;
    let mut max_side = 0.0_f64;
    let mut sign = 0.0_f64;
    for i in 0..4 {
        let p0 = q[i];
        let p1 = q[(i + 1) % 4];
        let p2 = q[(i + 2) % 4];
        let v0 = [p1[0] - p0[0], p1[1] - p0[1]];
        let v1 = [p2[0] - p1[0], p2[1] - p1[1]];
        let l0 = sqrt(v0[0] * v0[0] + v0[1] * v0[1]);
        let l1 = sqrt(v1[0] * v1[0] + v1[1] * v1[1]);
        if !l0.is_finite() || !l1.is_finite() || l0 < 7.0 || l1 < 7.0 {
            return false;
        }
        min_side = min_side.min(l0);
        max_side = max_side.max(l0);
        let cz = v0[0] * v1[1] - v0[1] * v1[0];
        if sign == 0.0 {
            sign = cz;
        } else if sign * cz <= 0.0 {
            return false;
        }
        let cos_t = (v0[0] * v1[0] + v0[1] * v1[1]) / (l0 * l1);
        if fabs(cos_t) > 0.90 {
            return false;
        }
    }
    max_side / min_side <= 6.0
}

fn ensure_clockwise(mut q: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    let mut area2 = 0.0;
    for i in 0..4 {
        let p0 = q[i];
        let p1 = q[(i + 1) % 4];
        area2 += p0[0] * p1[1] - p1[0] * p0[1];
    }
    if area2 < 0.0 {
        q.swap(1, 3);
    }
    q
}

#[inline]
fn sample_bilinear(img: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<f64> {
    let fx = x - 0.5;
    let fy = y - 0.5;
    if fx < 0.0 || fy < 0.0 || fx > (w - 1) as f64 || fy > (h - 1) as f64 {
        return None;
    }
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;
    let i00 = f64::from(img[y0 * w + x0]);
    let i10 = f64::from(img[y0 * w + x1]);
    let i01 = f64::from(img[y1 * w + x0]);
    let i11 = f64::from(img[y1 * w + x1]);
    let top = i00 + (i10 - i00) * tx;
    let bot = i01 + (i11 - i01) * tx;
    Some(top + (bot - top) * ty)
}

#[inline]
fn gradient_moments(profile: [f64; 8]) -> (f64, f64) {
    // Separate independent lanes from the ordered reduction to allow SIMD
    // without reassociating floating-point sums.
    let weights: [f64; 7] = core::array::from_fn(|i| {
        let g = profile[i + 1] - profile[i];
        if g > 1.0 {
            g * g
        } else {
            0.0
        }
    });
    let mut sum = 0.0;
    let mut moment = 0.0;
    for (i, w) in weights.into_iter().enumerate() {
        sum += w;
        moment += w * (i as f64 - 3.0);
    }
    (sum, moment)
}

fn refine_corners_fullres(
    img: &[u8],
    w: usize,
    h: usize,
    corners: [[f64; 2]; 4],
) -> Option<[[f64; 2]; 4]> {
    let mut lines = [[0.0; 3]; 4];
    for s in 0..4 {
        let p0 = corners[s];
        let p1 = corners[(s + 1) % 4];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = sqrt(dx * dx + dy * dy);
        if len < 7.0 {
            return None;
        }
        // Outward normal for clockwise winding in x-right, y-down image coords.
        let nx = dy / len;
        let ny = -dx / len;
        let samples = (len / 4.0) as usize;
        let samples = samples.clamp(8, 28);
        let mut mom = Moment::zero();
        for k in 0..samples {
            let t = 0.15 + 0.70 * (k as f64 + 0.5) / (samples as f64);
            let bx = p0[0] + dx * t;
            let by = p0[1] + dy * t;
            // Eight bilinear samples give seven adjacent gradients. Missing
            // endpoints fail the positive-gradient comparison on either side.
            let profile: [f64; 8] = core::array::from_fn(|i| {
                let d = i as f64 - 3.5;
                sample_bilinear(img, w, h, bx + nx * d, by + ny * d).unwrap_or(f64::NAN)
            });
            let (wsum, dsum) = gradient_moments(profile);
            if wsum > 10.0 {
                let off = (dsum / wsum).clamp(-2.5, 2.5);
                let ex = bx + nx * off;
                let ey = by + ny * off;
                mom.n += 1.0;
                mom.sx += ex;
                mom.sy += ey;
                mom.sxx += ex * ex;
                mom.sxy += ex * ey;
                mom.syy += ey * ey;
            }
        }
        if mom.n < 4.0 {
            return None;
        }
        lines[s] = mom.fit_line()?;
    }
    let refined = intersect_quad_lines(&lines)?;
    if !validate_quad(&refined) {
        return None;
    }
    // Guard against diverging refinement.
    for i in 0..4 {
        let dx = refined[i][0] - corners[i][0];
        let dy = refined[i][1] - corners[i][1];
        if dx * dx + dy * dy > 16.0 {
            return None;
        }
    }
    Some(refined)
}

#[derive(Clone, Copy)]
struct PlaneModel {
    a: f64,
    b: f64,
    c: f64,
}

impl PlaneModel {
    fn fit(samples: &[(f64, f64, f64)]) -> Option<Self> {
        if samples.len() < 3 {
            return None;
        }
        let mut m = [[0.0; 3]; 3];
        let mut rhs = [0.0; 3];
        for &(x, y, v) in samples {
            let row = [1.0, x, y];
            for r in 0..3 {
                rhs[r] += row[r] * v;
                for c in 0..3 {
                    m[r][c] += row[r] * row[c];
                }
            }
        }
        // Small ridge regularization for degenerate sample spreads.
        m[0][0] += 1e-3;
        m[1][1] += 1e-3;
        m[2][2] += 1e-3;
        let sol = solve_linear(m, rhs, 1e-12)?;
        Some(Self {
            a: sol[0],
            b: sol[1],
            c: sol[2],
        })
    }

    #[inline]
    fn eval(self, x: f64, y: f64) -> f64 {
        self.a + self.b * x + self.c * y
    }
}

fn tag_to_homography(corners: [[f64; 2]; 4]) -> Option<Mat3> {
    let src = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    solve_homography_4pt(&src, &corners)
}

fn decode_quad(
    img: &[u8],
    w: usize,
    h: usize,
    corners: [[f64; 2]; 4],
    bits_corrected: u8,
    min_contrast: u8,
) -> Option<Detection> {
    let hom = tag_to_homography(corners)?;
    let nb = TAG36H11_WIDTH_AT_BORDER as f64;
    let to_norm = |c: f64| -> f64 { 2.0 * (c / nb - 0.5) };

    let mut white_samples = [(0.0, 0.0, 0.0); 32];
    let mut white_count = 0;
    let mut black_samples = [(0.0, 0.0, 0.0); 32];
    let mut black_count = 0;
    let mut white_sum = 0.0;
    let mut black_sum = 0.0;

    for k in 0..8 {
        let c = k as f64 + 0.5;
        let nc = to_norm(c);
        let wpts = [
            (to_norm(-0.5), nc),
            (to_norm(8.5), nc),
            (nc, to_norm(-0.5)),
            (nc, to_norm(8.5)),
        ];
        for (tx, ty) in wpts {
            if let Some(px) = project_homography(&hom, tx, ty) {
                if let Some(v) = sample_bilinear(img, w, h, px[0], px[1]) {
                    white_samples[white_count] = (tx, ty, v);
                    white_count += 1;
                    white_sum += v;
                }
            }
        }
        let bpts = [
            (to_norm(0.5), nc),
            (to_norm(7.5), nc),
            (nc, to_norm(0.5)),
            (nc, to_norm(7.5)),
        ];
        for (tx, ty) in bpts {
            if let Some(px) = project_homography(&hom, tx, ty) {
                if let Some(v) = sample_bilinear(img, w, h, px[0], px[1]) {
                    black_samples[black_count] = (tx, ty, v);
                    black_count += 1;
                    black_sum += v;
                }
            }
        }
    }

    if white_count < 12 || black_count < 12 {
        return None;
    }
    let white_mean = white_sum / white_count as f64;
    let black_mean = black_sum / black_count as f64;
    if white_mean - black_mean < f64::from(min_contrast.max(5)) {
        return None;
    }

    let wm = PlaneModel::fit(&white_samples[..white_count])?;
    let bm = PlaneModel::fit(&black_samples[..black_count])?;

    let mut rcode = 0u64;
    let mut min_margin = f64::INFINITY;
    for i in 0..TAG36H11_BITS {
        let tx = to_norm(f64::from(TAG36H11_BIT_X[i]) + 0.5);
        let ty = to_norm(f64::from(TAG36H11_BIT_Y[i]) + 0.5);
        let px = project_homography(&hom, tx, ty)?;
        let val = sample_bilinear(img, w, h, px[0], px[1])?;
        let thresh = 0.5 * (wm.eval(tx, ty) + bm.eval(tx, ty));
        let diff = val - thresh;
        min_margin = min_margin.min(fabs(diff));
        rcode <<= 1;
        if diff > 0.0 {
            rcode |= 1;
        }
    }

    let (best_id, best_rot, best_dist) = crate::simd::best_hamming(rcode, bits_corrected)?;

    // Reorder corners clockwise [TL, TR, BR, BL] matching the canonical unrotated tag frame.
    let mut ordered = [[0.0_f32; 2]; 4];
    for (i, dst) in ordered.iter_mut().enumerate() {
        let src_idx = (i + best_rot) % 4;
        *dst = [corners[src_idx][0] as f32, corners[src_idx][1] as f32];
    }

    Some(Detection {
        id: best_id,
        hamming: best_dist as u8,
        decision_margin: min_margin as f32,
        corners_px: ordered,
    })
}

fn push_dedup(out: &mut Vec<Detection>, det: Detection) {
    let c = det.center_px();
    for existing in out.iter_mut() {
        if existing.id == det.id {
            let ec = existing.center_px();
            let dx = ec[0] - c[0];
            let dy = ec[1] - c[1];
            if dx * dx + dy * dy < 16.0 {
                if det.hamming < existing.hamming
                    || (det.hamming == existing.hamming
                        && det.decision_margin > existing.decision_margin)
                {
                    *existing = det;
                }
                return;
            }
        }
    }
    out.push(det);
}

/// Detect `tag36h11` markers across a batch of greyscale frames (`rayon` parallel when `parallel` feature is enabled).
pub fn detect_batch(
    cfg: DetectConfig,
    frames: &[(&[u8], u32, u32)],
) -> Result<Vec<Vec<Detection>>, TagError> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        frames
            .par_iter()
            .map(|&(gray, w, h)| {
                let mut det = Detector::new(cfg)?;
                det.detect_gray(gray, w, h)
            })
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut det = Detector::new(cfg)?;
        let mut out = Vec::with_capacity(frames.len());
        for &(gray, w, h) in frames {
            out.push(det.detect_gray(gray, w, h)?);
        }
        Ok(out)
    }
}

/// Render a synthetic `tag36h11` marker (black square + 1-cell white margin) onto a greyscale canvas.
///
/// `black_side_px` sets the width of the `8x8` black border square in pixels.
/// `top_left_px` is the top-left corner of the `8x8` black square in image pixels.
pub fn render_tag36h11(
    canvas: &mut [u8],
    width: u32,
    height: u32,
    id: u16,
    top_left_px: [u32; 2],
    black_side_px: u32,
    rotation_cw_90: u8,
) -> Result<(), TagError> {
    if usize::from(id) >= TAG36H11_COUNT {
        return Err(TagError::UnsupportedFamily(0));
    }
    if black_side_px < 8 {
        return Err(TagError::InvalidDimensions);
    }
    if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(TagError::InvalidDimensions);
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w.checked_mul(h).ok_or(TagError::InvalidDimensions)?;
    if canvas.len() != expected {
        return Err(TagError::BufferLengthMismatch);
    }

    let code = TAG36H11_CODES[usize::from(id)];
    let mut grid = [[0u8; 8]; 8];
    for i in 0..TAG36H11_BITS {
        let bit = ((code >> (35 - i)) & 1) as u8;
        let bx = usize::from(TAG36H11_BIT_X[i]);
        let by = usize::from(TAG36H11_BIT_Y[i]);
        grid[by][bx] = if bit != 0 { 255 } else { 0 };
    }

    let mut rot_grid = grid;
    for _ in 0..(rotation_cw_90 % 4) {
        let prev = rot_grid;
        for y in 0..8 {
            for x in 0..8 {
                rot_grid[x][7 - y] = prev[y][x];
            }
        }
    }

    let margin = i64::from((black_side_px / 8).max(2));
    let x0 = i64::from(top_left_px[0]);
    let y0 = i64::from(top_left_px[1]);
    let side = i64::from(black_side_px);
    let wi = w as i64;
    let hi = h as i64;

    // White quiet zone around the black square.
    let wx0 = (x0 - margin).clamp(0, wi) as usize;
    let wy0 = (y0 - margin).clamp(0, hi) as usize;
    let wx1 = (x0 + side + margin).clamp(0, wi) as usize;
    let wy1 = (y0 + side + margin).clamp(0, hi) as usize;
    for y in wy0..wy1 {
        for x in wx0..wx1 {
            canvas[y * w + x] = 255;
        }
    }

    for py in 0..black_side_px {
        let gy = y0 + i64::from(py);
        if gy < 0 || gy >= hi {
            continue;
        }
        let cy = ((py as usize) * 8) / (black_side_px as usize);
        for px in 0..black_side_px {
            let gx = x0 + i64::from(px);
            if gx < 0 || gx >= wi {
                continue;
            }
            let cx = ((px as usize) * 8) / (black_side_px as usize);
            canvas[gy as usize * w + gx as usize] = rot_grid[cy][cx];
        }
    }
    Ok(())
}
