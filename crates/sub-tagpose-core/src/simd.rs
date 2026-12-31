//! Portable SIMD primitives with zero-`unsafe` scalar fallbacks.
//!
//! When `--features simd` is disabled, this module compiles under
//! `#![forbid(unsafe_code)]` with scalar implementations.
//! When `--features simd` is enabled:
//! - `x86_64` + `std`: runtime dispatch (AVX-512 / AVX2 / SSE4.2 / SSE4.1 / SSE2)
//! - `x86_64` + `no_std`: compile-time `target_feature`, gated on `sse2` so
//!   soft-float `x86_64-unknown-none` still builds
//! - `aarch64`: NEON
//! - `wasm32`: `simd128`
//!
//! Integer kernels are bit-exact with the scalar reference.

#![allow(dead_code)]

use crate::crc32c::crc32c_update_scalar;
use crate::tag36h11_codes::{rotate90_36, TAG36H11_CODES, TAG36H11_COUNT};

/// Human-readable SIMD backend name.
#[inline]
pub fn simd_backend_name() -> &'static str {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx512() {
            "avx512"
        } else if has_avx2() {
            "avx2"
        } else if has_sse42() {
            "sse4.2"
        } else if has_sse41() {
            "sse4.1"
        } else {
            "sse2"
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        "neon"
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        "scalar"
    }
}

#[inline]
fn has_avx512() -> bool {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(all(target_feature = "avx512f", target_feature = "avx512bw")),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(any(
        all(
            feature = "simd",
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw"
        ),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(all(target_feature = "avx512f", target_feature = "avx512bw")),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_avx512_vpopcntdq() -> bool {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "avx512vpopcntdq"
    ))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx512vpopcntdq"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        has_avx512() && std::is_x86_feature_detected!("avx512vpopcntdq")
    }
    #[cfg(not(any(
        all(
            feature = "simd",
            target_arch = "x86_64",
            target_feature = "avx512vpopcntdq"
        ),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx512vpopcntdq"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx2"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_sse42() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.2"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.2"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_sse41() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.1"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.1"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_pclmul() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "pclmulqdq"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("pclmulqdq")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "pclmulqdq"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_gfni() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "gfni"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "gfni"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("gfni")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "gfni"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "gfni"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

fn checked_area(w: usize, h: usize, what: &str) -> usize {
    w.checked_mul(h)
        .unwrap_or_else(|| panic!("{what}: dimension overflow"))
}

fn assert_decimate_bufs(gray: &[u8], w: usize, h: usize, out: &[u8]) {
    let n = checked_area(w, h, "decimate_2x2");
    let out_n = checked_area(w / 2, h / 2, "decimate_2x2");
    assert!(
        gray.len() >= n,
        "decimate_2x2: gray is shorter than {w}x{h}"
    );
    assert!(
        out.len() >= out_n,
        "decimate_2x2: out is shorter than {}x{}",
        w / 2,
        h / 2
    );
}

fn assert_tile_minmax_bufs(img: &[u8], w: usize, tw: usize, th: usize, tmin: &[u8], tmax: &[u8]) {
    let tiles = checked_area(tw, th, "tile_minmax");
    assert!(
        tmin.len() >= tiles,
        "tile_minmax: tmin is shorter than tiles"
    );
    assert!(
        tmax.len() >= tiles,
        "tile_minmax: tmax is shorter than tiles"
    );
    if tw == 0 || th == 0 {
        return;
    }
    let tile_w = tw
        .checked_mul(4)
        .unwrap_or_else(|| panic!("tile_minmax: tile width overflow"));
    let tile_h = th
        .checked_mul(4)
        .unwrap_or_else(|| panic!("tile_minmax: tile height overflow"));
    let need = (tile_h - 1)
        .checked_mul(w)
        .and_then(|v| v.checked_add(tile_w))
        .unwrap_or_else(|| panic!("tile_minmax: image span overflow"));
    assert!(img.len() >= need, "tile_minmax: img is shorter than tiles");
}

#[allow(clippy::too_many_arguments)]
fn assert_threshold_bufs(
    img: &[u8],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    tmin: &[u8],
    tmax: &[u8],
    out: &[u8],
) {
    let n = checked_area(w, h, "threshold_mask");
    let tiles = checked_area(tw, th, "threshold_mask");
    assert!(
        img.len() >= n,
        "threshold_mask: img is shorter than {w}x{h}"
    );
    assert!(
        out.len() >= n,
        "threshold_mask: out is shorter than {w}x{h}"
    );
    assert!(
        tmin.len() >= tiles,
        "threshold_mask: tmin is shorter than tiles"
    );
    assert!(
        tmax.len() >= tiles,
        "threshold_mask: tmax is shorter than tiles"
    );
    if h > 0 {
        assert!(tw > 0 && th > 0, "threshold_mask: tile grid is empty");
    }
}

fn assert_left_equal_bufs(thresh: &[u8], w: usize, h: usize, out: &[u8]) {
    let n = checked_area(w, h, "left_equal_mask");
    assert!(
        thresh.len() >= n,
        "left_equal_mask: thresh is shorter than {w}x{h}"
    );
    assert!(
        out.len() >= n,
        "left_equal_mask: out is shorter than {w}x{h}"
    );
}

// ---------------------------------------------------------------------------
// Scalar references
// ---------------------------------------------------------------------------

/// 2×2 box decimate with `>> 2` rounding. `out.len()` must be `(w/2)*(h/2)`.
pub fn decimate_2x2_scalar(gray: &[u8], w: usize, h: usize, out: &mut [u8]) {
    assert_decimate_bufs(gray, w, h, out);
    let dw = w / 2;
    let dh = h / 2;
    for y in 0..dh {
        let r0 = &gray[(y * 2) * w..];
        let r1 = &gray[(y * 2 + 1) * w..];
        for x in 0..dw {
            let s = u16::from(r0[x * 2])
                + u16::from(r0[x * 2 + 1])
                + u16::from(r1[x * 2])
                + u16::from(r1[x * 2 + 1]);
            out[y * dw + x] = (s >> 2) as u8;
        }
    }
}

/// Per-tile 4×4 min/max. Tiles cover `tw = w/4`, `th = h/4`.
pub fn tile_minmax_scalar(
    img: &[u8],
    w: usize,
    tw: usize,
    th: usize,
    tmin: &mut [u8],
    tmax: &mut [u8],
) {
    assert_tile_minmax_bufs(img, w, tw, th, tmin, tmax);
    for ty in 0..th {
        for tx in 0..tw {
            let mut mn = 255u8;
            let mut mx = 0u8;
            for dy in 0..4 {
                let row = &img[(ty * 4 + dy) * w + tx * 4..][..4];
                for &p in row {
                    mn = mn.min(p);
                    mx = mx.max(p);
                }
            }
            let idx = ty * tw + tx;
            tmin[idx] = mn;
            tmax[idx] = mx;
        }
    }
}

/// Apply adaptive threshold using smoothed tile min/max.
#[allow(clippy::too_many_arguments)]
pub fn threshold_mask_scalar(
    img: &[u8],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    tmin: &[u8],
    tmax: &[u8],
    min_contrast: u8,
    out: &mut [u8],
) {
    assert_threshold_bufs(img, w, h, tw, th, tmin, tmax, out);
    for y in 0..h {
        let ty = (y / 4).min(th - 1);
        let row_in = &img[y * w..(y + 1) * w];
        let row_out = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            let tx = (x / 4).min(tw - 1);
            let idx = ty * tw + tx;
            let mn = tmin[idx];
            let mx = tmax[idx];
            if mx - mn < min_contrast {
                row_out[x] = 127;
            } else {
                let t = (u16::from(mn) + u16::from(mx)) / 2;
                row_out[x] = if u16::from(row_in[x]) > t { 255 } else { 0 };
            }
        }
    }
}

/// Exclusive ends of constant-color runs, including the final run.
pub(crate) fn run_ends(row: &[u8], ends: &mut alloc::vec::Vec<usize>) {
    ends.clear();
    let mut x = 1;
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if has_avx2() {
        // SAFETY: runtime dispatch checks AVX2, kernel bounds both loads.
        x = unsafe { x86::run_ends_avx2(row, ends) };
    }
    while x < row.len() {
        if row[x - 1] != row[x] {
            ends.push(x);
        }
        x += 1;
    }
    if !row.is_empty() {
        ends.push(row.len());
    }
}

/// Mark pixels whose left neighbour has the same non-127 label.
pub fn left_equal_mask_scalar(thresh: &[u8], w: usize, h: usize, out: &mut [u8]) {
    assert_left_equal_bufs(thresh, w, h, out);
    if w == 0 {
        return;
    }
    for y in 0..h {
        let row = y * w;
        out[row] = 0;
        for x in 1..w {
            let idx = row + x;
            out[idx] = u8::from(thresh[idx] != 127 && thresh[idx] == thresh[idx - 1]);
        }
    }
}

/// Best `tag36h11` Hamming match. Returns `(id, rot, dist)` for a unique match.
pub fn best_hamming_scalar(rcode: u64, bits_corrected: u8) -> Option<(u16, usize, u32)> {
    let mut best_id = 0u16;
    let mut best_rot = 0usize;
    let mut best_dist = u32::MAX;
    let mut tie = false;
    let max_d = u32::from(bits_corrected);
    let mut cur = rcode;
    for rot in 0..4 {
        for (id, &code) in TAG36H11_CODES.iter().enumerate().take(TAG36H11_COUNT) {
            let d = (cur ^ code).count_ones();
            if d < best_dist {
                best_dist = d;
                best_id = id as u16;
                best_rot = rot;
                tie = false;
            } else if d == best_dist && id as u16 != best_id {
                tie = true;
            }
        }
        cur = rotate90_36(cur);
    }
    if best_dist > max_d || tie {
        None
    } else {
        Some((best_id, best_rot, best_dist))
    }
}

/// CRC32C update. Dispatches to the best available kernel.
#[inline]
pub fn crc32c_update(seed: u32, bytes: &[u8]) -> u32 {
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        if has_sse42() {
            let _ = (has_pclmul(), has_gfni());
            // SAFETY: SSE4.2 CRC32 is present. Loads stay inside `bytes`.
            // `_mm_crc32_*` accepts unaligned input. The slice is borrowed immutably.
            return unsafe { x86::crc32c_sse42(seed, bytes) };
        }
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse4.2",
        not(feature = "std")
    ))]
    {
        // SAFETY: `sse4.2` is enabled at compile time. See the `std` path.
        return unsafe { x86::crc32c_sse42(seed, bytes) };
    }
    crc32c_update_scalar(seed, bytes)
}

/// 2×2 decimate. Dispatches to SIMD when available.
pub fn decimate_2x2(gray: &[u8], w: usize, h: usize, out: &mut [u8]) {
    assert_decimate_bufs(gray, w, h, out);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: AVX2 is present. `out` is unique. Loads stay inside `gray`.
            unsafe { x86::decimate_2x2_avx2(gray, w, h, out) };
            return;
        }
        // SAFETY: SSE2 is present at compile time on this cfg path.
        unsafe { x86::decimate_2x2_sse2(gray, w, h, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is present. Loads stay inside `gray`; `out` is unique.
        unsafe { neon::decimate_2x2_neon(gray, w, h, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::decimate_2x2_simd128(gray, w, h, out);
        return;
    }
    #[allow(unreachable_code)]
    decimate_2x2_scalar(gray, w, h, out);
}

/// Tile min/max. Dispatches to SIMD when available.
pub fn tile_minmax(img: &[u8], w: usize, tw: usize, th: usize, tmin: &mut [u8], tmax: &mut [u8]) {
    assert_tile_minmax_bufs(img, w, tw, th, tmin, tmax);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: AVX2 is present. Tile buffers are unique. Loads stay in `img`.
            unsafe { x86::tile_minmax_avx2(img, w, tw, th, tmin, tmax) };
            return;
        }
        // SAFETY: SSE2 is present. Same bounds as the AVX2 path.
        unsafe { x86::tile_minmax_sse2(img, w, tw, th, tmin, tmax) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is present. Same bounds as the scalar kernel.
        unsafe { neon::tile_minmax_neon(img, w, tw, th, tmin, tmax) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::tile_minmax_simd128(img, w, tw, th, tmin, tmax);
        return;
    }
    #[allow(unreachable_code)]
    tile_minmax_scalar(img, w, tw, th, tmin, tmax);
}

/// Adaptive threshold mask.
#[allow(clippy::too_many_arguments)]
pub fn threshold_mask(
    img: &[u8],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    tmin: &[u8],
    tmax: &[u8],
    min_contrast: u8,
    out: &mut [u8],
) {
    assert_threshold_bufs(img, w, h, tw, th, tmin, tmax, out);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: AVX2 is present. `out` is unique. Loads stay in range.
            unsafe {
                x86::threshold_mask_avx2(img, w, h, tw, th, tmin, tmax, min_contrast, out);
            }
            return;
        }
        // SAFETY: SSE2 is present.
        unsafe { x86::threshold_mask_sse2(img, w, h, tw, th, tmin, tmax, min_contrast, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is present.
        unsafe { neon::threshold_mask_neon(img, w, h, tw, th, tmin, tmax, min_contrast, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::threshold_mask_simd128(img, w, h, tw, th, tmin, tmax, min_contrast, out);
        return;
    }
    #[allow(unreachable_code)]
    threshold_mask_scalar(img, w, h, tw, th, tmin, tmax, min_contrast, out);
}

/// Left-neighbour equality mask for non-unknown pixels.
pub fn left_equal_mask(thresh: &[u8], w: usize, h: usize, out: &mut [u8]) {
    assert_left_equal_bufs(thresh, w, h, out);
    if w == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: AVX2 is present. `out` is unique.
            unsafe { x86::left_equal_mask_avx2(thresh, w, h, out) };
            return;
        }
        // SAFETY: SSE2 is present.
        unsafe { x86::left_equal_mask_sse2(thresh, w, h, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is present.
        unsafe { neon::left_equal_mask_neon(thresh, w, h, out) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::left_equal_mask_simd128(thresh, w, h, out);
        return;
    }
    #[allow(unreachable_code)]
    left_equal_mask_scalar(thresh, w, h, out);
}

/// Hamming decode with the same tie and rotation order as the scalar path.
pub fn best_hamming(rcode: u64, bits_corrected: u8) -> Option<(u16, usize, u32)> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx512_vpopcntdq() {
            // SAFETY: AVX-512 VPOPCNTDQ is present. Code table reads are in bounds.
            return unsafe { x86::best_hamming_avx512(rcode, bits_corrected) };
        }
        if has_avx2() {
            // SAFETY: AVX2 is present.
            return unsafe { x86::best_hamming_avx2(rcode, bits_corrected) };
        }
        let _ = has_sse41();
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is present.
        return unsafe { neon::best_hamming_neon(rcode, bits_corrected) };
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::best_hamming_simd128(rcode, bits_corrected);
    }
    #[allow(unreachable_code)]
    best_hamming_scalar(rcode, bits_corrected)
}

// Filter whole dictionary blocks in registers. Only candidates within
// the correction radius need a scalar distance and tie comparison.
#[inline(always)]
fn search_hamming<const N: usize>(
    mut key: u64,
    radius: u8,
    mut candidates: impl FnMut(u64, &[u64; N]) -> u32,
) -> Option<(u16, usize, u32)> {
    let (blocks, tail) = TAG36H11_CODES.as_chunks::<N>();
    let mut best = (0u16, 0usize, u32::from(radius) + 1);
    let mut tie = false;
    for rot in 0..4 {
        let mut consider = |id: usize| {
            let d = (key ^ TAG36H11_CODES[id]).count_ones();
            if d < best.2 {
                best = (id as u16, rot, d);
                tie = false;
            } else if d == best.2 && best.0 != id as u16 {
                tie = true;
            }
        };
        for (i, codes) in blocks.iter().enumerate() {
            let mut mask = candidates(key, codes);
            while mask != 0 {
                consider(i * N + mask.trailing_zeros() as usize);
                mask &= mask - 1;
            }
        }
        for id in TAG36H11_COUNT - tail.len()..TAG36H11_COUNT {
            consider(id);
        }
        key = rotate90_36(key);
    }
    (!tie && best.2 <= u32::from(radius)).then_some(best)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use super::*;

    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn crc32c_sse42(seed: u32, bytes: &[u8]) -> u32 {
        use core::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
        let mut crc = !seed;
        let mut i = 0usize;
        while i < bytes.len() && !(bytes.as_ptr() as usize + i).is_multiple_of(8) {
            // SAFETY: `i < bytes.len()`.
            crc = unsafe { _mm_crc32_u8(crc, *bytes.get_unchecked(i)) };
            i += 1;
        }
        while i + 8 <= bytes.len() {
            // SAFETY: `i + 8 <= len`. `read_unaligned` does not require alignment.
            let v = unsafe { bytes.as_ptr().add(i).cast::<u64>().read_unaligned() };
            // SAFETY: SSE4.2 CRC32 is enabled by `target_feature`.
            crc = _mm_crc32_u64(u64::from(crc), v) as u32;
            i += 8;
        }
        while i < bytes.len() {
            // SAFETY: `i < bytes.len()`.
            crc = unsafe { _mm_crc32_u8(crc, *bytes.get_unchecked(i)) };
            i += 1;
        }
        !crc
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn decimate_2x2_sse2(gray: &[u8], w: usize, h: usize, out: &mut [u8]) {
        use core::arch::x86_64::{
            __m128i, _mm_add_epi16, _mm_and_si128, _mm_loadu_si128, _mm_packus_epi16,
            _mm_set1_epi16, _mm_srli_epi16, _mm_storeu_si128,
        };
        let dw = w / 2;
        let dh = h / 2;
        let mask = _mm_set1_epi16(0x00FF);
        let mut y = 0usize;
        while y < dh {
            let r0 = gray[(y * 2) * w..].as_ptr();
            let r1 = gray[(y * 2 + 1) * w..].as_ptr();
            let dst = out[y * dw..].as_mut_ptr();
            let mut x = 0usize;
            while x + 8 <= dw && (x * 2 + 16) <= w {
                // SAFETY: `x*2+16 <= w` and both source rows are in `gray`.
                let a = unsafe { _mm_loadu_si128(r0.add(x * 2).cast::<__m128i>()) };
                let b = unsafe { _mm_loadu_si128(r1.add(x * 2).cast::<__m128i>()) };
                let a_even = _mm_and_si128(a, mask);
                let a_odd = _mm_srli_epi16(a, 8);
                let b_even = _mm_and_si128(b, mask);
                let b_odd = _mm_srli_epi16(b, 8);
                let sum = _mm_add_epi16(_mm_add_epi16(a_even, a_odd), _mm_add_epi16(b_even, b_odd));
                let avg = _mm_srli_epi16(sum, 2);
                let packed = _mm_packus_epi16(avg, avg);
                // SAFETY: 8 output bytes fit in this row of `out`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        &packed as *const __m128i as *const u8,
                        dst.add(x),
                        8,
                    );
                }
                x += 8;
            }
            while x < dw {
                let s = u16::from(gray[(y * 2) * w + x * 2])
                    + u16::from(gray[(y * 2) * w + x * 2 + 1])
                    + u16::from(gray[(y * 2 + 1) * w + x * 2])
                    + u16::from(gray[(y * 2 + 1) * w + x * 2 + 1]);
                out[y * dw + x] = (s >> 2) as u8;
                x += 1;
            }
            y += 1;
        }
        let _ = _mm_storeu_si128;
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decimate_2x2_avx2(gray: &[u8], w: usize, h: usize, out: &mut [u8]) {
        use core::arch::x86_64::*;
        let dw = w / 2;
        let dh = h / 2;
        let ones = _mm256_set1_epi8(1);
        for y in 0..dh {
            let r0 = gray[(y * 2) * w..].as_ptr();
            let r1 = gray[(y * 2 + 1) * w..].as_ptr();
            let dst = out[y * dw..].as_mut_ptr();
            let mut x = 0usize;
            while x + 16 <= dw && (x * 2 + 32) <= w {
                // SAFETY: 32 source bytes fit in each row.
                let a = unsafe { _mm256_loadu_si256(r0.add(x * 2).cast::<__m256i>()) };
                let b = unsafe { _mm256_loadu_si256(r1.add(x * 2).cast::<__m256i>()) };
                // Adjacent unsigned byte pairs sum to at most 510.
                let sum =
                    _mm256_add_epi16(_mm256_maddubs_epi16(a, ones), _mm256_maddubs_epi16(b, ones));
                let avg = _mm256_srli_epi16(sum, 2);
                let packed = _mm256_packus_epi16(avg, avg);
                let ordered = _mm256_permute4x64_epi64(packed, 0xD8);
                // SAFETY: 16 output bytes fit.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        &ordered as *const __m256i as *const u8,
                        dst.add(x),
                        16,
                    );
                }
                x += 16;
            }
            while x < dw {
                let s = u16::from(gray[(y * 2) * w + x * 2])
                    + u16::from(gray[(y * 2) * w + x * 2 + 1])
                    + u16::from(gray[(y * 2 + 1) * w + x * 2])
                    + u16::from(gray[(y * 2 + 1) * w + x * 2 + 1]);
                out[y * dw + x] = (s >> 2) as u8;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run_ends_avx2(row: &[u8], ends: &mut alloc::vec::Vec<usize>) -> usize {
        use core::arch::x86_64::*;
        let mut x = 1;
        while x + 32 <= row.len() {
            // SAFETY: both adjacent 32-byte windows fit inside this row.
            let (a, b) = unsafe {
                (
                    _mm256_loadu_si256(row.as_ptr().add(x - 1).cast()),
                    _mm256_loadu_si256(row.as_ptr().add(x).cast()),
                )
            };
            let mut changes = !_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32;
            while changes != 0 {
                ends.push(x + changes.trailing_zeros() as usize);
                changes &= changes - 1;
            }
            x += 32;
        }
        x
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn tile_minmax_sse2(
        img: &[u8],
        w: usize,
        tw: usize,
        th: usize,
        tmin: &mut [u8],
        tmax: &mut [u8],
    ) {
        tile_minmax_scalar(img, w, tw, th, tmin, tmax);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn tile_minmax_avx2(
        img: &[u8],
        w: usize,
        tw: usize,
        th: usize,
        tmin: &mut [u8],
        tmax: &mut [u8],
    ) {
        use core::arch::x86_64::*;
        if tw == 0 {
            return;
        }
        for ty in 0..th {
            let mut tx = 0;
            while tx + 8 <= tw {
                let base = ty * 4 * w + tx * 4;
                // SAFETY: the checked tile span covers all four 32-byte rows.
                let [a, b, c, d] = [0, 1, 2, 3].map(|dy| unsafe {
                    _mm256_loadu_si256(img.as_ptr().add(base + dy * w).cast())
                });
                let mut lo = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, d));
                let mut hi = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, d));
                // Reduce within each dword, then collect its low byte.
                lo = _mm256_min_epu8(lo, _mm256_srli_epi32::<16>(lo));
                hi = _mm256_max_epu8(hi, _mm256_srli_epi32::<16>(hi));
                lo = _mm256_min_epu8(lo, _mm256_srli_epi32::<8>(lo));
                hi = _mm256_max_epu8(hi, _mm256_srli_epi32::<8>(hi));
                let pick = _mm256_set1_epi32(0x0c080400);
                let idx = ty * tw + tx;
                for (v, dst) in [(lo, &mut *tmin), (hi, &mut *tmax)] {
                    let bytes = _mm256_shuffle_epi8(v, pick);
                    let packed = _mm_unpacklo_epi32(
                        _mm256_castsi256_si128(bytes),
                        _mm256_extracti128_si256::<1>(bytes),
                    );
                    // SAFETY: eight contiguous tiles fit in each output.
                    unsafe { _mm_storel_epi64(dst.as_mut_ptr().add(idx).cast(), packed) };
                }
                tx += 8;
            }
            if tx < tw {
                let idx = ty * tw + tx;
                tile_minmax_scalar(
                    &img[ty * 4 * w + tx * 4..],
                    w,
                    tw - tx,
                    1,
                    &mut tmin[idx..],
                    &mut tmax[idx..],
                );
            }
        }
    }

    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn threshold_mask_sse2(
        img: &[u8],
        w: usize,
        h: usize,
        tw: usize,
        th: usize,
        tmin: &[u8],
        tmax: &[u8],
        min_contrast: u8,
        out: &mut [u8],
    ) {
        threshold_mask_scalar(img, w, h, tw, th, tmin, tmax, min_contrast, out);
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn threshold_mask_avx2(
        img: &[u8],
        w: usize,
        h: usize,
        tw: usize,
        th: usize,
        tmin: &[u8],
        tmax: &[u8],
        min_contrast: u8,
        out: &mut [u8],
    ) {
        use core::arch::x86_64::*;
        let bias = _mm256_set1_epi8(-128);
        let unknown = _mm256_set1_epi8(127);
        let contrast = _mm_set1_epi8(min_contrast as i8);
        for y in 0..h {
            let ty = (y / 4).min(th - 1);
            let mut x = 0;
            while x + 32 <= w && x / 4 + 8 <= tw {
                let idx = ty * tw + x / 4;
                // SAFETY: eight complete tiles and 32 pixels fit the checked rows.
                let (lo, hi) = unsafe {
                    (
                        _mm_loadl_epi64(tmin.as_ptr().add(idx).cast()),
                        _mm_loadl_epi64(tmax.as_ptr().add(idx).cast()),
                    )
                };
                let delta = _mm_sub_epi8(hi, lo);
                let valid = _mm_cmpeq_epi8(_mm_max_epu8(delta, contrast), delta);
                let mask = _mm256_cvtepi8_epi32(valid);
                let result = if _mm256_testz_si256(mask, mask) != 0 {
                    unknown
                } else {
                    // PAVGB rounds up. Complement both operands and the result
                    // to round down, then repeat each threshold four times.
                    let ones = _mm_set1_epi8(-1);
                    let mid = _mm_xor_si128(
                        _mm_avg_epu8(_mm_xor_si128(lo, ones), _mm_xor_si128(hi, ones)),
                        ones,
                    );
                    let thr = _mm256_mullo_epi32(
                        _mm256_cvtepu8_epi32(mid),
                        _mm256_set1_epi32(0x01010101),
                    );
                    // SAFETY: x+32 <= w and the image span was checked.
                    let px = unsafe { _mm256_loadu_si256(img.as_ptr().add(y * w + x).cast()) };
                    let white =
                        _mm256_cmpgt_epi8(_mm256_xor_si256(px, bias), _mm256_xor_si256(thr, bias));
                    _mm256_blendv_epi8(unknown, white, mask)
                };
                // SAFETY: the output has the same checked span as the input.
                unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(y * w + x).cast(), result) };
                x += 32;
            }
            while x < w {
                let tx = (x / 4).min(tw - 1);
                let idx = ty * tw + tx;
                let mn = tmin[idx];
                let mx = tmax[idx];
                out[y * w + x] = if mx - mn < min_contrast {
                    127
                } else {
                    let t = (u16::from(mn) + u16::from(mx)) / 2;
                    if u16::from(img[y * w + x]) > t {
                        255
                    } else {
                        0
                    }
                };
                x += 1;
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn left_equal_mask_sse2(thresh: &[u8], w: usize, h: usize, out: &mut [u8]) {
        left_equal_mask_scalar(thresh, w, h, out);
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn left_equal_mask_avx2(thresh: &[u8], w: usize, h: usize, out: &mut [u8]) {
        use core::arch::x86_64::{
            __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256,
            _mm256_set1_epi8, _mm256_storeu_si256,
        };
        let unk = _mm256_set1_epi8(127);
        let one = _mm256_set1_epi8(1);
        for y in 0..h {
            let row = y * w;
            out[row] = 0;
            let mut x = 1usize;
            while x + 32 <= w {
                // SAFETY: loads stay inside the row; `x>=1` so `x-1` is valid.
                let cur =
                    unsafe { _mm256_loadu_si256(thresh[row + x..].as_ptr().cast::<__m256i>()) };
                let left =
                    unsafe { _mm256_loadu_si256(thresh[row + x - 1..].as_ptr().cast::<__m256i>()) };
                let eq = _mm256_cmpeq_epi8(cur, left);
                let known = _mm256_andnot_si256(_mm256_cmpeq_epi8(cur, unk), eq);
                let bits = _mm256_and_si256(known, one);
                unsafe { _mm256_storeu_si256(out[row + x..].as_mut_ptr().cast::<__m256i>(), bits) };
                x += 32;
            }
            while x < w {
                let idx = row + x;
                out[idx] = u8::from(thresh[idx] != 127 && thresh[idx] == thresh[idx - 1]);
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn best_hamming_avx2(rcode: u64, radius: u8) -> Option<(u16, usize, u32)> {
        use core::arch::x86_64::*;
        let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        ));
        let mask = _mm256_set1_epi8(15);
        let limit = _mm256_set1_epi64x(i64::from(radius) + 1);
        search_hamming::<4>(rcode, radius, |key, codes| {
            // SAFETY: exactly four u64s, unaligned load.
            let v = unsafe { _mm256_loadu_si256(codes.as_ptr().cast()) };
            let x = _mm256_xor_si256(v, _mm256_set1_epi64x(key as i64));
            let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, mask));
            let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask));
            let d = _mm256_sad_epu8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256());
            _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit, d))) as u32
        })
    }

    #[target_feature(enable = "avx512f", enable = "avx512vpopcntdq")]
    pub(super) unsafe fn best_hamming_avx512(rcode: u64, radius: u8) -> Option<(u16, usize, u32)> {
        use core::arch::x86_64::*;
        let limit = _mm512_set1_epi64(i64::from(radius));
        search_hamming::<8>(rcode, radius, |key, codes| {
            // SAFETY: exactly eight u64s, unaligned load.
            let v = unsafe { _mm512_loadu_si512(codes.as_ptr().cast()) };
            let d = _mm512_popcnt_epi64(_mm512_xor_si512(v, _mm512_set1_epi64(key as i64)));
            u32::from(_mm512_cmple_epi64_mask(d, limit))
        })
    }
    // AVX-512 dispatch would otherwise hide the AVX2 path on newer CPUs.
    #[cfg(test)]
    #[test]
    fn avx2_dictionary_matches_scalar() {
        if has_avx2() {
            for code in TAG36H11_CODES {
                let key = rotate90_36(code) ^ 0x101;
                // SAFETY: checked above.
                assert_eq!(
                    unsafe { best_hamming_avx2(key, 2) },
                    best_hamming_scalar(key, 2)
                );
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::*;

    pub(super) unsafe fn decimate_2x2_neon(gray: &[u8], w: usize, h: usize, out: &mut [u8]) {
        use core::arch::aarch64::{
            vaddq_u16, vandq_u16, vdupq_n_u16, vld1q_u8, vmovn_u16, vreinterpretq_u16_u8,
            vshrq_n_u16, vst1_u8,
        };
        let dw = w / 2;
        let dh = h / 2;
        // SAFETY: NEON is enabled for this module. Loads stay inside `gray`; stores stay inside `out`.
        unsafe {
            let mask = vdupq_n_u16(0x00FF);
            for y in 0..dh {
                let mut x = 0usize;
                while x + 8 <= dw && x * 2 + 16 <= w {
                    let a = vld1q_u8(gray[(y * 2) * w + x * 2..].as_ptr());
                    let b = vld1q_u8(gray[(y * 2 + 1) * w + x * 2..].as_ptr());
                    let a_even = vandq_u16(vreinterpretq_u16_u8(a), mask);
                    let a_odd = vshrq_n_u16(vreinterpretq_u16_u8(a), 8);
                    let b_even = vandq_u16(vreinterpretq_u16_u8(b), mask);
                    let b_odd = vshrq_n_u16(vreinterpretq_u16_u8(b), 8);
                    let sum = vaddq_u16(vaddq_u16(a_even, a_odd), vaddq_u16(b_even, b_odd));
                    let avg = vshrq_n_u16(sum, 2);
                    let packed = vmovn_u16(avg);
                    vst1_u8(out[y * dw + x..].as_mut_ptr(), packed);
                    x += 8;
                }
                while x < dw {
                    let s = u16::from(gray[(y * 2) * w + x * 2])
                        + u16::from(gray[(y * 2) * w + x * 2 + 1])
                        + u16::from(gray[(y * 2 + 1) * w + x * 2])
                        + u16::from(gray[(y * 2 + 1) * w + x * 2 + 1]);
                    out[y * dw + x] = (s >> 2) as u8;
                    x += 1;
                }
            }
        }
    }

    pub(super) unsafe fn tile_minmax_neon(
        img: &[u8],
        w: usize,
        tw: usize,
        th: usize,
        tmin: &mut [u8],
        tmax: &mut [u8],
    ) {
        tile_minmax_scalar(img, w, tw, th, tmin, tmax);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn threshold_mask_neon(
        img: &[u8],
        w: usize,
        h: usize,
        tw: usize,
        th: usize,
        tmin: &[u8],
        tmax: &[u8],
        min_contrast: u8,
        out: &mut [u8],
    ) {
        threshold_mask_scalar(img, w, h, tw, th, tmin, tmax, min_contrast, out);
    }

    pub(super) unsafe fn left_equal_mask_neon(thresh: &[u8], w: usize, h: usize, out: &mut [u8]) {
        left_equal_mask_scalar(thresh, w, h, out);
    }

    pub(super) unsafe fn best_hamming_neon(
        rcode: u64,
        bits_corrected: u8,
    ) -> Option<(u16, usize, u32)> {
        use core::arch::aarch64::*;
        search_hamming::<2>(rcode, bits_corrected, |key, codes| {
            // SAFETY: NEON is enabled, codes contains two u64s.
            unsafe {
                let x = veorq_u64(vld1q_u64(codes.as_ptr()), vdupq_n_u64(key));
                let pc = vcntq_u8(vreinterpretq_u8_u64(x));
                let d = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(pc)));
                let ok = vcleq_u64(d, vdupq_n_u64(u64::from(bits_corrected)));
                ((vgetq_lane_u64::<0>(ok) & 1) | (vgetq_lane_u64::<1>(ok) & 2)) as u32
            }
        })
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::*;

    pub(super) fn decimate_2x2_simd128(gray: &[u8], w: usize, h: usize, out: &mut [u8]) {
        use core::arch::wasm32::*;
        let dw = w / 2;
        let dh = h / 2;
        for y in 0..dh {
            let mut x = 0usize;
            while x + 8 <= dw && x * 2 + 16 <= w {
                // SAFETY: 16 source bytes fit in each row. wasm loads may be unaligned.
                let a = unsafe { v128_load(gray[(y * 2) * w + x * 2..].as_ptr().cast()) };
                let b = unsafe { v128_load(gray[(y * 2 + 1) * w + x * 2..].as_ptr().cast()) };
                let sum = u16x8_add(
                    u16x8_extadd_pairwise_u8x16(a),
                    u16x8_extadd_pairwise_u8x16(b),
                );
                let avg = u16x8_shr(sum, 2);
                let packed = u8x16_narrow_i16x8(avg, avg);
                out[y * dw + x..y * dw + x + 8]
                    .copy_from_slice(&u64x2_extract_lane::<0>(packed).to_le_bytes());
                x += 8;
            }
            while x < dw {
                let s = u16::from(gray[(y * 2) * w + x * 2])
                    + u16::from(gray[(y * 2) * w + x * 2 + 1])
                    + u16::from(gray[(y * 2 + 1) * w + x * 2])
                    + u16::from(gray[(y * 2 + 1) * w + x * 2 + 1]);
                out[y * dw + x] = (s >> 2) as u8;
                x += 1;
            }
        }
    }
    pub(super) fn tile_minmax_simd128(
        img: &[u8],
        w: usize,
        tw: usize,
        th: usize,
        tmin: &mut [u8],
        tmax: &mut [u8],
    ) {
        tile_minmax_scalar(img, w, tw, th, tmin, tmax);
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn threshold_mask_simd128(
        img: &[u8],
        w: usize,
        h: usize,
        tw: usize,
        th: usize,
        tmin: &[u8],
        tmax: &[u8],
        min_contrast: u8,
        out: &mut [u8],
    ) {
        threshold_mask_scalar(img, w, h, tw, th, tmin, tmax, min_contrast, out);
    }
    pub(super) fn left_equal_mask_simd128(thresh: &[u8], w: usize, h: usize, out: &mut [u8]) {
        left_equal_mask_scalar(thresh, w, h, out);
    }
    pub(super) fn best_hamming_simd128(
        rcode: u64,
        bits_corrected: u8,
    ) -> Option<(u16, usize, u32)> {
        use core::arch::wasm32::*;
        search_hamming::<2>(rcode, bits_corrected, |key, codes| {
            // SAFETY: the two-code block holds 16 readable bytes.
            let v = unsafe { v128_load(codes.as_ptr().cast()) };
            let pc = u8x16_popcnt(v128_xor(v, u64x2_splat(key)));
            let pairs = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(pc));
            let d = i64x2_add(
                v128_and(pairs, u64x2_splat(0xffffffff)),
                u64x2_shr(pairs, 32),
            );
            u32::from(i64x2_bitmask(i64x2_le(
                d,
                i64x2_splat(i64::from(bits_corrected)),
            )))
        })
    }
}
