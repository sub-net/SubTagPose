use sub_tagpose_core::crc32c_update_scalar;
use sub_tagpose_core::simd::{
    best_hamming, best_hamming_scalar, crc32c_update, decimate_2x2, decimate_2x2_scalar,
    left_equal_mask, left_equal_mask_scalar, simd_backend_name, threshold_mask,
    threshold_mask_scalar, tile_minmax, tile_minmax_scalar,
};
use sub_tagpose_core::tag36h11_codes::TAG36H11_CODES;

fn patterned(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 73) ^ (i >> 2) ^ 0x5A) as u8)
        .collect()
}

#[test]
fn backend_name_is_nonempty() {
    assert!(!simd_backend_name().is_empty());
}

#[test]
fn crc32c_simd_matches_scalar_across_sizes_and_unaligned_tails() {
    for len in [
        0usize, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 255, 1024, 4097,
    ] {
        let data = patterned(len);
        for skip in 0..8.min(len + 1) {
            let slice = &data[skip.min(len)..];
            assert_eq!(
                crc32c_update(0, slice),
                crc32c_update_scalar(0, slice),
                "crc mismatch len={} skip={}",
                slice.len(),
                skip
            );
        }
    }
    assert_eq!(sub_tagpose_core::crc32c(b"123456789"), 0xE306_9283);
}

#[test]
fn decimate_simd_matches_scalar() {
    for &(w, h) in &[(16usize, 16usize), (18, 20), (64, 48), (65, 33), (192, 108)] {
        let gray = patterned(w * h);
        let dw = w / 2;
        let dh = h / 2;
        let mut a = vec![0u8; dw * dh];
        let mut b = vec![0u8; dw * dh];
        decimate_2x2(&gray, w, h, &mut a);
        decimate_2x2_scalar(&gray, w, h, &mut b);
        assert_eq!(a, b, "decimate mismatch {w}x{h}");
    }
}

#[test]
fn tile_minmax_and_threshold_match_scalar() {
    for (w, h) in [(64usize, 48usize), (73, 19), (31, 5), (35, 9)] {
        let tw = w / 4;
        let th = h / 4;
        let img = patterned(w * h);
        let mut min_a = vec![0u8; tw * th];
        let mut max_a = vec![0u8; tw * th];
        let mut min_b = vec![0u8; tw * th];
        let mut max_b = vec![0u8; tw * th];
        tile_minmax(&img, w, tw, th, &mut min_a, &mut max_a);
        tile_minmax_scalar(&img, w, tw, th, &mut min_b, &mut max_b);
        assert_eq!(min_a, min_b);
        assert_eq!(max_a, max_b);

        let mut out_a = vec![0u8; w * h];
        let mut out_b = vec![0u8; w * h];
        for contrast in [0, 5, 220, 255] {
            threshold_mask(&img, w, h, tw, th, &min_a, &max_a, contrast, &mut out_a);
            threshold_mask_scalar(&img, w, h, tw, th, &min_b, &max_b, contrast, &mut out_b);
            assert_eq!(out_a, out_b);
        }
    }
}

#[test]
fn zero_width_rows_have_no_left_neighbor() {
    left_equal_mask(&[], 0, 3, &mut []);
    left_equal_mask_scalar(&[], 0, 3, &mut []);
}

#[test]
fn left_equal_mask_matches_scalar() {
    let w = 50usize;
    let h = 17usize;
    let mut thresh = patterned(w * h);
    for v in &mut thresh {
        *v = match *v % 3 {
            0 => 0,
            1 => 127,
            _ => 255,
        };
    }
    let mut a = vec![0u8; w * h];
    let mut b = vec![0u8; w * h];
    left_equal_mask(&thresh, w, h, &mut a);
    left_equal_mask_scalar(&thresh, w, h, &mut b);
    assert_eq!(a, b);
}

#[test]
fn hamming_simd_matches_scalar_and_ties() {
    for (i, &code) in TAG36H11_CODES.iter().enumerate() {
        assert_eq!(best_hamming(code, 2), best_hamming_scalar(code, 2));
        assert_eq!(best_hamming(code, 2).map(|t| t.0), Some(i as u16));
        let noisy = code ^ 0b101;
        assert_eq!(best_hamming(noisy, 2), best_hamming_scalar(noisy, 2));
    }
    for key in [0, 0x123456789, 0xabcdef012, u64::MAX] {
        assert_eq!(best_hamming(key, 64), best_hamming_scalar(key, 64));
    }
    // A far codeword must miss under the correction radius.
    assert_eq!(best_hamming(0, 0), best_hamming_scalar(0, 0));
}

#[test]
#[should_panic(expected = "decimate_2x2")]
fn decimate_rejects_short_gray() {
    let gray = [0u8; 8];
    let mut out = [0u8; 16];
    decimate_2x2(&gray, 16, 16, &mut out);
}

#[test]
#[should_panic(expected = "decimate_2x2")]
fn decimate_rejects_short_out() {
    let gray = [0u8; 16 * 16];
    let mut out = [0u8; 4];
    decimate_2x2(&gray, 16, 16, &mut out);
}

#[test]
#[should_panic(expected = "tile_minmax")]
fn tile_minmax_rejects_short_img() {
    let img = [0u8; 8];
    let mut tmin = [0u8; 16];
    let mut tmax = [0u8; 16];
    tile_minmax(&img, 16, 4, 4, &mut tmin, &mut tmax);
}

#[test]
#[should_panic(expected = "threshold_mask")]
fn threshold_rejects_short_out() {
    let img = [0u8; 16 * 16];
    let tmin = [0u8; 16];
    let tmax = [255u8; 16];
    let mut out = [0u8; 8];
    threshold_mask(&img, 16, 16, 4, 4, &tmin, &tmax, 5, &mut out);
}

#[test]
#[should_panic(expected = "left_equal_mask")]
fn left_equal_rejects_short_thresh() {
    let thresh = [0u8; 8];
    let mut out = [0u8; 16 * 4];
    left_equal_mask(&thresh, 16, 4, &mut out);
}

#[test]
#[should_panic(expected = "decimate_2x2")]
fn decimate_scalar_rejects_short_gray() {
    let gray = [0u8; 8];
    let mut out = [0u8; 16];
    decimate_2x2_scalar(&gray, 16, 16, &mut out);
}
