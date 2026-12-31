/*
 * SubTagPose C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubTagPose contributors
 * License: MITNC-1.1 (see LICENSE)
 */

#ifndef SUB_TAGPOSE_H
#define SUB_TAGPOSE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_TAGPOSE_VERSION_MAJOR 0
#define SUB_TAGPOSE_VERSION_MINOR 2
#define SUB_TAGPOSE_VERSION_PATCH 0
#define SUB_TAGPOSE_VERSION_STRING "0.2.0"

#define SUB_TAGPOSE_OK 0
#define SUB_TAGPOSE_ERR_NULL -1
#define SUB_TAGPOSE_ERR_ARG -2
#define SUB_TAGPOSE_ERR_CODEC -3
#define SUB_TAGPOSE_ERR_MATH -4
#define SUB_TAGPOSE_ERR_PANIC -5

typedef struct SubTagDetector SubTagDetector;

typedef struct SubTagDetection {
    uint16_t id;
    uint8_t hamming;
    uint8_t reserved;
    float decision_margin;
    float corners_px[4][2];
} SubTagDetection;

typedef struct SubTagIntrinsics {
    double fx;
    double fy;
    double cx;
    double cy;
    uint32_t width;
    uint32_t height;
} SubTagIntrinsics;

typedef struct SubTagPose {
    float t_m[3];
    float q_xyzw[4];
    float reproj_rmse_px;
    float pose_error_ratio;
    bool ambiguous;
} SubTagPose;

typedef struct SubTagCorrespondence {
    float src_m[3];
    float dst_m[3];
    float weight;
} SubTagCorrespondence;

typedef struct SubTagAlignFit {
    float t_m[3];
    float q_xyzw[4];
    float rms_mm;
    uint16_t inlier_count;
    uint8_t rank;
    uint8_t iterations;
} SubTagAlignFit;

typedef struct SubTagBundleInfo {
    uint8_t family_id;
    uint8_t bits_corrected;
    uint16_t reserved;
    uint32_t image_width;
    uint32_t image_height;
    uint32_t tag_count;
    uint64_t timestamp_ns;
    float tag_size_mm;
    bool has_poses;
    bool has_alignment;
    bool has_covariance;
} SubTagBundleInfo;

const char *sub_tagpose_version(void);
const char *sub_tagpose_last_error(void);

/* Caller contract: `family_id` is a known tag family. Returns NULL on error. */
SubTagDetector *sub_tagpose_detector_new(uint8_t family_id, uint8_t bits_corrected, uint8_t decimate, uint8_t min_contrast);
/* Caller contract: `det` is NULL or a pointer from `sub_tagpose_detector_new`. */
void sub_tagpose_detector_free(SubTagDetector *det);

/*
 * Caller contract:
 * - `det` comes from `sub_tagpose_detector_new`.
 * - `gray` is non-NULL, aligned for `uint8_t`, and readable for `width * height` bytes.
 * - `width * height` must not overflow and the byte length must be `<= PTRDIFF_MAX`.
 * - `out_ptr` and `out_len` are writable.
 * - On success with `*out_len > 0`, free `*out_ptr` with `sub_tagpose_free`.
 */
int32_t sub_tagpose_detect_gray(
    SubTagDetector *det,
    const uint8_t *gray,
    uint32_t width,
    uint32_t height,
    SubTagDetection **out_ptr,
    size_t *out_len
);

/*
 * Caller contract: `corners_px` holds 4 aligned `[x, y]` pairs. `intrinsics` and
 * `out_pose` are aligned, non-NULL, and valid for their types.
 */
int32_t sub_tagpose_solve_pose(
    const float corners_px[4][2],
    double tag_size_m,
    const SubTagIntrinsics *intrinsics,
    SubTagPose *out_pose
);

/*
 * Caller contract: `corrs` is aligned and readable for `count` records.
 * `count * sizeof(SubTagCorrespondence)` must be `<= PTRDIFF_MAX`.
 * `out_fit` is aligned and writable.
 */
int32_t sub_tagpose_align_se3(
    const SubTagCorrespondence *corrs,
    size_t count,
    float huber_delta_m,
    SubTagAlignFit *out_fit
);

/*
 * Caller contract: `bytes` is readable for `len` bytes and `len <= PTRDIFF_MAX`.
 * On success with detections, free `*out_dets` with `sub_tagpose_free`.
 */
int32_t sub_tagpose_decode_tgp1(
    const uint8_t *bytes,
    size_t len,
    SubTagBundleInfo *out_info,
    SubTagDetection **out_dets,
    size_t *out_det_len
);

/*
 * Caller contract: `ptr` and `len` match an allocation returned by this library.
 * Pass `elem_size = sizeof(SubTagDetection)`. A mismatched `elem_size` still
 * frees a valid library allocation so the buffer cannot leak.
 */
void sub_tagpose_free(void *ptr, size_t len, size_t elem_size);

#ifdef __cplusplus
}
#endif

#endif
