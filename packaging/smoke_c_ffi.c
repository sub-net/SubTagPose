#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_tagpose.h"

int main(void) {
    const char *ver = sub_tagpose_version();
    if (!ver || strlen(ver) == 0) {
        fprintf(stderr, "empty version string\n");
        return 1;
    }

    SubTagDetector *det = sub_tagpose_detector_new(0, 2, 2, 5);
    if (!det) {
        fprintf(stderr, "detector init failed: %s\n", sub_tagpose_last_error());
        return 1;
    }

    const uint32_t w = 64, h = 64;
    uint8_t *blank = (uint8_t *)calloc((size_t)w * (size_t)h, 1);
    if (!blank) {
        sub_tagpose_detector_free(det);
        return 1;
    }
    memset(blank, 240, (size_t)w * (size_t)h);

    SubTagDetection *dets = NULL;
    size_t det_len = 0;
    int32_t rc = sub_tagpose_detect_gray(det, blank, w, h, &dets, &det_len);
    free(blank);
    if (rc != SUB_TAGPOSE_OK || det_len != 0) {
        fprintf(stderr, "blank detect failed: rc=%d len=%zu err=%s\n", rc, det_len, sub_tagpose_last_error());
        sub_tagpose_free(dets, det_len, sizeof(SubTagDetection));
        sub_tagpose_detector_free(det);
        return 1;
    }
    sub_tagpose_free(dets, det_len, sizeof(SubTagDetection));
    sub_tagpose_detector_free(det);

    /* Planar pose smoke test for a frontal 0.15 m tag at Z = 1.5 m. */
    const SubTagIntrinsics intr = { 1200.0, 1200.0, 960.0, 540.0, 1920u, 1080u };
    const float corners[4][2] = {
        { 900.0f, 480.0f },
        { 1020.0f, 480.0f },
        { 1020.0f, 600.0f },
        { 900.0f, 600.0f }
    };
    SubTagPose pose;
    memset(&pose, 0, sizeof(pose));
    rc = sub_tagpose_solve_pose(corners, 0.15, &intr, &pose);
    if (rc != SUB_TAGPOSE_OK || !(fabsf(pose.t_m[2] - 1.5f) < 0.05f)) {
        fprintf(stderr, "pose solve failed: rc=%d tz=%.4f err=%s\n", rc, pose.t_m[2], sub_tagpose_last_error());
        return 1;
    }

    /* Huber SE(3) alignment smoke test with identity + translation. */
    const SubTagCorrespondence corrs[5] = {
        { { 0.0f, 0.0f, 0.0f }, { 0.2f, -0.1f, 0.3f }, 1.0f },
        { { 1.0f, 0.0f, 0.0f }, { 1.2f, -0.1f, 0.3f }, 1.0f },
        { { 0.0f, 1.0f, 0.0f }, { 0.2f, 0.9f, 0.3f }, 1.0f },
        { { 0.0f, 0.0f, 1.0f }, { 0.2f, -0.1f, 1.3f }, 1.0f },
        { { 1.0f, 1.0f, 0.5f }, { 1.2f, 0.9f, 0.8f }, 1.0f }
    };
    SubTagAlignFit fit;
    memset(&fit, 0, sizeof(fit));
    rc = sub_tagpose_align_se3(corrs, 5, 0.02f, &fit);
    if (rc != SUB_TAGPOSE_OK || fit.rank != 6 || fabsf(fit.t_m[0] - 0.2f) > 0.02f) {
        fprintf(stderr, "align failed: rc=%d rank=%u tx=%.4f err=%s\n", rc, fit.rank, fit.t_m[0], sub_tagpose_last_error());
        return 1;
    }

    /* Null pointer safety check. */
    if (sub_tagpose_solve_pose(NULL, 0.15, &intr, &pose) != SUB_TAGPOSE_ERR_NULL) {
        fprintf(stderr, "expected ERR_NULL\n");
        return 1;
    }

    printf("smoke_c_ffi ok (SubTagPose %s)\n", ver);
    return 0;
}
