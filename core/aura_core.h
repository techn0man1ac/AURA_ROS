/*
 * aura_core.h - platform-independent core of AURA (derived from Hello_AURA.c v0.3)
 *
 * What changed relative to the flight file:
 *   - the frame is passed in with aura_set_frame() instead of the fixed address 0x40600000;
 *   - width/height are run-time values instead of the 1020x1020 macros;
 *   - no UART, no telecommand parser, no main(): this file only computes.
 *     Serialisation (L0..L4 wire words) stays in the platform layer.
 *   - capacity is checked and reported (AURA_ERR_TOO_LARGE) instead of the grid being
 *     silently truncated (the flight file stops at CLOUD_MAX_GRID=128 cells, i.e. x > ~1032 px).
 *
 * What did NOT change: the integer arithmetic. At 1020x1020 with default configuration
 * the outputs are bit-identical to Hello_AURA.c (see tests/test_equivalence.py).
 *
 * Same constraints as the flight code: no malloc, no floating point, no libc.
 * MIT License, as the rest of AURA.
 */
#ifndef AURA_CORE_H
#define AURA_CORE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Static capacity. Flight defaults are kept; override with -D for larger frames. */
#ifndef AURA_CLOUD_MAX_GRID
#define AURA_CLOUD_MAX_GRID 128   /* candidate cells per side: covers 2*arm + 8*128 px  */
#endif
#ifndef AURA_MAX_ROI_GRID
#define AURA_MAX_ROI_GRID   256   /* entropy blocks per side: 4096 px at 16 px blocks   */
#endif

#define AURA_TOP_N_L0   100
#define AURA_TOP_N_L1   1000
#define AURA_SCORE_MAX  510       /* |255-0| + |255-0| */
#define AURA_BLOCK_MAX  16        /* log2 table covers <= 256 pixels per block          */

#define AURA_OK            0
#define AURA_ERR_ARG      (-1)
#define AURA_ERR_TOO_LARGE (-2)

typedef struct {
  unsigned short x;       /* column, pixels */
  unsigned short y;       /* row, pixels */
  unsigned short score;   /* |dv| + |dh|, 0..510 */
  unsigned short angle;   /* tangent sector 0..15 (22.5 deg each) */
} aura_landmark_t;

typedef struct {
  int cloud_step;         /* candidate lattice stride, px      (flight: 8)  */
  int cloud_arm;          /* half length of the cross stencil, also border margin (flight: 8) */
  int cloud_threshold;    /* gradient noise cut-off            (flight: 45) */
  int cloud_exact_top;    /* 0 = flight behaviour (default). With more candidates than requested, the
                             flight code takes the first `requested` candidates in RASTER order among those
                             with score >= cut-off, so a strictly stronger landmark that comes later in
                             raster order can be lost to a weaker one at the cut-off score.
                             1 = keep every landmark with score > cut-off and fill the rest with the
                             first landmarks at the cut-off score (output stays in raster order). */
} aura_config_t;

void aura_config_default(aura_config_t *cfg);
int  aura_configure(const aura_config_t *cfg);

/* Point the core at a frame (8-bit, row-major, tightly packed, width*height bytes).
 * The buffer is NOT copied: keep it alive and unchanged until the next aura_set_frame(). */
int  aura_set_frame(const unsigned char *img, int width, int height);

/* Configuration + frame atomically (use this when the frame size can change at run time).
 * On any error nothing is modified. */
int  aura_setup(const aura_config_t *cfg, const unsigned char *img, int width, int height);

int  aura_cloud_max_grid(void);
int  aura_max_roi_grid(void);

/* --- landmarks (flight: collect_top_landmarks) ---------------------------------------
 * Fills `out` with up to min(top_n, 1000, out_cap) landmarks and returns the count.
 * Order is raster order of the lattice, NOT descending score. Ties at the cut-off score
 * are resolved by raster order (same as flight). */
unsigned int aura_landmarks(unsigned int top_n, aura_landmark_t *out, unsigned int out_cap);

/* Diagnostic: copy the lattice score grid of the last aura_landmarks() call (dense gw*gh). */
int  aura_score_grid(unsigned short *out, unsigned int out_cap, int *gw, int *gh);

/* --- block entropy (flight: compute_entropy_cache) ------------------------------------
 * ent_x10[row*cols+col] = round(entropy_bits_per_pixel * 10), 0..80.  mean may be NULL. */
int  aura_entropy_grid(int block, unsigned char *ent_x10, unsigned char *mean,
                       int *cols, int *rows);

/* Top `percent` % blocks by entropy (flight: build_top10_entropy_mask with percent=10).
 * mask_out dense cols*rows, returns number of marked blocks. */
unsigned int aura_top_mask(const unsigned char *ent_x10, int cols, int rows,
                           unsigned int percent, unsigned char *mask_out);

/* Landmark / entropy cross-check (flight: send_l2_compare_stats, without the UART). */
void aura_compare_stats(const unsigned char *top_mask, int cols, int rows, int block,
                        const aura_landmark_t *lm, unsigned int n,
                        unsigned int *overlap_blocks, unsigned int *landmark_hits);

/* L3 selection exactly as flight (build_roi_mask_union_mode + build_l3_priority_order filter).
 * union_out (optional): A U B before the final entropy filter.
 * sel_out: blocks that L3 would transmit. Returns their count. */
unsigned int aura_l3_select(const unsigned char *ent_x10, int cols, int rows, int block,
                            const aura_landmark_t *lm, unsigned int n,
                            unsigned int gate_x100, int radius_px,
                            unsigned char *union_out, unsigned char *sel_out);

/* Strongest landmarks first, at least `min_dist` px apart (Euclidean), at most `max_out` of them.
 * This is the rule of cv::goodFeaturesToTrack(minDistance): a candidate is dropped when it lies closer
 * than min_dist to a stronger one that was already taken. Equal scores keep the input order.
 * `lm` may hold up to AURA_TOP_N_L1 landmarks (more are ignored). Returns the number written to `out`. */
unsigned int aura_select_spaced(const aura_landmark_t *lm, unsigned int n, int min_dist,
                                unsigned int max_out, aura_landmark_t *out);

#ifdef __cplusplus
}
#endif
#endif /* AURA_CORE_H */
