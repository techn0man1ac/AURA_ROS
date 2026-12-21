/* Runs every aura_core API function on many frame sizes/configs under ASan + UBSan.
 * Build: see tests/test_sanitize.py. Exit code != 0 on any API misuse or sanitizer report. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../core/aura_core.h"

static unsigned int rng_state = 12345u;
static unsigned int rnd(void)
{
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return rng_state;
}

static int run_one(int w, int h, int step, int arm, int thr, int expect_ok)
{
  aura_config_t cfg;
  unsigned char *img = (unsigned char *)malloc((size_t)w * h);
  unsigned char *ent, *mean, *top, *uni, *sel;
  aura_landmark_t lm[AURA_TOP_N_L1];
  int cols = 0, rows = 0, rc, i, block;
  unsigned int n, ov, hits;

  for (i = 0; i < w * h; ++i) img[i] = (unsigned char)((rnd() >> 7) & 0xFF);
  /* add some smooth structure so that NMS sees real maxima, not only noise */
  for (i = 0; i < w * h; ++i) img[i] = (unsigned char)((img[i] / 4) + (((i % w) / 7 + (i / w) / 5) & 1) * 120);

  aura_config_default(&cfg);                       /* every field defined, also cloud_exact_top */
  cfg.cloud_step = step; cfg.cloud_arm = arm; cfg.cloud_threshold = thr;
  cfg.cloud_exact_top = (w + h + step) & 1;       /* exercise both selection modes */
  rc = aura_configure(&cfg);
  if (rc != AURA_OK) { printf("  configure failed rc=%d\n", rc); free(img); return expect_ok ? 1 : 0; }
  rc = aura_set_frame(img, w, h);
  if (rc != AURA_OK) {
    printf("  %4dx%-4d step=%d arm=%d thr=%d -> set_frame rc=%d (%s)\n", w, h, step, arm, thr, rc,
           expect_ok ? "UNEXPECTED" : "expected refusal");
    free(img);
    return expect_ok ? 1 : 0;
  }
  if (!expect_ok) { printf("  %dx%d should have been refused\n", w, h); free(img); return 1; }

  n = aura_landmarks(AURA_TOP_N_L1, lm, AURA_TOP_N_L1);
  {
    unsigned short *sg = (unsigned short *)malloc(sizeof(unsigned short) * AURA_CLOUD_MAX_GRID * AURA_CLOUD_MAX_GRID);
    int gw, gh;
    if (aura_score_grid(sg, AURA_CLOUD_MAX_GRID * AURA_CLOUD_MAX_GRID, &gw, &gh) != AURA_OK) { free(sg); free(img); return 1; }
    free(sg);
  }
  for (i = 0; i < (int)n; ++i)
    if (lm[i].x >= w || lm[i].y >= h) { printf("  landmark outside frame\n"); free(img); return 1; }

  {
    static const int dists[] = {0, 1, 8, 40, 30000, -5};
    static const unsigned int caps[] = {1, 100, AURA_TOP_N_L1};
    aura_landmark_t sp[AURA_TOP_N_L1];
    size_t di, ci;
    for (di = 0; di < sizeof dists / sizeof dists[0]; ++di)
      for (ci = 0; ci < sizeof caps / sizeof caps[0]; ++ci) {
        unsigned int k = aura_select_spaced(lm, n, dists[di], caps[ci], sp);
        unsigned int a, b;
        if (k > caps[ci] || k > n) { printf("  select_spaced returned too many\n"); free(img); return 1; }
        for (a = 0; a < k; ++a)
          for (b = 0; b < a; ++b) {
            int dx = (int)sp[a].x - (int)sp[b].x, dy = (int)sp[a].y - (int)sp[b].y;
            int md = dists[di] < 0 ? 0 : dists[di];
            if (dx * dx + dy * dy < md * md) { printf("  select_spaced: two points closer than %d\n", md); free(img); return 1; }
          }
      }
    if (aura_select_spaced(0, n, 8, 10, sp) != 0 || aura_select_spaced(lm, 0, 8, 10, sp) != 0) { free(img); return 1; }
  }

  for (block = 4; block <= 16; block *= 2) {
    ent = (unsigned char *)malloc(AURA_MAX_ROI_GRID * AURA_MAX_ROI_GRID);
    mean = (unsigned char *)malloc(AURA_MAX_ROI_GRID * AURA_MAX_ROI_GRID);
    top = (unsigned char *)malloc(AURA_MAX_ROI_GRID * AURA_MAX_ROI_GRID);
    uni = (unsigned char *)malloc(AURA_MAX_ROI_GRID * AURA_MAX_ROI_GRID);
    sel = (unsigned char *)malloc(AURA_MAX_ROI_GRID * AURA_MAX_ROI_GRID);
    rc = aura_entropy_grid(block, ent, mean, &cols, &rows);
    if (rc == AURA_ERR_TOO_LARGE) { printf("  block %d: too large (ok, refused)\n", block); }
    else if (rc != AURA_OK) { printf("  entropy rc=%d\n", rc); return 1; }
    else {
      aura_top_mask(ent, cols, rows, 10, top);
      aura_compare_stats(top, cols, rows, block, lm, n, &ov, &hits);
      aura_l3_select(ent, cols, rows, block, lm, n, 250, 8, uni, sel);
    }
    free(ent); free(mean); free(top); free(uni); free(sel);
  }
  printf("  %4dx%-4d step=%d arm=%d thr=%d -> %u landmarks, grid %dx%d blocks(4px)\n", w, h, step, arm, thr, n, cols, rows);
  free(img);
  return 0;
}

int main(void)
{
  int fails = 0;
  /* sizes used by the simulator (320x240), the real nav cam (1280x960), the flight frame, odd sizes */
  static const int sizes[][2] = {{320,240},{160,120},{640,480},{1020,1020},{1280,960},{1021,777},{1920,1080},{17,17},{33,40},{97,23}};
  static const int cfgs[][3] = {{8,8,45},{4,4,45},{3,3,30},{2,2,20},{8,4,45}};
  size_t a, b;
  for (a = 0; a < sizeof sizes / sizeof sizes[0]; ++a)
    for (b = 0; b < sizeof cfgs / sizeof cfgs[0]; ++b) {
      int w = sizes[a][0], h = sizes[a][1];
      int ok = 1;
      /* frames wider than the compiled capacity must be refused, not truncated */
      {
        int gw = 0, x;
        for (x = cfgs[b][1]; x < w - cfgs[b][1]; x += cfgs[b][0]) ++gw;
        if (gw > AURA_CLOUD_MAX_GRID) ok = 0;
        if (w <= 2 * cfgs[b][1] || h <= 2 * cfgs[b][1]) ok = 0;
        {
          int gh = 0, y;
          for (y = cfgs[b][1]; y < h - cfgs[b][1]; y += cfgs[b][0]) ++gh;
          if (gh > AURA_CLOUD_MAX_GRID) ok = 0;
        }
      }
      fails += run_one(w, h, cfgs[b][0], cfgs[b][1], cfgs[b][2], ok);
    }
  /* invalid arguments */
  {
    aura_config_t bad = {0, 8, 45, 0};
    if (aura_configure(&bad) == AURA_OK) { printf("  step=0 accepted\n"); ++fails; }
    if (aura_set_frame(0, 10, 10) == AURA_OK) { printf("  null frame accepted\n"); ++fails; }
  }
  printf(fails ? "SANITIZE RUN: %d PROBLEMS\n" : "SANITIZE RUN: clean (%d problems)\n", fails);
  return fails ? 1 : 0;
}
