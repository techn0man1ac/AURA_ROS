/* Harness around the patched copy of the original Hello_AURA.c.
 * Dumps its internal results to files so they can be compared with aura_core.c.
 * Build: see Makefile (target test). Not part of the flight build.
 *
 * Usage: orig_harness <image.raw> <width> <height> <out_dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

unsigned char *aura_test_img;
volatile unsigned char aura_test_thr;
volatile unsigned char aura_test_lsr = 0x20; /* THRE set: transmitter always ready, no RX data */

static unsigned char *tx_buf;
static size_t tx_len, tx_cap;

void aura_test_tx(unsigned char b)
{
  if (tx_len == tx_cap) {
    tx_cap = tx_cap ? tx_cap * 2 : (1u << 20);
    tx_buf = (unsigned char *)realloc(tx_buf, tx_cap);
    if (!tx_buf) { perror("realloc"); exit(2); }
  }
  tx_buf[tx_len++] = b;
}

#include "orig_patched.c"

static const char *outdir;

static void dump(const char *name, const void *p, size_t n)
{
  char path[1024];
  FILE *f;
  snprintf(path, sizeof path, "%s/%s", outdir, name);
  f = fopen(path, "wb");
  if (!f) { perror(path); exit(2); }
  if (n) fwrite(p, 1, n, f);
  fclose(f);
}

static void reset_tx(void) { tx_len = 0; }

static unsigned int word_at(size_t off)
{
  return ((unsigned int)tx_buf[off] << 24) | ((unsigned int)tx_buf[off + 1] << 16) |
         ((unsigned int)tx_buf[off + 2] << 8) | (unsigned int)tx_buf[off + 3];
}

int main(int argc, char **argv)
{
  FILE *f;
  size_t got;
  unsigned char *img;
  unsigned int i;
  int row, col;
  char name[64];
  unsigned short lm16[TOP_N_L1 * 4];
  static const unsigned int gates[3] = {250, 100, 400};
  int g;
  FILE *meta;
  char path[1024];

  if (argc < 5) { fprintf(stderr, "usage: %s image.raw W H outdir\n", argv[0]); return 2; }
  if (atoi(argv[2]) != IMG_WIDTH || atoi(argv[3]) != IMG_HEIGHT) {
    fprintf(stderr, "harness was built for %dx%d\n", IMG_WIDTH, IMG_HEIGHT);
    return 2;
  }
  outdir = argv[4];

  img = (unsigned char *)malloc((size_t)IMG_WIDTH * IMG_HEIGHT);
  f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 2; }
  got = fread(img, 1, (size_t)IMG_WIDTH * IMG_HEIGHT, f);
  fclose(f);
  if (got != (size_t)IMG_WIDTH * IMG_HEIGHT) { fprintf(stderr, "short image\n"); return 2; }
  aura_test_img = img;

  snprintf(path, sizeof path, "%s/meta.txt", outdir);
  meta = fopen(path, "w");
  if (!meta) { perror(path); return 2; }

  /* ---- L1 first: it fills landmarks[] with the Top-1000 bank ---- */
  reset_tx();
  send_l1_cloud();
  fprintf(meta, "len_l1 %zu\n", tx_len);
  dump("l1.bin", tx_buf, tx_len);
  fprintf(meta, "landmark_count %u\n", landmark_count);
  for (i = 0; i < landmark_count; ++i) {
    lm16[i * 4 + 0] = landmarks[i].x;
    lm16[i * 4 + 1] = landmarks[i].y;
    lm16[i * 4 + 2] = landmarks[i].score_full;
    lm16[i * 4 + 3] = landmarks[i].gradient_angle;
  }
  dump("landmarks.u16", lm16, landmark_count * 4 * sizeof(unsigned short));

  /* ---- L0 ---- */
  reset_tx();
  send_l0_cloud();
  fprintf(meta, "len_l0 %zu\n", tx_len);
  dump("l0.bin", tx_buf, tx_len);

  /* ---- L2 (entropy + compare stats) ---- */
  reset_tx();
  send_l2_entropy();
  fprintf(meta, "len_l2 %zu\n", tx_len);
  dump("l2.bin", tx_buf, tx_len);
  fprintf(meta, "entropy_cols %d\nentropy_rows %d\nentropy_block %d\n",
          entropy_cache_cols, entropy_cache_rows, entropy_cache_block_size);
  {
    unsigned char *dense = (unsigned char *)malloc((size_t)entropy_cache_cols * entropy_cache_rows);
    unsigned char *densem = (unsigned char *)malloc((size_t)entropy_cache_cols * entropy_cache_rows);
    for (row = 0; row < entropy_cache_rows; ++row)
      for (col = 0; col < entropy_cache_cols; ++col) {
        dense[row * entropy_cache_cols + col] = entropy_x10_cache[row * MAX_ROI_GRID + col];
        densem[row * entropy_cache_cols + col] = block_mean_cache[row * MAX_ROI_GRID + col];
      }
    dump("ent_x10.u8", dense, (size_t)entropy_cache_cols * entropy_cache_rows);
    dump("mean.u8", densem, (size_t)entropy_cache_cols * entropy_cache_rows);
    /* top-10% mask left in block_seen by send_l2_compare_stats() */
    for (row = 0; row < entropy_cache_rows; ++row)
      for (col = 0; col < entropy_cache_cols; ++col)
        dense[row * entropy_cache_cols + col] = block_seen[row * MAX_ROI_GRID + col];
    dump("top10.u8", dense, (size_t)entropy_cache_cols * entropy_cache_rows);
    free(dense);
    free(densem);
  }
  /* last 16 bytes of L2 = D7 word, D8 word, D9 word, FE trailer */
  fprintf(meta, "cmp_top10 %u\ncmp_overlap %u\ncmp_hits %u\n",
          word_at(tx_len - 16) & 0xFFFFu, word_at(tx_len - 12) & 0xFFFFu, word_at(tx_len - 8) & 0xFFFFu);

  /* ---- L3 for several gates ---- */
  for (g = 0; g < 3; ++g) {
    unsigned int cnt;
    current_entropy_threshold_x100 = (unsigned short)gates[g];
    reset_tx();
    send_l3_roi_image();
    cnt = word_at(8) & 0xFFFFu; /* third header word: MARKER_L3_COUNT | selected_count */
    fprintf(meta, "len_l3_%u %zu\ncount_l3_%u %u\n", gates[g], tx_len, gates[g], cnt);
    {
      unsigned short *sel = (unsigned short *)malloc(cnt * sizeof(unsigned short) + 2);
      /* transmission order = reverse of sorted_indices; store dense index of each, in send order */
      for (i = 0; i < cnt; ++i) {
        unsigned int idx = sorted_indices[cnt - 1 - i];
        int r = (int)idx / MAX_ROI_GRID;
        int c = (int)idx - r * MAX_ROI_GRID;
        sel[i] = (unsigned short)(r * entropy_cache_cols + c);
      }
      snprintf(name, sizeof name, "l3_%u.sel", gates[g]);
      dump(name, sel, cnt * sizeof(unsigned short));
      free(sel);
    }
  }
  current_entropy_threshold_x100 = 250;

  /* ---- L4 (length only) ---- */
  reset_tx();
  send_full_image();
  fprintf(meta, "len_l4 %zu\n", tx_len);

  fclose(meta);
  free(img);
  return 0;
}
