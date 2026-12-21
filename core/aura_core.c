/*
 * aura_core.c - platform-independent core of AURA (derived from Hello_AURA.c v0.3)
 * See aura_core.h for what was changed. MIT License.
 */
#include "aura_core.h"

/* ------------------------------------------------------------------------- */
/* State (static, no heap)                                                   */
/* ------------------------------------------------------------------------- */

static const unsigned char *g_img = 0;
static int g_w = 0;
static int g_h = 0;
static aura_config_t g_cfg = { 8, 8, 45, 0 };

static unsigned short cloud_score_grid[AURA_CLOUD_MAX_GRID * AURA_CLOUD_MAX_GRID];
static unsigned int   score_histogram[AURA_SCORE_MAX + 1];   /* unsigned int: a grid larger than 256x256 can have > 65535 peaks */
static aura_landmark_t landmarks[AURA_TOP_N_L1];
static int last_grid_w = 0;
static int last_grid_h = 0;

static unsigned short entropy_histogram[256];
static unsigned char  entropy_used_bins[256];
static unsigned char  presence_mask[AURA_MAX_ROI_GRID * AURA_MAX_ROI_GRID];

/* Precomputed base-2 logarithm lookup table scaled by 256 (Q8): log2(x) * 256 */
static const unsigned short log2_q8[257] = {
  0, 0, 256, 406, 512, 594, 662, 719, 768, 812, 850, 886, 918, 947, 975, 1000,
  1024, 1046, 1068, 1087, 1106, 1124, 1142, 1158, 1174, 1189, 1203, 1217, 1231, 1244, 1256, 1268,
  1280, 1291, 1302, 1313, 1324, 1334, 1343, 1353, 1362, 1372, 1380, 1389, 1398, 1406, 1414, 1422,
  1430, 1437, 1445, 1452, 1459, 1466, 1473, 1480, 1487, 1493, 1500, 1506, 1512, 1518, 1524, 1530,
  1536, 1542, 1547, 1553, 1558, 1564, 1569, 1574, 1580, 1585, 1590, 1595, 1599, 1604, 1609, 1614,
  1618, 1623, 1628, 1632, 1636, 1641, 1645, 1649, 1654, 1658, 1662, 1666, 1670, 1674, 1678, 1682,
  1686, 1690, 1693, 1697, 1701, 1705, 1708, 1712, 1715, 1719, 1722, 1726, 1729, 1733, 1736, 1739,
  1743, 1746, 1749, 1752, 1756, 1759, 1762, 1765, 1768, 1771, 1774, 1777, 1780, 1783, 1786, 1789,
  1792, 1795, 1798, 1801, 1803, 1806, 1809, 1812, 1814, 1817, 1820, 1822, 1825, 1828, 1830, 1833,
  1836, 1838, 1841, 1843, 1846, 1848, 1851, 1853, 1855, 1858, 1860, 1863, 1865, 1867, 1870, 1872,
  1874, 1877, 1879, 1881, 1884, 1886, 1888, 1890, 1892, 1895, 1897, 1899, 1901, 1903, 1905, 1908,
  1910, 1912, 1914, 1916, 1918, 1920, 1922, 1924, 1926, 1928, 1930, 1932, 1934, 1936, 1938, 1940,
  1942, 1944, 1946, 1947, 1949, 1951, 1953, 1955, 1957, 1959, 1961, 1962, 1964, 1966, 1968, 1970,
  1971, 1973, 1975, 1977, 1978, 1980, 1982, 1984, 1985, 1987, 1989, 1990, 1992, 1994, 1995, 1997,
  1999, 2000, 2002, 2004, 2005, 2007, 2008, 2010, 2012, 2013, 2015, 2016, 2018, 2020, 2021, 2023,
  2024, 2026, 2027, 2029, 2030, 2032, 2033, 2035, 2036, 2038, 2039, 2041, 2042, 2044, 2045, 2047,
  2048,
};

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

static unsigned int abs_int(int v)
{
  return (unsigned int)(v < 0 ? -v : v);
}

static int ceil_div_int(int a, int b)
{
  return (a + b - 1) / b;
}

static void cloud_grid_dims(int *gw, int *gh)
{
  int x, y, w = 0, h = 0;
  const int m = g_cfg.cloud_arm;
  const int s = g_cfg.cloud_step;
  for (y = m; y < g_h - m; y += s) ++h;
  for (x = m; x < g_w - m; x += s) ++w;
  *gw = w;
  *gh = h;
}

/* Capacity check shared by aura_configure() and aura_set_frame(). */
static int validate(void)
{
  int gw, gh;
  if (g_cfg.cloud_step < 1 || g_cfg.cloud_arm < 1 || g_cfg.cloud_threshold < 0)
    return AURA_ERR_ARG;
  if (!g_img) return AURA_OK;
  if (g_w <= 2 * g_cfg.cloud_arm || g_h <= 2 * g_cfg.cloud_arm) return AURA_ERR_ARG;
  cloud_grid_dims(&gw, &gh);
  if (gw > AURA_CLOUD_MAX_GRID || gh > AURA_CLOUD_MAX_GRID) return AURA_ERR_TOO_LARGE;
  return AURA_OK;
}

/* ------------------------------------------------------------------------- */
/* Public: configuration and frame                                           */
/* ------------------------------------------------------------------------- */

void aura_config_default(aura_config_t *cfg)
{
  cfg->cloud_step = 8;
  cfg->cloud_arm = 8;
  cfg->cloud_threshold = 45;
  cfg->cloud_exact_top = 0;
}

int aura_configure(const aura_config_t *cfg)
{
  aura_config_t old = g_cfg;
  int rc;
  if (!cfg) return AURA_ERR_ARG;
  g_cfg = *cfg;
  rc = validate();
  if (rc != AURA_OK) g_cfg = old;
  return rc;
}

int aura_set_frame(const unsigned char *img, int width, int height)
{
  const unsigned char *old_img = g_img;
  int old_w = g_w, old_h = g_h, rc;
  if (!img || width < 1 || height < 1) return AURA_ERR_ARG;
  g_img = img;
  g_w = width;
  g_h = height;
  rc = validate();
  if (rc != AURA_OK) {
    g_img = old_img;
    g_w = old_w;
    g_h = old_h;
  } else {
    last_grid_w = 0;                          /* the score grid of the previous frame is no longer valid */
    last_grid_h = 0;
  }
  return rc;
}

/* Configuration and frame in one step. Needed when the frame size changes: aura_configure() on
 * its own is checked against the CURRENT frame and aura_set_frame() against the CURRENT
 * configuration, so a switch such as 1280x960/step 10 -> 320x240/step 3 fails in either order.
 * On failure nothing changes. */
int aura_setup(const aura_config_t *cfg, const unsigned char *img, int width, int height)
{
  aura_config_t old_cfg = g_cfg;
  const unsigned char *old_img = g_img;
  int old_w = g_w, old_h = g_h, rc;
  if (!cfg || !img || width < 1 || height < 1) return AURA_ERR_ARG;
  g_cfg = *cfg;
  g_img = img;
  g_w = width;
  g_h = height;
  rc = validate();
  if (rc != AURA_OK) {
    g_cfg = old_cfg;
    g_img = old_img;
    g_w = old_w;
    g_h = old_h;
  } else {
    last_grid_w = 0;
    last_grid_h = 0;
  }
  return rc;
}

int aura_cloud_max_grid(void) { return AURA_CLOUD_MAX_GRID; }
int aura_max_roi_grid(void)   { return AURA_MAX_ROI_GRID; }

/* ------------------------------------------------------------------------- */
/* Landmarks: cross-difference + 4-bit tangent sector + 3x3 NMS + histogram cut */
/* ------------------------------------------------------------------------- */

static unsigned int contrast_score_at(int x, int y, unsigned char *angle_out)
{
  const unsigned char *img = g_img;
  const int arm = g_cfg.cloud_arm;

  /* Cross displacement stencil with +/- arm pixel arms */
  int p_top   = img[(y - arm) * g_w + x];
  int p_down  = img[(y + arm) * g_w + x];
  int p_left  = img[y * g_w + (x - arm)];
  int p_right = img[y * g_w + (x + arm)];

  int dv = p_top - p_down;
  int dh = p_left - p_right;

  unsigned int abs_v = abs_int(dv);
  unsigned int abs_h = abs_int(dh);
  unsigned int score = abs_v + abs_h;

  if (angle_out != 0) {
    if (score == 0) {
      *angle_out = 0;
    } else {
      /* Rotate by +90 deg about the tangent vector: T_x = -dv, T_y = dh */
      int tx = -dv;
      int ty = dh;
      unsigned int atx = abs_int(tx);
      unsigned int aty = abs_int(ty);

      /* Octant (45 deg segment) from the quadrant of the signs */
      int oct;
      if (tx >= 0 && ty >= 0) {
        oct = (atx >= aty) ? 0 : 1;
      } else if (tx < 0 && ty >= 0) {
        oct = (aty >= atx) ? 2 : 3;
      } else if (tx < 0 && ty < 0) {
        oct = (atx >= aty) ? 4 : 5;
      } else {
        oct = (aty >= atx) ? 6 : 7;
      }

      /* Split the octant into 22.5 deg sectors using tan(22.5 deg) ~ 414/1000 */
      int sub;
      if ((oct & 1) == 0) {
        sub = (aty * 1000U >= atx * 414U) ? 1 : 0;
      } else {
        sub = (atx * 1000U <= aty * 414U) ? 1 : 0;
      }

      *angle_out = (unsigned char)((oct * 2 + sub) & 0x0FU);
    }
  }

  return score;
}

static void build_cloud_score_grid(void)
{
  int gx, gy, x, y;
  int grid_w = 0, grid_h = 0;
  const int m = g_cfg.cloud_arm;
  const int s = g_cfg.cloud_step;
  const unsigned int thr = (unsigned int)g_cfg.cloud_threshold;

  for (gx = 0; gx < AURA_CLOUD_MAX_GRID * AURA_CLOUD_MAX_GRID; ++gx) cloud_score_grid[gx] = 0;
  for (gx = 0; gx <= AURA_SCORE_MAX; ++gx) score_histogram[gx] = 0;

  gy = 0;
  for (y = m; y < g_h - m; y += s) {
    if (gy >= AURA_CLOUD_MAX_GRID) break;
    gx = 0;
    for (x = m; x < g_w - m; x += s) {
      unsigned int score;
      if (gx >= AURA_CLOUD_MAX_GRID) break;
      score = contrast_score_at(x, y, 0);
      cloud_score_grid[gy * AURA_CLOUD_MAX_GRID + gx] = (unsigned short)score;
      ++gx;
    }
    grid_w = gx;
    ++gy;
  }
  grid_h = gy;
  last_grid_w = grid_w;
  last_grid_h = grid_h;

  /* 8-connected Non-Maximum Suppression */
  for (gy = 0; gy < grid_h; ++gy) {
    for (gx = 0; gx < grid_w; ++gx) {
      unsigned int score = cloud_score_grid[gy * AURA_CLOUD_MAX_GRID + gx];
      int nx, ny;
      int is_max = 1;
      int has_lower = 0;
      if (score <= thr) continue;

      for (ny = gy - 1; ny <= gy + 1; ++ny) {
        for (nx = gx - 1; nx <= gx + 1; ++nx) {
          unsigned int nscore;
          if (nx < 0 || ny < 0 || nx >= grid_w || ny >= grid_h) continue;
          if (nx == gx && ny == gy) continue;
          nscore = cloud_score_grid[ny * AURA_CLOUD_MAX_GRID + nx];
          if (nscore > score) is_max = 0;
          else if (nscore < score) has_lower = 1;
        }
      }
      if (is_max && has_lower && score <= AURA_SCORE_MAX)
        ++score_histogram[score];
    }
  }
}

static int cloud_grid_cell_is_local_max(int gx, int gy, int grid_w, int grid_h)
{
  unsigned int score = cloud_score_grid[gy * AURA_CLOUD_MAX_GRID + gx];
  int nx, ny;
  int is_max = 1;
  int has_lower = 0;

  if (score <= (unsigned int)g_cfg.cloud_threshold) return 0;

  for (ny = gy - 1; ny <= gy + 1; ++ny) {
    for (nx = gx - 1; nx <= gx + 1; ++nx) {
      unsigned int nscore;
      if (nx < 0 || ny < 0 || nx >= grid_w || ny >= grid_h) continue;
      if (nx == gx && ny == gy) continue;

      nscore = cloud_score_grid[ny * AURA_CLOUD_MAX_GRID + nx];
      if (nscore > score) is_max = 0;
      else if (nscore < score) has_lower = 1;
    }
  }
  return is_max && has_lower;
}

static unsigned int collect_top_landmarks(unsigned int requested)
{
  int gx, gy;
  int grid_w = 0, grid_h = 0;
  unsigned int cumulative = 0;
  int cutoff = g_cfg.cloud_threshold + 1;
  unsigned int out = 0;
  unsigned int tie_slots = 0xFFFFFFFFU;   /* landmarks at the cut-off score that still fit */
  const int m = g_cfg.cloud_arm;
  const int s = g_cfg.cloud_step;

  if (requested > AURA_TOP_N_L1) requested = AURA_TOP_N_L1;
  build_cloud_score_grid();

  cloud_grid_dims(&grid_w, &grid_h);

  /* Find the cut-off score in O(AURA_SCORE_MAX) without sorting */
  for (gy = AURA_SCORE_MAX; gy >= g_cfg.cloud_threshold + 1; --gy) {
    cumulative += score_histogram[gy];
    if (cumulative >= requested) {
      cutoff = gy;
      /* landmarks strictly above the cut-off are fewer than `requested` by construction */
      tie_slots = requested - (cumulative - score_histogram[gy]);
      break;
    }
  }

  for (gy = 0; gy < grid_h && out < requested; ++gy) {
    for (gx = 0; gx < grid_w && out < requested; ++gx) {
      unsigned int score = cloud_score_grid[gy * AURA_CLOUD_MAX_GRID + gx];
      if (!cloud_grid_cell_is_local_max(gx, gy, grid_w, grid_h)) continue;
      if ((int)score < cutoff) continue;
      if (g_cfg.cloud_exact_top && (int)score == cutoff) {
        if (tie_slots == 0) continue;
        --tie_slots;
      }

      {
        unsigned char angle = 0;
        int real_x = m + gx * s;
        int real_y = m + gy * s;
        contrast_score_at(real_x, real_y, &angle);

        landmarks[out].x = (unsigned short)real_x;
        landmarks[out].y = (unsigned short)real_y;
        landmarks[out].score = (unsigned short)score;
        landmarks[out].angle = angle;
        ++out;
      }
    }
  }
  return out;
}

unsigned int aura_landmarks(unsigned int top_n, aura_landmark_t *out, unsigned int out_cap)
{
  unsigned int n, i;
  if (!g_img || !out) return 0;
  n = collect_top_landmarks(top_n);
  if (n > out_cap) n = out_cap;
  for (i = 0; i < n; ++i) out[i] = landmarks[i];
  return n;
}

int aura_score_grid(unsigned short *out, unsigned int out_cap, int *gw, int *gh)
{
  int x, y;
  if (!g_img || !out) return AURA_ERR_ARG;
  if ((unsigned int)(last_grid_w * last_grid_h) > out_cap) return AURA_ERR_ARG;
  for (y = 0; y < last_grid_h; ++y)
    for (x = 0; x < last_grid_w; ++x)
      out[y * last_grid_w + x] = cloud_score_grid[y * AURA_CLOUD_MAX_GRID + x];
  if (gw) *gw = last_grid_w;
  if (gh) *gh = last_grid_h;
  return AURA_OK;
}

/* ------------------------------------------------------------------------- */
/* Block entropy: Q8 fixed point, selective histogram reset                  */
/* ------------------------------------------------------------------------- */

static unsigned int calculate_block_entropy_x100(int x0, int y0, int block_w, int block_h,
                                                 unsigned char *mean_out)
{
  const unsigned char *grayscale_pixels = g_img;
  int used_bins_count = 0;
  int num_pixels = block_w * block_h;
  int y, x;
  unsigned int total_q8 = 0;
  unsigned int log2_num_pixels_q8 = log2_q8[num_pixels];
  unsigned int sum = 0;

  for (y = 0; y < block_h; ++y) {
    unsigned int base = (unsigned int)(y0 + y) * (unsigned int)g_w + (unsigned int)x0;
    for (x = 0; x < block_w; ++x) {
      unsigned int intensity = grayscale_pixels[base + (unsigned int)x];
      if (entropy_histogram[intensity] == 0)
        entropy_used_bins[used_bins_count++] = (unsigned char)intensity;
      ++entropy_histogram[intensity];
      sum += intensity;
    }
  }

  /* H = sum( count * (log2(N) - log2(count)) ) / N */
  for (x = 0; x < used_bins_count; ++x) {
    unsigned int bin = entropy_used_bins[x];
    unsigned int count = entropy_histogram[bin];
    unsigned int delta = log2_num_pixels_q8 - log2_q8[count];
    total_q8 += count * delta;
    entropy_histogram[bin] = 0;
  }

  if (mean_out != 0)
    *mean_out = (unsigned char)((sum + ((unsigned int)num_pixels / 2U)) / (unsigned int)num_pixels);

  return (total_q8 * 100U) / ((unsigned int)num_pixels * 256U);
}

int aura_entropy_grid(int block, unsigned char *ent_x10, unsigned char *mean,
                      int *cols_out, int *rows_out)
{
  int cols, rows, row, col;
  if (!g_img || !ent_x10) return AURA_ERR_ARG;
  if (block < 1 || block > AURA_BLOCK_MAX) return AURA_ERR_ARG;
  cols = ceil_div_int(g_w, block);
  rows = ceil_div_int(g_h, block);
  if (cols > AURA_MAX_ROI_GRID || rows > AURA_MAX_ROI_GRID) return AURA_ERR_TOO_LARGE;

  for (row = 0; row < rows; ++row) {
    for (col = 0; col < cols; ++col) {
      int x0 = col * block;
      int y0 = row * block;
      int bw = (x0 + block > g_w) ? (g_w - x0) : block;
      int bh = (y0 + block > g_h) ? (g_h - y0) : block;
      int index = row * cols + col;
      unsigned char mean_value = 0;
      unsigned int entropy_x100 = calculate_block_entropy_x100(x0, y0, bw, bh, &mean_value);

      ent_x10[index] = (unsigned char)((entropy_x100 + 5U) / 10U);
      if (mean) mean[index] = mean_value;
    }
  }
  if (cols_out) *cols_out = cols;
  if (rows_out) *rows_out = rows;
  return AURA_OK;
}

/* ------------------------------------------------------------------------- */
/* Selection masks                                                           */
/* ------------------------------------------------------------------------- */

unsigned int aura_top_mask(const unsigned char *ent_x10, int cols, int rows,
                           unsigned int percent, unsigned char *mask_out)
{
  unsigned int total_blocks;
  unsigned int target;
  unsigned int hist[81];
  unsigned int selected = 0;
  int level, row, col;

  if (!ent_x10 || !mask_out || cols < 1 || rows < 1 || cols > AURA_MAX_ROI_GRID || rows > AURA_MAX_ROI_GRID)
    return 0;                                 /* invalid arguments: nothing is read or written */
  if (percent > 100U) percent = 100U;
  total_blocks = (unsigned int)(cols * rows);
  target = (total_blocks * percent + 99U) / 100U;

  for (level = 0; level <= 80; ++level) hist[level] = 0;

  for (row = 0; row < rows; ++row) {
    for (col = 0; col < cols; ++col) {
      int index = row * cols + col;
      unsigned int e = ent_x10[index];
      if (e > 80U) e = 80U;
      ++hist[e];
      mask_out[index] = 0;
    }
  }

  for (level = 80; level >= 0 && selected < target; --level) {
    if (hist[level] == 0) continue;
    for (row = 0; row < rows && selected < target; ++row) {
      for (col = 0; col < cols && selected < target; ++col) {
        int index = row * cols + col;
        unsigned int e = ent_x10[index];
        if (e > 80U) e = 80U;                   /* same clamp as in the histogram above */
        if (e == (unsigned int)level) {
          mask_out[index] = 1;
          ++selected;
        }
      }
    }
  }
  return selected;
}

void aura_compare_stats(const unsigned char *top_mask, int cols, int rows, int block,
                        const aura_landmark_t *lm, unsigned int n,
                        unsigned int *overlap_blocks, unsigned int *landmark_hits)
{
  unsigned int i;
  unsigned int overlap = 0, hits = 0;
  int row, col;

  if (overlap_blocks) *overlap_blocks = 0;
  if (landmark_hits) *landmark_hits = 0;
  if (!top_mask || (n > 0 && !lm) || block < 1 || cols < 1 || rows < 1 ||
      cols > AURA_MAX_ROI_GRID || rows > AURA_MAX_ROI_GRID)
    return;                                   /* invalid arguments: nothing is read or written */

  for (i = 0; i < (unsigned int)(cols * rows); ++i) presence_mask[i] = 0;

  for (i = 0; i < n; ++i) {
    int bc = lm[i].x / block;
    int br = lm[i].y / block;
    if (bc >= 0 && br >= 0 && bc < cols && br < rows)
      presence_mask[br * cols + bc] = 1;
  }

  for (row = 0; row < rows; ++row)
    for (col = 0; col < cols; ++col) {
      int index = row * cols + col;
      if (top_mask[index] && presence_mask[index]) ++overlap;
    }

  for (i = 0; i < n; ++i) {
    int bc = lm[i].x / block;
    int br = lm[i].y / block;
    if (bc >= 0 && br >= 0 && bc < cols && br < rows) {
      if (top_mask[br * cols + bc]) ++hits;
    }
  }

  if (overlap_blocks) *overlap_blocks = overlap;
  if (landmark_hits) *landmark_hits = hits;
}

unsigned int aura_l3_select(const unsigned char *ent_x10, int cols, int rows, int block,
                            const aura_landmark_t *lm, unsigned int n,
                            unsigned int gate_x100, int radius_px,
                            unsigned char *union_out, unsigned char *sel_out)
{
  int radius_blocks;
  /* (gate_x100 + 5) / 10 without overflow. A gate above 25.5 bits used to wrap in the (unsigned char)
     cast (2600 -> 4, a gate of 0.4 bit). Entropy never exceeds 8 bits, so 255 selects no block. */
  unsigned int thr10 = gate_x100 / 10U + ((gate_x100 % 10U) >= 5U ? 1U : 0U);
  unsigned char threshold_x10 = (unsigned char)(thr10 > 255U ? 255U : thr10);
  unsigned int i, count = 0;
  int row, col;
  int cells;

  if (!ent_x10 || !sel_out || (n > 0 && !lm) || block < 1 || radius_px < 0 || cols < 1 || rows < 1 ||
      cols > AURA_MAX_ROI_GRID || rows > AURA_MAX_ROI_GRID)
    return 0;                                 /* invalid arguments: nothing is read or written */
  radius_blocks = ceil_div_int(radius_px, block);
  cells = cols * rows;

  /* Use sel_out as the working union mask, then filter in place. */
  for (i = 0; i < (unsigned int)cells; ++i) sel_out[i] = 0;

  /* MASK A: dilation around landmarks */
  for (i = 0; i < n; ++i) {
    int center_col = lm[i].x / block;
    int center_row = lm[i].y / block;
    int dr, dc;
    for (dr = -radius_blocks; dr <= radius_blocks; ++dr) {
      for (dc = -radius_blocks; dc <= radius_blocks; ++dc) {
        int rr = center_row + dr;
        int cc = center_col + dc;
        if (rr < 0 || cc < 0 || rr >= rows || cc >= cols) continue;
        sel_out[rr * cols + cc] = 1;
      }
    }
  }

  /* MASK B: entropy at or above the gate */
  for (row = 0; row < rows; ++row)
    for (col = 0; col < cols; ++col) {
      int index = row * cols + col;
      if (ent_x10[index] >= threshold_x10) sel_out[index] = 1;
    }

  if (union_out)
    for (i = 0; i < (unsigned int)cells; ++i) union_out[i] = sel_out[i];

  /* Final filter of build_l3_priority_order(): block must be in the union AND >= gate */
  for (row = 0; row < rows; ++row)
    for (col = 0; col < cols; ++col) {
      int index = row * cols + col;
      if (sel_out[index] && ent_x10[index] < threshold_x10) sel_out[index] = 0;
      if (sel_out[index]) ++count;
    }
  return count;
}

/* ------------------------------------------------------------------------- */
/* Spaced selection (the rule of cv::goodFeaturesToTrack minDistance)         */
/* ------------------------------------------------------------------------- */

unsigned int aura_select_spaced(const aura_landmark_t *lm, unsigned int n, int min_dist,
                                unsigned int max_out, aura_landmark_t *out)
{
  unsigned short order[AURA_TOP_N_L1];
  unsigned int count[AURA_SCORE_MAX + 2];
  unsigned int i, k = 0;
  int md;

  if (!lm || !out || n == 0 || max_out == 0) return 0;
  if (n > AURA_TOP_N_L1) n = AURA_TOP_N_L1;
  md = min_dist < 0 ? 0 : (min_dist > 30000 ? 30000 : min_dist);

  /* stable counting sort by score, strongest first (equal scores keep the input order) */
  for (i = 0; i <= AURA_SCORE_MAX + 1; ++i) count[i] = 0;
  for (i = 0; i < n; ++i) {
    unsigned int s = lm[i].score > AURA_SCORE_MAX ? AURA_SCORE_MAX : lm[i].score;
    ++count[AURA_SCORE_MAX - s + 1];
  }
  for (i = 1; i <= AURA_SCORE_MAX + 1; ++i) count[i] += count[i - 1];
  for (i = 0; i < n; ++i) {
    unsigned int s = lm[i].score > AURA_SCORE_MAX ? AURA_SCORE_MAX : lm[i].score;
    order[count[AURA_SCORE_MAX - s]++] = (unsigned short)i;
  }

  for (i = 0; i < n && k < max_out; ++i) {
    const aura_landmark_t *p = &lm[order[i]];
    unsigned int j;
    int ok = 1;
    for (j = 0; j < k && ok; ++j) {
      int dx = (int)p->x - (int)out[j].x;
      int dy = (int)p->y - (int)out[j].y;
      if (dx < 0) dx = -dx;
      if (dy < 0) dy = -dy;
      if (dx < md && dy < md && dx * dx + dy * dy < md * md) ok = 0;   /* closer than md */
    }
    if (ok) out[k++] = *p;
  }
  return k;
}
