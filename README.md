# AURA ↔ Astrobee: side-car пакет

Що це: ядро AURA (v0.3, `leon3_project_v_0_3/Hello_AURA.c`) винесене в окрему бібліотеку,
вузол ROS 1, що дивиться на камеру симулятора Astrobee, і інструмент, що перевіряє, чи годяться
landmarks AURA як стартові точки для оптичного потоку Astrobee.

Чим це **не є**: AURA не підключена до локалізації Astrobee. Вузол лише *читає* зображення і
публікує свої продукти (overlay, landmarks, статистика). Астробі не змінюється.

Перевірено в контейнері без ROS/Gazebo: ядро (еквівалентність з оригіналом, ASan/UBSan),
обробка кадру, логіка вузла на заглушках `rospy`. **Не перевірено**: запуск у реальному ROS Noetic
з вашим симулятором — перший запуск може вимагати дрібних правок.

## 0. Вимоги (ПК з Ubuntu 20.04 і встановленим Astrobee)

`gcc`, `make`, `python3-numpy` (зазвичай уже є разом з ROS), для оцінювання ще `python3-opencv`.

## 1. Збірка і самоперевірка

```bash
cd aura_ros
make                                   # build/libaura_core.so  (до ~2000 px завширшки)
make flight                            # build/libaura_core_flight.so (ємність як у польотному коді: 128 клітинок)
make test-node                         # вузол на заглушках, ROS не потрібен
make test sanitize AURA_SRC=~/AURA/leon3_project_v_0_3/Hello_AURA.c AURA_IMG=~/AURA/leon3_project_v_0_3/image.bin
```

`make test` порівнює ядро з вашим оригінальним `Hello_AURA.c` біт-у-біт (landmarks, ентропія,
top-10 %, L3-вибірка, довжини потоків L0–L4). Має завершитись `ALL CHECKS PASSED`.

## 2. Увімкнути nav-камеру в симуляторі (за замовчуванням вона ВИМКНЕНА)

У `astrobee/config/simulation/simulation.config`:

```
nav_cam_rate   = 0.0;      ->      nav_cam_rate   = 5.0;
```

(камера рендериться лише при `rate > 0` **і** наявності підписника на `hw/cam_nav`; при
`/simulation_speed > 1` камери вимикаються — `disable_cameras_on_speedup = true`).
Який саме файл читається — `echo $ASTROBEE_CONFIG_DIR`.

Запуск симулятора (як у документації Astrobee):

```bash
source <ваш_build>/devel/setup.bash          # напр. ~/astrobee_build/native/devel/setup.bash
roslaunch astrobee sim.launch dds:=false robot:=sim_pub rviz:=true
rostopic hz /hw/cam_nav                      # вузол підписується, тож камера почне рендеритись
```

Камера в симуляторі: **320×240, mono8, ~169° (сильна дисторсія)**; реальна — 1280×960.

## 3. Запуск вузла

В іншому терміналі (з тим самим `source`):

```bash
python3 nodes/aura_node.py _image_topic:=/hw/cam_nav
rosrun rqt_image_view rqt_image_view /aura_node/overlay
```

| Топік / файл | Що |
|---|---|
| `~overlay` (bgr8) | теплова карта ентропії 16×16, червоні рамки top-10 % блоків, зелені хрестики landmarks (білий тик ≈ напрям тангенти, ±34°) |
| `~landmarks` (Float32MultiArray, N×4) | до 100 найсильніших: x, y, score, angle |
| `~stats` (String, JSON) | розміри, timings, % landmarks у top-10 % ентропії, байти L0–L4 vs raw |
| `~/aura_ros_log.csv` | те саме по кадрах (`_csv:=шлях`) |

Параметри: `_top_n:=100 _block:=16 _gate:=2.5 _cloud_step:=-1 _cloud_arm:=-1 _cloud_threshold:=45`.
`-1` = автоматично: крок і плече сітки 8 px масштабуються на ширину кадру (8 px для 1020 px → 3 px для 320 px).
Overlay рахується лише коли на нього є підписник.

## 4. Оцінка: чи годяться landmarks AURA як seeds для LK-потоку Astrobee

Експорт кадрів із симулятора. Кадри мають змінюватись, тож перемістіть робота, напр.
`rosrun executive teleop_tool -undock`, потім `rosrun executive teleop_tool -move -pos "X Y Z"`
(прапорці взято з `teleop_tool.cc`; у вашій конфігурації sim не запускав):

```bash
python3 nodes/aura_node.py _dump_dir:=$HOME/aura_frames _dump_max:=300
```

Потім:

```bash
# синтетичний тест з ВІДОМИМ рухом (є ground truth) на вашому кадрі
python3 tools/eval_lk_seeding.py --image ~/aura_frames/frame_000010.pgm \
    --astrobee-config ~/astrobee/astrobee/config/optical_flow.config --aura-step 3 --aura-arm 3

# послідовність кадрів (без ground truth, лише відсоток виживших треків)
python3 tools/eval_lk_seeding.py --seq-dir ~/aura_frames --astrobee-config ... --aura-step 3 --aura-arm 3
```

Скрипт відтворює pipeline `localization/lk_optical_flow/src/lk_optical_flow.cc` (зменшення вдвічі,
Shi-Tomasi seeds, LK вперед+назад, правила `RefineCorners`) і міняє тільки детектор seeds.

⚠ На 320×240 (160×120 після зменшення) правило «on_corner» (60 px від країв) відкидає ~80 % кадру —
реальний LK Astrobee у симуляторі на такій роздільності сенсу не має. Перевірив: на кадрі
320×240 навіть Shi-Tomasi дає лише ~8 seeds і ~1 точний трек на кадр (AURA — ще менше), тож порівняння там порожнє. Для змістовного порівняння
піднімайте роздільність камери в `description/description/urdf/sensor_nav_cam.urdf.xacro`
(рендер різко дорожчає) або використовуйте кадри реальної камери (1280×960).

### Що я виміряв (синтетика, 1280×960 → 640×480, параметри Astrobee, 3 кадри × 8 сценаріїв × 5 прогонів)

| детектор seeds | точних треків / кадр | % seeds точних | час на x86, 640×480 |
|---|---|---|---|
| Shi-Tomasi (Astrobee) | 48.4 | 68 % | 2.55 ms |
| AURA landmarks (8/8/45) | 38.1 | 79 % | 0.07 ms |
| AURA, налаштований (4/4/25) | 42.5 | 71 % | — |
| випадкові точки | 36.1 | — | — |

Висновок: AURA дає seeds з не гіршою точністю на seed, але на **12–21 % менше придатних треків на кадр**;
суттєво дешевша на x86 (≈35×). Обмеження: тест синтетичний (глобальні афінні деформації, без
паралакса, оклюзій і дисторсії), параметри підбирались на тих самих даних, час — не на процесорі
Astrobee. Це не доказ переваги, а підстава перевірити на кадрах вашого симулятора/реальних кадрах.

## 5. Де в Astrobee «шов» (ескіз, НЕ компілювався)

`localization/lk_optical_flow/src/lk_optical_flow.cc`, функція `GetNewFeatures()` (рядок ~122):

```cpp
cv::goodFeaturesToTrack(image_curr_, *new_corners, 100, 0.01, max_gap_, cv::Mat(), 3, false, 0.04);
```

Саме тут можна замінити джерело seeds. Умови, які не можна порушити:

* AURA **не відстежує** точки й не має постійних id → LK-трекінг лишається; AURA лише пропонує
  нові точки замість `goodFeaturesToTrack`. `ros_graph_vio` очікує `Feature2dArray` з постійними id,
  тож публікувати результат AURA як `Feature2dArray` не можна.
* `AddNewFeatures()` сам відкидає дублікати наявних точок.
* Вхід — вже зменшене `image_curr_` (після `cv::resize`), 8-бітне, суцільне.

Ескіз (C-ядро через `extern "C"`, додати `core/aura_core.c` у `add_library` і `core/` в `include_directories`):

```cpp
extern "C" {
#include "aura_core.h"
}
// у GetNewFeatures(), замість goodFeaturesToTrack:
aura_config_t cfg; aura_config_default(&cfg);
cfg.cloud_step = cfg.cloud_arm = std::max(2, (int)std::lround(8.0 * image_curr_.cols / 1020.0));
if (aura_setup(&cfg, image_curr_.data, image_curr_.cols, image_curr_.rows) == AURA_OK) {
  aura_landmark_t lm[1000];
  unsigned n = aura_landmarks(1000, lm, 1000);
  // відсортувати за score (спадання) і відібрати до 100 точок з відстанню >= max_gap_ між ними
  ...
}
```

Типи й функції — з `core/aura_core.h`; сам код у Astrobee я не компілював. Спершу доведіть оцінкою з розділу 4, що це має сенс.

## 6. Знахідки в оригінальному `Hello_AURA.c` (підтверджені harness-ом на вашому `image.bin`)

* **L0 «Top-100»** — це перші 100 landmarks банку в *растровому* порядку, а не 100 найсильніших
  (мін. score в L0 = 46, 100-й найкращий = 137; L0 охоплює лише y = 104..296 з 1020).
* **L3 «UNION (A∪B)»** фактично дорівнює `{ентропія ≥ gate}`: фінальний фільтр у
  `build_l3_priority_order` відкидає блоки, додані дилатацією landmarks, тож «гарантія збереження
  landmarks» з README не діє (відкинуто 114 / 11 / 185 блоків при gate 2.5 / 1.0 / 4.0).
* **Кадр ширше ~1032 px**: сітка обмежена 128 клітинками, `grid_w` рахується окремо → зсув
  індексів; на 1280×960 340 з 1000 landmarks неправильні. Ядро в цьому пакеті повертає
  `AURA_ERR_TOO_LARGE` замість мовчазної помилки (збірка `make` має ємність 256).
* **4-бітний «кут тангенти»** використовує лише 12 з 16 кодів: у двох квадрантах умова поділу
  октанта хибна (сектори 4, 7, 12, 15 не трапляються, 5, 6, 13, 14 удвічі ширші; похибка до 34°
  замість 11°). Ядро це відтворює навмисно (еквівалентність), тому кут у `~landmarks` грубий.
* Координати на дроті 10-бітні (≤ 1023): кадри ширші потребують іншого формату.
* Заощадження «98 % / 80 %» з README — відносно сирого кадру. Для астероїда 1020×1020: L3 (gate 2.5) =
  186 960 B, JPEG q75 = 50 824 B, PNG lossless = 154 977 B. Цінність AURA — у пріоритизації й
  крихітних продуктах L0–L2, а не в меншому розмірі, ніж у JPEG.
* README у репозиторії частково застарів (описує v0.2).

## 7. Структура

```
core/aura_core.{c,h}      ядро без UART/main/фіксованої адреси кадру
python/aura_py.py         ctypes-обгортка + модель розмірів L0–L4 на дроті
python/aura_processor.py  кадр -> landmarks/ентропія/overlay/статистика (лише numpy)
nodes/aura_node.py        вузол rospy
tools/eval_lk_seeding.py  оцінка seeds для LK
tests/                    еквівалентність з оригіналом, санітайзери, вузол на заглушках
```
