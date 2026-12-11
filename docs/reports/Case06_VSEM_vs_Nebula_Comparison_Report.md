# Case 06 (`5-Layer 6T-SRAM M0`) SEM 模擬解決方案深度對照報告：`VSEM_EB_SS` vs. 官方開源 `TU Delft Nebula`

> **執行摘要（Executive Summary）**
> 本報告針對 **Case 06（`WideSRAMM0NonIdeal3DSpecimen`，`580 × 580 nm` 五層 6T-SRAM `M0 Cu -> 圓柱形 W VD/VG 導通孔 -> MEOL W MD/SAC -> FEOL RMG W/HfO2 -> SiGe/Si Fin` 非理想 3D 結構）**，將完全相同的 3D 幾何模型一對一匯出為 Nebula 原生 `.tri` 定向三角形介面檔（共 **`27,156` 片三角形**，經 `1,024` 條垂直穿透射線 × `7` 層深度共 **`7,168` 點材質檢驗達成 `100.00%` 一致、`0` 筆邊界錯誤**），並以**完全相同的入射電子束（`.pri` / `BeamEvent`）**於 **`900 V`（`M0 CD / Topo`）** 與 **`10.0 kV`（`5-Layer See-Through`）** 雙條件下，實機編譯並執行官方 C++ 多執行緒 **`Nebula`（`nebula_cpu_mt` + `nebula_cpu_edep`）** 與本專案 **`VSEM_EB_SS`**，從**物理機制缺失造成的影像差異**、**單電子歷史紀錄深度**、**效能表現**與**系統架構模擬程度**進行完整定量比對。

---

## 1. 相同 3D 幾何模型（`.tri` 1:1 轉換）與相同電子束實驗設計

由於 Nebula 僅接受平面三角形邊界描述檔（`.tri`，每行定義 `mat_in mat_out x1 y1 z1 x2 y2 z2 x3 y3 z3`，法向量 `(r1−r0)×(r2−r0)` 由 `mat_in` 指向 `mat_out`），我們開發了 [`src/vsem_eb_ss/geometry/nebula_interop.py`](../../src/vsem_eb_ss/geometry/nebula_interop.py) 將 `VSEM_EB_SS` 的階層式零重疊 `GeoManager` 完整轉換為 Nebula `.tri`，並以官方 `ELSEPA`（相對論 Dirac 部分波 Mott 彈性散射）＋ `cstool`（Full Penn 介電非彈性散射與 ENDF-B-VII.1 內殼層游離）編譯全部 7 種材料的 `.mat` HDF5 截面表（`0=Si`, `1=Si0.75Ge0.25`, `2=SiO2`, `3=Si3N4`, `4=HfO2`, `5=W`, `6=Cu`）：

| 幾何與實驗驗證指標 | 實測數值 | 說明 |
|---|---|---|
| 匯出 3D 試片實體節點數 (`n_specimen_nodes`) | **`765` 個** | 完整包含 `81.5°` CMP 斜肩與 `3σ=1.50 nm` EUV LER 之 `M0 Cu` 3D 冠部網格、`76` 顆圓柱 `Tube` `W` 導通孔、`MEOL MD`、`RMG` 與 `Si` 鰭片 |
| Nebula `.tri` 總介面三角形數 (`n_total_triangles`) | **`27,156` 片** | 含 `27,144` 片試片介面 ＋ `12` 片真空邊界與頂部 `z=+35 nm` 平面探測器 (`-126`) |
| 跨 7 層深度射線材質吻合率 (`1,024 rays × 7 depths`) | **`7,168 / 7,168` (`100.00%`)** | 完全模擬 Nebula `boundary_intersect.h` 狀態機，**邊界狀態轉移錯誤 = `0`** |
| 全視場 (`540 × 540 nm`) 相同入射電子束＋高劑量驗證 | 相同束 **`2,888` PEs** ＋ Nebula `128×128` **`262,144` / `131,072` PEs** | 同步驗證完全相同入射電子束與高劑量收斂影像之對比一致性 |

---

## 2. `900 V M0 CD / Topo` 影像比對：為什麼 Nebula 與 `VSEM_EB_SS` 出現顯著對比差異？

![Case 06 900 V M0 CD/Topo Comparison](./assets/Case06_900V_VSEM_vs_Nebula_Comparison.png)

實測結果清楚證實：**即使輸入 100% 相同的 3D 幾何與入射電子束，Nebula 在 `900 V` 產出的 SEM 影像與 `VSEM_EB_SS`（以及真實晶圓廠 CD-SEM 影像）存在三大關鍵差異，皆直接源於 Nebula 缺少的物理機制**：

1. **`Cu` 與 `SiO2` 材料二次電子（SE）亮暗對比反轉 —— Nebula 缺少絕緣體小極化子捕捉（Small-Polaron Trapping）與介電層自充電**：
   - 在真實半導體 CD-SEM 與 `VSEM_EB_SS`（上圖 **(a), (b), (f)** 綠線）中，`SiO2` 介電層內低能二次電子會受到 **Ganachaud–Mokrani 小極化子自陷效應**（`polaron_C_nm_inv = 1.00 nm⁻¹`）與局部正電荷束縛，使平坦 `SiO2` 溝槽底部的 SE 產率維持低值（實測 `δ_SiO2 = 0.29`，共捕捉 `1,253` 顆極化子陷阱電子），而 `M0 Cu` 導線與 `81.5°` CMP 斜肩則呈現清晰的**亮銅線／亮邊緣效應**（`δ_Cu = 1.80`，斜肩 `δ_shoulder = 1.44`）。
   - 反觀官方 **Nebula**（上圖 **(c), (f)** 黃線，即便拉高至 `262,144` 顆入射電子收斂）：查驗其 C++ 原始碼 `full_penn.h:235–242` 與 `silicondioxide.yaml`，當 `SiO2` 內激發電子能量低於帶隙 `8.9 eV` 時，Nebula **完全沒有極化子陷阱捕捉機制**，電子僅以極小的聲子能量損失自由隨機漫步，且面對僅 `χ = 0.90 eV` 的極低表面親和力勢壘（相較之下金屬 `Cu` 的表面勢壘為 `E_F + Φ = 11.65 eV`）。這導致 Nebula 在 `SiO2` 溝槽噴發出高達 **`δ_SiO2 = 1.87`** 的大量低能 SE（遠高於銅線中心的 `δ_Cu = 1.02`），**造成 `SiO2` 介電槽反而比水平 `M0 Cu` 導線更亮的「對比反轉」現象**！
2. **缺少腔體浸沒電磁場（Immersion Magnetic Lens `B_z = 0.042 T` ＋ 萃取電場 `E_ext = -0.012 V/nm` ＋ 側向 ETD `+300 V` 湯川吸引場）**：
   - Nebula 真空區（`VACUUM = -123`）為**零電磁場的純歐幾里得直線飛行**。若將 Nebula 逃逸電子以直線投影至真實 `SEMVision G10e` 的 `In-Lens` 光圈（`z = +325 nm`）與側向 `ETD`（`x = +1020 nm`，上圖 **(d), (f)** 紅虛線），全視場 `In-Lens` SE 收集數由 `2π` 理想平面的 `3,837` 降至 `2,270`，而側向 `ETD` 更僅剩 **`2` 顆**（幾乎全黑）！
   - `VSEM_EB_SS` 透過解析式 Boris 真空羅倫茲推進器，將 `42 nm` 密集間距溝槽內的低能 SE1 向上萃取並螺旋聚焦送入 `In-Lens`（收集 **`1,478` 顆 SE**）及側向 `ETD`（收集 **`190` 顆**），並能直接進行 **Wien `E×B` 純 SE1（`0–12 eV`）能量濾波**。
3. **缺少動態 3D Poisson 充電與浮接導體電壓襯度（Passive Voltage Contrast, PVC）**：
   - Nebula 官方論文（*SoftwareX* 12:100605）明確指出每顆電子皆獨立運算、無法模擬充電效應；因此在 Nebula 中，斷孔浮接孤島 `DOI4_Floating_M0_QB` 與接地銅線 `Cu_Gnd` 擁有完全相同的 `.mat` 編號（`6=Cu`），在任何電壓下皆**無法產生電壓襯度**。而 `VSEM_EB_SS`（上圖 **(e)**）結合 3D `ChargingSolver` 與浮接電位勢壘，能精準重現開路浮接 `M0_QB` 孤島的暗區 PVC 缺陷訊號。

---

## 3. `10.0 kV` 五層全穿透（5-Layer See-Through）影像比對：Mott 透視一致性與 Si PIN 死層能量權重差異

![Case 06 10 kV 5-Layer See-Through Comparison](./assets/Case06_10kV_VSEM_vs_Nebula_Comparison.png)

在 **`10.0 kV` 高能穿透模式**下，兩套解決方案展現出極具物理啟發性的「核心散射共性」與「探測器換能差異」：

1. **共性（第一原理高能穿透與原子序 $Z$ 背向散射階梯）**：
   - `10 kV` 電子束在 `SiO2/Cu` 中的穿透深度超過 `180 nm`，足以貫穿全部 5 層結構。無論是 `VSEM_EB_SS` 或官方 `Nebula`（採用 `ELSEPA` Mott 截面），在**「頂層 `M0 Cu` ＋ 正下方埋藏高原子序鎢（`W`, $Z=74$）`VD` 導通孔與 `MEOL MD`」**站點 `(0, 0)` 的背向散射率（`VSEM η = 0.686`, `Nebula η = 0.429`）皆嚴格高於**「下方無導通孔之純 `M0 Cu` 導線」**站點 `(67.5, 123.2)`（`VSEM η = 0.514`, `Nebula η = 0.286`），且兩者皆顯著高於**「純 `SiO2` 溝槽」**站點 `(-25, -21)`（`VSEM η = 0.400`, `Nebula η = 0.171`），證明兩套核心皆正確重現多層原子序 $Z$ 背向散射物理！
2. **關鍵差異 —— Nebula 僅以 `E >= 50 eV` 等權重計數（`DETECTOR_GE50`），缺少 `Si PIN` 二極體入射死層（Dead-Layer）與能量正比增益**：
   - 檢視上圖 **(c) vs. (b), (d), (e), (f)**：Nebula 內建的 BSE 探測器（`-124 = DETECTOR_GE50`）將一顆經歷多次非彈性散射、殘餘 `65 eV` 漫射逃逸的慢電子，與一顆從埋藏 `W` 導通孔彈性背向散射出來的高能 `8,800 eV` 低損耗 BSE **同樣計為 `count = +1`**（見 **(e)** 紅色陰影區 `50–1,400 eV` 背景電子）。這層漫射背景稀釋了深層 `W` 導通孔與 `Unlanded VD` 偏移缺陷的對比度。
   - 在 `VSEM_EB_SS` 的 Stage-4 `SolidStateBSEDetector` 中，真實建模了 `SEMVision G10e` 四象限環形矽二極體的 **`Al/SiO2` 入射死層閾值（`~1.4 keV`）與 `(E − E_dead) / 3.6 eV` 電子電洞對能量增益**。當我們在消融實驗 **(d)** 將相同的 `Si PIN` 能量權重套用至 Nebula 的 `131,072` PEs 原始逃逸電子串流後，深層圓形 `W` 導通孔與 `MEOL MD` 訊號立即大幅銳化（見 **(f)** 紫虛線與綠實線峰值對齊）！
3. **內殼層游離弛豫（Auger 電子與特徵 X 射線）**：
   - 在 `10 kV` 下，電子足以游離 `Cu K (8979 eV)`、`Cu L3 (933 eV)`、`W M5 (1809 eV)`、`Si K (1839 eV)` 與 `O K (543 eV)` 內殼層。查驗 Nebula `full_penn.h:269–280`，游離後內殼層束縛能 `binding` **直接被丟棄（零鄂惹電子、零特徵 X 射線、零制動輻射）**；而 `VSEM_EB_SS` 完整產生並追蹤 `AUGER`（4 站點實測 `265` 顆）、`XRAY_CHAR` 與 `XRAY_BREM` 次級粒子族系。

---

## 4. 電子歷史紀錄（Electron Life-History）與資料呈現能力深度比對

![Case 06 Electron Life-History VSEM vs Nebula](./assets/Case06_Electron_LifeHistory_VSEM_vs_Nebula.png)

檢視 Nebula 原始碼 [`source/core/particle.h`](https://github.com/Nebula-simulator/Nebula/blob/master/source/core/particle.h) 可見，其粒子結構僅有 3 個欄位：`struct particle { vec3 pos; vec3 dir; real kin_energy; };`（無 `track_id`、無 `parent_id`、無 `generation`、無 `species`、無飛行時間 `t_ns`）：

| 電子歷史紀錄項目 | `VSEM_EB_SS` (`extract_full_life_history`) | 官方 `Nebula` (`nebula_cpu_mt` / `nebula_cpu_edep`) |
|---|---|---|
| **單一電子完整一生軌跡 (`birth -> death`)** | **完整支援**：每顆電子皆具唯一 `track_id`，記錄完整未截斷 4D `(t_ns, x, y, z, E, material)` 軌跡（4 站點實測 `900 V` `125,631` 點、`10 kV` `201,765` 點） | **不支援**：`nebula_cpu_mt` 僅輸出抵達探測器瞬間的單筆 36-byte `(x,y,z,dx,dy,dz,E,px,py)`；被試片吸收或逃逸出邊界的電子**完全不留紀錄** |
| **母子族系樹與物理種類 (`PE/BSE/SE1/SE2/SE3/AUGER/XRAY`)** | **完整支援**：精確記錄 `parent_track_id` 與 `generation`，嚴格區分入射 PE 產生的 `SE1`、出射 BSE 產生的 `SE2`、腔體碰撞 `SE3` 與 `AUGER` | **不支援**：無族系指標，只能用 `E < 50 eV` 粗略切分 SE/BSE（連減速至 `<50 eV` 的一次電子也會被當成 SE） |
| **中間經過哪些介質與跨介面點 (`From -> To`)** | **完整支援**：逐次記錄跨材料／跨體積穿透折射與功函數勢壘內反射之精確 3D 座標與時間（4 站點實測 `900 V` **`3,975` 次**、`10 kV` **`9,999` 次**） | **完全不記錄**：即使改用 `nebula_cpu_edep`，其原始碼 `energydeposit_cpu_driver.h:70` 亦明文註解 `// We want to track only scattering events, not interface events` |
| **散射事件物理機制與時間戳記 (`time_ns`)** | **完整支援**：記錄每次彈性 Mott、非彈性介電激發、聲子、極化子捕捉、表面勢壘反射之時間 `t_ns` 與前後能量（`900 V` `110,275` 筆、`10 kV` `197,697` 筆） | **僅部分支援**：`nebula_cpu_edep` 僅輸出 `dE != 0` 的無序 28-byte `(x,y,z,E_before,dE,px,py)` 點雲，無彈性散射角度頂點、無時間、亦無法串回單一電子軌跡 |
| **輸出檔案格式與後處理友善度** | **HDF5 Gzip (`.h5`) ＋ Zstd Apache Parquet (`.parquet`) ＋ JSONL 傳記 ＋ 單檔互動 HTML**（支援 Pandas / DuckDB / Python 直接查詢） | **純無標頭二進位流 (`stdout` `.bin`)**，需自行依 C++ `struct` byte 對齊撰寫 NumPy `fromfile` 解析腳本 |

---

## 5. 兩種 SEM Simulation 解決方案綜合評估（表現、資料呈現、模擬程度）

![Solution Architecture and Fidelity Matrix](./assets/Case06_Solution_Architecture_and_Fidelity_Matrix.png)

### 5.1 運算表現（Performance & Scalability）
- **TU Delft `Nebula`**：純 C++14 / CUDA 樣板編譯核心搭配預編譯對數查表（`.mat` iCDF）與無額外欄位之 28-byte 極簡粒子結構，在**單純無場固態散射**下擁有極高的單核原始吞吐量（本次 Case 06 單核限制下：`900 V` `2,888` PEs 僅需 **`3.78 s`**，`10 kV` `2,888` PEs 需 **`6.73 s`**）。但前置 `cstool` + `ELSEPA` 為每種新材料編譯 Full Penn `.mat` 表需耗時數分鐘，且不具備 Stage-4 解耦重數位化能力。
- **`VSEM_EB_SS`**：在同時計算**階層式 CSG/Mesh BVH 幾何導航、腔體 3D 浸沒電磁場羅倫茲軌跡、絕緣體極化子捕捉、多探測器實體命中與完整電子族系**下，Python/Numba `@njit` 單核執行相同視場僅需 `900 V` **`109.11 s`**、`10 kV` **`184.57 s`**；在 Google Colab `NVIDIA L4 (24 GB VRAM)` CUDA 波前模式下更具備 OOM-safe 分塊平行累加能力，且**切換能量濾波器（Wien SE1 / Retarding 15V / LL-BSE 50V）或探測器偏壓僅需 `< 0.2 s`（Stage-4 解耦重數位化，節省 `1000×` 重算成本）**。

### 5.2 資料呈現（Data Representation & Visualization）
- **`Nebula`**：定位為 Unix CLI 物理算核（`nebula tri pri mat0 mat1 > out.bin`），本身**不含任何 3D/2D 視覺化介面、不含探測器訊號鏈、亦不輸出結構化科學資料表**。
- **`VSEM_EB_SS`**：提供完整 **`GEN -> SIM -> HIT -> DIGI -> RECO` 五階段事件資料流**，同時輸出 `< 6 MB` 零外網依賴的 **WebGL 3D 腔體／`Sample-Only 1:1 nm` 互動工作台**、多探測器 `+ / −` 差分合成影像、單電子 `+1` 累加動畫，以及具完整 Schema 的 **HDF5 / Apache Parquet** 原始科學資料庫。

### 5.3 模擬程度總結（Simulation Fidelity Positioning）
- **何時適合使用 `Nebula`**：研究**純無場、不帶電導體／半導體塊材或簡單 `.tri` 幾何**下的第一原理 Mott + Full Penn 電子散射截面與基礎 SE/BSE 逃逸率驗證（例如 REELS 反射電子能量損失譜或理想無場線寬模擬）。
- **何時必須使用 `VSEM_EB_SS`**：針對**先進製程半導體檢測與量測（FEOL / MEOL / BEOL CD-SEM、EBI 電壓襯度缺陷檢測、多層高能 Elluminator 疊對透視、浸沒式物鏡 In-Lens / Wien SE1 / 4Q Si PIN / ETD 多探測器成像，以及需要追蹤每一顆電子跨介質生命史與物理機制稽核）**時，`VSEM_EB_SS` 補齊了 Nebula 所欠缺的**極化子捕捉、3D 動態充電／PVC、腔體浸沒電磁場、內殼層 Auger/X-ray 弛豫、探測器換能數位化與完整 4D 生命史追蹤**，能產出真正符合晶圓廠實機物理對比的 SEM 影像。
