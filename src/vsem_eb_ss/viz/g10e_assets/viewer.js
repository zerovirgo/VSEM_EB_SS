(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const icon = SEMIcons;
  const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const categories = {
    gun:['冷場發射電子槍','#e4bc85'], optics:['電子光學柱','#90bde1'],
    detectors:['電子探測器','#b8a5dc'], stage:['晶圓與精密載台','#88d6b9'],
    charge:['電荷控制與偏壓','#e3bb71'], vacuum:['真空系統','#89bcca'],
    handling:['晶圓搬送系統','#89baac'], electronics:['電子電路與機櫃','#aabf86'],
    utilities:['供電、線束與冷卻','#d39e8c'], frame:['結構與隔振','#a2aebd'],
    covers:['外罩與檢修面板','#9eacb3']
  };
  const views = {
    iso:'整機等角視圖', chamber:'試片腔與探頭核心', sample:'只看試片（試片與電子互動）', sem_top:'俯視對齊 SEM (1:1 nm)', nano:'微觀試片特寫',
    front:'正視圖', right:'右視圖', left:'左視圖', back:'後視圖', top:'俯視圖'
  };
  const appearances = {cut:'剖視組裝',closed:'完整外觀',core:'電子光學核心'};
  const modes = {
    SE:{name:'側向二次電子 (ETD)',title:'表面與斜視形貌',desc:'一次電子束落在晶圓表面後，側向集極網建立吸引場收集低能二次電子，經閃爍體、石英光導與光電倍增管送往前級放大鏈。',chain:['試片表面','集極網','閃爍體 / PMT','同步取樣'],evidence:'依通用 Everhart–Thornley 側向收集結構重建。',prefCh:['ETD','SE']},
    TTL:{name:'鏡筒內二次電子 (In-Lens)',title:'高解析軸向 CD 與深孔成像',desc:'浸沒加速內管與物鏡軸向磁場將高解析 SE1 牽引通過下極靴孔徑，由物鏡上方的環形鏡筒內探測器高效率收集。',chain:['試片表面 / 深孔','浸沒加速內管','鏡筒內環形探頭','同步取樣'],evidence:'對應 VSEM_EB_SS InLensDetector (detector_id=1) 與高解析 CD/EBI 軸向收集架構。',prefCh:['InLens','TOP']},
    BSE:{name:'分區背向散射 (BSE)',title:'原子序成分與方位形貌對比',desc:'下極靴下方的四扇區環形矽 PIN 感測片與前後側低角度衛星晶片分別收集高角與掠角背向散射電子，可做 A+B 成分加總或 A−B 形貌差分。',chain:['試片散射','環形 A–D + 前後低角晶片','跨阻放大器','數位合成'],evidence:'對應 VSEM_EB_SS 6 通道 SegmentedBSEDetector (環形 4 區 + 前後低角 2 區)。',prefCh:['BSE_A_minus_B','BSE_TOPO_X','BSE_SUM','BSE_A_plus_B']},
    VC:{name:'電壓對比 (PVC / EBI)',title:'導通／浮接電位缺陷檢測',desc:'開路或短路結構在電子束照射下形成不同表面電位，改變二次電子逸出勢壘與收集效率，搭配偏壓與表面場控制環突顯明暗對比。',chain:['試片偏壓 / 帶電','局部表面電位','SE 勢壘調變','明暗電位對比'],evidence:'對應 VSEM_EB_SS 3D Poisson 電荷求解器與浮接導體 PVC 模型。',prefCh:['InLens','ETD']},
    ST:{name:'Elluminator™ 高壓透視',title:'多層埋藏結構與套刻複檢',desc:'高著陸能量一次電子穿透上層介電質與金屬線，由埋藏接觸孔、閘極或短路缺陷產生的深層高能 BSE 經環形探測器成像。',chain:['深層埋藏結構','高能透視 BSE','環形矽 PIN 扇區','多層對位 / 缺陷顯影'],evidence:'Applied Materials Elluminator™ 高能背向散射透視成像原理與 VSEM_EB_SS HV 模擬。',prefCh:['HV_BSE','BSE_HV','BSE_A_plus_B','BSE_SUM']},
    ACC:{name:'電荷調節控制 (ACC)',title:'預充電泛洪與閉迴路偏壓穩定',desc:'結合側向低能電子泛洪槍、表面場控制環與靜電吸盤偏壓回授，主動調節高深寬比接觸孔或絕緣層表面電位以穩定 EBI 訊號。',chain:['泛洪電子槍','表面場控制環','吸盤偏壓回授','穩定化 SE / EBI 讀出'],evidence:'依公開預充電與電荷控制專利及 VSEM_EB_SS ACCController 重建。',prefCh:['ETD','InLens']}
  };
  const EVIDENCE = '<div class="dialog-copy"><h3>模型與模擬整合範圍</h3><p>以 Applied Materials SEMVision™ G10 / G10e 晶圓缺陷複檢與電子束檢測系統為工程參考，重建 202 件式三維機台組裝（冷場發射電子槍、分段電磁光學柱、鏡筒內 In-Lens 探頭、四扇區環形＋前後低角衛星 BSE 探頭、側向 ETD、ACC 泛洪電荷控制槍、300 mm 晶圓精密載台、EFEM 搬送、真空幫浦與電子機櫃），並直接整合 <b>VSEM_EB_SS</b> 蒙地卡羅物理模擬引擎。</p><h3>模擬與顯示整合功能</h3><ul><li><b>微觀試片與 3D 電子軌跡 (N)</b>：在晶圓中心載入真實 3D 半導體元件網格（FinFET、GAA、HAR 接觸孔、BEOL 雙鑲嵌、6T-SRAM MEOL / M0 疊構）、多物種 3D 電子散射軌跡（PE / BSE / SE1 / SE2 / SE3）與 3D 靜電位切面，支援逐層剝離（Layer Peel）與奈米比例尺。</li><li><b>即時多通道 SEM 混成與量測台</b>：提供多探測器權重混波、對比／亮度／Gamma／色階表調整，以及校準 nm 座標之即時強度剖面線（Line Profile）與 SNR / DQE 指標讀出。</li></ul><h3>公開資料與工程推估</h3><ul>'
    + [
      ['Applied Materials · SEMVision 產品技術資料','https://www.appliedmaterials.com/us/en/product-library/semvision-defect-analysis.html'],
      ['Applied Materials · Elluminator™ 埋藏缺陷透視成像','https://www.appliedmaterials.com/us/en/blog/blog-posts/new-imaging-technology-speeds-process-development.html'],
      ['Applied Materials Israel · 試片預充電與偏壓控制專利 US 10,522,327','https://uspto.report/patent/grant/10522327']
    ].map(([title,url])=>'<li><a href="'+url+'" target="_blank" rel="noopener noreferrer">'+title+'</a></li>').join('')+'</ul></div>';

  let view, parts=[], byId=new Map(), byCat=new Map();
  let visible=new Set(), selected=new Set(), opened=new Set(), groups=[], detectorBranches=new Map();
  let isolation=null, rootOpen=true, multi=false, tool='orbit', showTags=true, showGrid=true, showPip=true;
  let tab='tree', activeMode='SE', channel='all', beam=true, preset='iso', appearance='cut', query='';
  let markerSpecs=[], toastTimer, motionStart=null, explodeScope='all';

  // Simulation Display, SEM Operating Conditions, Multi-View Synthesizer & Nano-Stage state
  let simCases=[], activeCaseIdx=0, channelBuffers=new Map(), channelWeights={}, channelEnabled={}, channelPolarity={}, activePresetKey='';
  let activeConditionIdx=0, activeEnergyFilterKey='open_0v', autoRenorm=true, lastRenormStats=null;
  let imgContrast=100, imgBrightness=0, imgGamma=0.92, imgLut='gray', profileAxis='h', profileFrac=0.5;
  let nanoEnabled=false, nanoLayerVis={}, nanoSpeciesVis={}, nanoFieldVis=true;

  const VIEW_DISPLAY_META = {
    InLens: ['鏡筒頂視 In-Lens (TTL)', '軸向頂視'],
    ETD: ['側向斜視 ETD (+300V)', '+X 斜照'],
    BSE_Sector_A: ['環形 BSE 扇區 A', '+X/+Y 右上'],
    BSE_Sector_B: ['環形 BSE 扇區 B', '−X/+Y 左上'],
    BSE_Sector_C: ['環形 BSE 扇區 C', '−X/−Y 左下'],
    BSE_Sector_D: ['環形 BSE 扇區 D', '+X/−Y 右下'],
    BSE_LOW_FRONT: ['低角掠射 BSE 前視', '+Y 掠角'],
    BSE_LOW_REAR: ['低角掠射 BSE 後視', '−Y 掠角'],
    BSE_A_plus_B: ['成分加總 BSE (A+B)', '原子序 Z'],
    BSE_A_minus_B: ['方位差分 BSE (A−B)', '左右浮雕'],
    BSE_ALL_SUM: ['全通道 BSE 總和', '深層成分'],
    BSE_LOW_SUM: ['低角掠射 BSE 總和', '表面微凸起'],
    BSE_LOW_DIFF: ['低角掠射差分 (前−後)', '前後陰影']
  };

  // Sample-Only (1:1 nm specimen, Detected-Only filter, Thermo Fisher Interaction Volume & physics audit) state
  let sampleEnabled=false, selectedScanPointId='all', sampleRenderPct=100, sampleAutoPct=true;
  let sampleDetectedOnly=false, sampleDetectedWithParents=false, sampleMechFilter='all', selectedVertexIdx=null;
  let sampleSpeciesVis={}, sampleFateVis={}, selectedTrackId=null, sampleOpacityScale=0.78, showTeardrop3D=true;
  const SAMPLE_SPECIES_META = [
    ['PE', '一次電子 PE', '#44e6bc'],
    ['BSE', '背向散射 BSE', '#68b5ff'],
    ['SE1', '一次激發 SE1', '#ffbf47'],
    ['SE2', 'BSE激發 SE2', '#ff7847'],
    ['SE3', '鏡筒碰撞 SE3', '#ff4f7b'],
    ['AUGER', 'Auger 電子', '#c87eff'],
    ['XRAY_CHAR', '特徵 X 射線', '#34d399'],
    ['XRAY_BREM', '連續韌致 X 光', '#22d3ee'],
    ['ABSORBED', '試片內熱化吸收', '#94a3b8']
  ];
  const SAMPLE_FATE_META = [
    ['det_inlens', 'In-Lens / TTL 收集', '#39e5b6'],
    ['det_etd', 'ETD 側向收集', '#ffbf47'],
    ['det_bse_annular', '環形 BSE (A–D)', '#68b5ff'],
    ['det_bse_low', '低角度 BSE', '#c87eff'],
    ['absorbed_specimen', '試片內吸收 / 捕獲', '#f87171'],
    ['escaped_out', '跑出探測範圍外', '#38bdf8']
  ];
  const DETECTOR_GROUP_META = [
    ['det_inlens', 'In-Lens', '#39e5b6'],
    ['det_etd', 'ETD +300V', '#ffbf47'],
    ['det_bse_annular', '環形 BSE', '#68b5ff'],
    ['det_bse_low', '低角 BSE', '#c87eff']
  ];

  const allIDs=()=>parts.map(p=>p.id);
  const angularMode=()=>activeMode==='BSE'||activeMode==='ST';
  const channels={all:'全部方位 (6 通道)',a:'環形 A · +X / +Z',b:'環形 B · −X / +Z',c:'環形 C · −X / −Z',d:'環形 D · +X / −Z',front:'低角度 · 前側 (+Z)',rear:'低角度 · 後側 (−Z)'};
  const sectorID=()=>channel==='all'?'bse-si-a':channel.length===1?'bse-si-'+channel:'bse-'+channel;
  const detectorChannel=id=>id.match(/^bse-(?:si-|contact-|bond-|lead-|tia-|cf-|rf-|trace-)?(a|b|c|d|front|rear)(?:-coax)?$/)?.[1];

  function buildFallbackSimCases() {
    // Crisp built-in procedural fallback if opened without VSEM_G10E_DATA
    const size = 128;
    function encodeGray(fn) {
      const c = document.createElement('canvas'); c.width = c.height = size;
      const ctx = c.getContext('2d'), id = ctx.createImageData(size, size);
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
        const v = Math.max(0, Math.min(255, Math.round(fn(x / size, y / size))));
        const o = (y * size + x) * 4;
        id.data[o] = id.data[o + 1] = id.data[o + 2] = v; id.data[o + 3] = 255;
      }
      ctx.putImageData(id, 0, 0);
      return c.toDataURL('image/png');
    }
    const inlens = encodeGray((u, v) => {
      let s = 48;
      for (const yc of [0.2, 0.36, 0.5, 0.64, 0.8]) {
        const d = Math.abs(v - yc);
        if (d < 0.042) s = (yc === 0.64 && u > 0.55 && u < 0.9) ? 32 : 168 + (d > 0.03 ? 52 : 0);
      }
      return s + Math.sin(u * 95) * 4;
    });
    const bse = encodeGray((u, v) => {
      let s = 38;
      for (const xc of [0.22, 0.5, 0.78]) if (Math.abs(u - xc) < 0.045) s += 110;
      for (const yc of [0.2, 0.36, 0.5, 0.64, 0.8]) if (Math.abs(v - yc) < 0.04) s += 48;
      return s;
    });
    return [{
      id: 'demo_sram',
      title: '6T-SRAM BEOL M0 (內建示意)',
      subtitle: 'LV In-Lens PVC + HV Elluminator 透視',
      span_nm: 240,
      fov_x_nm: 240,
      fov_y_nm: 224,
      recipe: {energy_label: '700 V / 10 kV', current_pA: 50, data_rate_MHz: 25, frames: 8, acc_mode: 'OFF'},
      snr_by_channel: {InLens: 18.6, BSE_A_plus_B: 22.4},
      dqe_by_channel: {InLens: 0.64, BSE_A_plus_B: 0.78},
      channels: {InLens: inlens, BSE_A_plus_B: bse},
      meshes: [
        {name:'Si_Substrate',layer:'0_Substrate',material:'Si',color:'#5B6E82',opacity:0.92,vertices:[-120,-112,-90,120,-112,-90,120,112,-90,-120,112,-90,-120,-112,-60,120,-112,-60,120,112,-60,-120,112,-60],faces:[0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,2,3,7,2,7,6,0,4,7,0,7,3,1,2,6,1,6,5]},
        {name:'M0_Cu_VDD',layer:'5_BEOL_M0',material:'Cu',color:'#D47A3A',opacity:0.95,vertices:[-120,-9,-22,120,-9,-22,120,9,-22,-120,9,-22,-120,-9,0,120,-9,0,120,9,0,-120,9,0],faces:[0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,2,3,7,2,7,6,0,4,7,0,7,3,1,2,6,1,6,5]}
      ],
      tracks_by_species: [
        {species:'PE',color:'#4fc3f7',count:3,polylines:[[0,0,90,0,0,0,2,-1,-35],[-40,36,90,-40,36,0,-38,35,-28],[40,-36,90,40,-36,0,42,-34,-40]]},
        {species:'BSE',color:'#ff6b6b',count:2,polylines:[[2,-1,-35,14,8,0,45,26,85],[-38,35,-28,-52,44,0,-88,68,82]]},
        {species:'SE1',color:'#51cf66',count:2,polylines:[[0,0,0,4,3,28,2,1,88],[40,-36,0,48,-30,24,62,-20,76]]}
      ],
      interaction: {
        total_sim_tracks: 10,
        stored_tracks: 10,
        spec_z_range_nm: [-90.0, 2.0],
        envelope_nm: [140.0, -98.0, 95.0],
        fate_totals: {det_inlens:2, det_etd:2, det_bse_annular:2, det_bse_low:1, absorbed_specimen:2, escaped_out:1},
        species_totals: {PE:3, BSE:3, SE1:3, SE2:1},
        physics_catalog: {
          ELASTIC: {short:'Mott彈性散射', name:'原子核庫侖場相對論彈性散射', law:'Browning 相對論 Mott 截面 + Thomas–Fermi 屏蔽角分佈', interaction:'固體原子核無損大角度動量偏折 (ΔE=0)'},
          INELASTIC_PLASMON: {short:'電漿子非彈散射', name:'價帶介電響應 / 電漿子激發', law:'Penn FPA 介電損失函數 Im[-1/ε(q,ω)]', interaction:'激發價帶電子產生二次電子 SE'},
          BOUNDARY_CROSS: {short:'界面司乃耳折射', name:'異質界面量子勢壘折射', law:'量子階梯勢壘穿透率 + 電子司乃耳定律', interaction:'跨越固–真界面隨內電位差折射出射'},
          DET_INLENS: {short:'In-Lens捕捉', name:'鏡筒內 In-Lens 軸向捕捉', law:'Glaser 浸沒磁場導引 + 高通濾波', interaction:'近軸 SE1 螺旋上升命中鏡筒內環形探頭'}
        },
        material_catalog: {
          Cu: {name:'Cu', category:'metal', Z_eff:29.0, density:8.96, Eg_eV:0.0, wf_eV:4.65},
          Si: {name:'Si', category:'semiconductor', Z_eff:14.0, density:2.33, Eg_eV:1.12, wf_eV:4.05}
        },
        physics_audit: {
          audited_tracks: 10, plausible_tracks: 10, audited_vertices: 16, plausible_vertices: 16, pass_rate_pct: 100.0,
          mechanism_counts: {INELASTIC_PLASMON: 6, ELASTIC: 5, BOUNDARY_CROSS: 3, DET_INLENS: 2},
          material_interaction_counts: {Cu: 9, Si: 5},
          all_points_all_detectors_sim: true, all_points_all_detectors_stored: true
        },
        scan_points: [
          {id:0, ix:1, iy:1, x_nm:0, y_nm:0, n_pe:4, structure:'M0_Cu_VDD (Cu)', n_tracks:10, n_detected:7, n_absorbed:2, n_escaped:1,
           det_counts:{det_inlens:2, det_etd:2, det_bse_annular:2, det_bse_low:1},
           stored_det_counts:{det_inlens:2, det_etd:2, det_bse_annular:2, det_bse_low:1}}
        ],
        tracks: [
          {id:1, pid:-1, pt:0, gen:0, sp:'PE', fate:'absorbed_specimen', fg:'absorbed_specimen', det:'試片內能量耗盡吸收 (M0_Cu_VDD · Cu)', det_id:null, seg_id:null, e0:700, e1:1.2, plen:38.5, tof:null, b_proc:'一次電子束入射', b_vol:'Vacuum', b_mat:'Vacuum', e_vol:'M0_Cu_VDD', e_mat:'Cu', b_pt:[0,0,85], e_pt:[2,-1,-35], ok:1, mechs:['INELASTIC_PLASMON','ELASTIC'], mats:['Cu'], children:[2,3,4,5], vtx:[[0,0,0,'電漿子非彈散射',22.4,'INELASTIC_PLASMON','M0_Cu_VDD','Cu',1,'合理：Cu (激發金屬費米海) 介電非彈損失 ΔE=22.4eV'],[1,-0.5,-18,'Mott彈性散射',0.0,'ELASTIC','M0_Cu_VDD','Cu',1,'合理：Cu (Z=29.0) 實體內彈性庫侖碰撞，ΔE=0']], pts:[0,0,85,0,0,0,1,-0.5,-18,2,-1,-35]},
          {id:2, pid:1, pt:0, gen:1, sp:'BSE', fate:'det_bse_q0', fg:'det_bse_annular', det:'環形 BSE 扇區 A (Q0)', det_id:2, seg_id:0, e0:520, e1:488.4, plen:96.2, tof:0.42, b_proc:'大角度彈性背向散射', b_vol:'M0_Cu_VDD', b_mat:'Cu', e_vol:'BSE_Sector0', e_mat:'Si', b_pt:[2,-1,-35], e_pt:[45,26,88], ok:1, mechs:['ELASTIC','BOUNDARY_CROSS'], mats:['Cu','Si'], children:[], vtx:[[14,8,0,'界面司乃耳折射',4.1,'BOUNDARY_CROSS','M0_Cu_VDD','Cu',1,'合理：跨越 M0_Cu_VDD (Cu) 異質邊界']], pts:[2,-1,-35,14,8,0,30,17,45,45,26,88]},
          {id:3, pid:1, pt:0, gen:1, sp:'SE1', fate:'det_inlens', fg:'det_inlens', det:'In-Lens / TTL 鏡筒內探測器', det_id:1, seg_id:0, e0:14.8, e1:11.6, plen:89.5, tof:2.14, b_proc:'游離散射二次電子 (M0_Cu_VDD · Cu)', b_vol:'M0_Cu_VDD', b_mat:'Cu', e_vol:'InLens_Det', e_mat:'Si', b_pt:[0,0,0], e_pt:[2,1,88], ok:1, mechs:['INELASTIC_PLASMON','DET_INLENS'], mats:['Cu'], children:[], vtx:[[0,0,0,'In-Lens捕捉',11.6,'DET_INLENS','InLens_Det','Si',1,'合理：抵達敏感探測器 InLens_Det (Si) 轉換訊號']], pts:[0,0,0,4,3,28,2,1,88]},
          {id:4, pid:1, pt:0, gen:1, sp:'SE1', fate:'det_etd', fg:'det_etd', det:'ETD 側向二次電子探測器 (+300V)', det_id:0, seg_id:0, e0:12.1, e1:310.8, plen:94.0, tof:2.65, b_proc:'游離散射二次電子 (M0_Cu_VDD · Cu)', b_vol:'M0_Cu_VDD', b_mat:'Cu', e_vol:'ETD_Scint', e_mat:'SiO2', b_pt:[0,0,0], e_pt:[78,12,68], ok:1, mechs:['BOUNDARY_CROSS'], mats:['Cu'], children:[], vtx:[], pts:[0,0,0,22,4,26,78,12,68]},
          {id:5, pid:1, pt:0, gen:1, sp:'BSE', fate:'det_bse_front', fg:'det_bse_low', det:'前側低角度 BSE 探測器 (+Y)', det_id:2, seg_id:4, e0:460, e1:435.0, plen:112.0, tof:0.51, b_proc:'掠角彈性背向散射', b_vol:'M0_Cu_VDD', b_mat:'Cu', e_vol:'BSE_LowAngle_Front', e_mat:'Si', b_pt:[1,-1,-12], e_pt:[8,82,28], ok:1, mechs:['ELASTIC'], mats:['Cu'], children:[], vtx:[], pts:[1,-1,-12,4,28,4,8,82,28]}
        ]
      }
    }];
  }

  function currentCase() {
    return simCases[activeCaseIdx] || null;
  }

  function decodeChannelImage(caseId, chName, dataUrl) {
    const key = caseId + '::' + chName;
    if (channelBuffers.has(key)) return Promise.resolve(channelBuffers.get(key));
    return new Promise(resolve => {
      const img = new Image();
      img.onload = () => {
        const w = Math.max(1, img.naturalWidth || 128), h = Math.max(1, img.naturalHeight || 128);
        const c = document.createElement('canvas'); c.width = w; c.height = h;
        const ctx = c.getContext('2d');
        ctx.drawImage(img, 0, 0);
        const raw = ctx.getImageData(0, 0, w, h).data;
        const arr = new Float32Array(w * h);
        for (let i = 0; i < w * h; i++) {
          arr[i] = (0.299 * raw[i * 4] + 0.587 * raw[i * 4 + 1] + 0.114 * raw[i * 4 + 2]) / 255;
        }
        const entry = {w, h, data: arr};
        channelBuffers.set(key, entry);
        resolve(entry);
      };
      img.onerror = () => {
        const entry = {w: 64, h: 64, data: new Float32Array(64 * 64)};
        channelBuffers.set(key, entry);
        resolve(entry);
      };
      img.src = dataUrl;
    });
  }

  function lutColor(t, lut) {
    const x = Math.max(0, Math.min(1, t));
    if (lut === 'cyan') {
      return [Math.round(14 + 215 * (x ** 1.25)), Math.round(28 + 222 * (x ** 0.92)), Math.round(38 + 205 * (x ** 0.82))];
    }
    if (lut === 'inferno') {
      const r = Math.min(1, Math.max(0, 1.55 * x - 0.05));
      const g = Math.min(1, Math.max(0, 1.45 * (x - 0.28)));
      const b = x < 0.5 ? x * 1.35 : Math.max(0, 1.35 - 1.5 * (x - 0.5)) + (x > 0.82 ? (x - 0.82) * 3 : 0);
      return [Math.round(r * 255), Math.round(g * 255), Math.round(Math.min(1, b) * 255)];
    }
    if (lut === 'viridis') {
      const r = Math.max(0, Math.min(1, 0.267 + x * (-0.1 + 0.82 * x)));
      const g = Math.max(0, Math.min(1, 0.005 + 0.88 * x));
      const b = Math.max(0, Math.min(1, 0.33 + 0.55 * Math.sin(x * Math.PI * 0.85)));
      return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
    }
    if (lut === 'rdbu') {
      if (x < 0.5) {
        const u = x * 2;
        return [Math.round(35 + 205 * u), Math.round(85 + 155 * u), Math.round(185 + 55 * u)];
      }
      const u = (x - 0.5) * 2;
      return [Math.round(240 - 25 * u), Math.round(240 - 175 * u), Math.round(240 - 190 * u)];
    }
    const v = Math.round(x * 255);
    return [v, v, v];
  }

  function getActiveCondition(c) {
    if (!c || !Array.isArray(c.conditions) || !c.conditions.length) return null;
    const idx = Math.max(0, Math.min(c.conditions.length - 1, activeConditionIdx));
    return c.conditions[idx];
  }

  function resolveActiveViews(c) {
    if (!c) return [];
    const cond = getActiveCondition(c);
    if (cond && cond.views) {
      const flts = cond.energy_filters || {};
      const flt = flts[activeEnergyFilterKey] || Object.values(flts)[0] || {inlens_ch: 'InLens', label: '0 V Open'};
      const inlensSrc = cond.views[flt.inlens_ch] ? flt.inlens_ch : 'InLens';
      const orderedKeys = [
        'InLens', 'ETD',
        'BSE_Sector_A', 'BSE_Sector_B', 'BSE_Sector_C', 'BSE_Sector_D',
        'BSE_LOW_FRONT', 'BSE_LOW_REAR'
      ];
      const out = [];
      for (const k of orderedKeys) {
        const rawKey = k === 'InLens' ? inlensSrc : k;
        if (!cond.views[rawKey]) continue;
        const meta = VIEW_DISPLAY_META[k] || [k, ''];
        out.push({
          key: k,
          rawKey,
          bufferKey: c.id + '::cond:' + cond.id + ':' + rawKey,
          dataUrl: cond.views[rawKey],
          snr: cond.snr_by_view?.[rawKey] ?? c.snr_by_channel?.[k] ?? null,
          label: k === 'InLens' && flt.inlens_ch !== 'InLens' ? ('鏡筒頂視 · ' + (flt.label.split(' ')[0] || '濾波')) : meta[0],
          dirTag: meta[1]
        });
      }
      for (const [rawKey, url] of Object.entries(cond.views)) {
        if (rawKey.startsWith('InLens_') || orderedKeys.includes(rawKey)) continue;
        const meta = VIEW_DISPLAY_META[rawKey] || [rawKey, ''];
        out.push({
          key: rawKey,
          rawKey,
          bufferKey: c.id + '::cond:' + cond.id + ':' + rawKey,
          dataUrl: url,
          snr: cond.snr_by_view?.[rawKey] ?? null,
          label: meta[0],
          dirTag: meta[1]
        });
      }
      return out;
    }
    return Object.entries(c.channels || {}).map(([k, url]) => {
      const meta = VIEW_DISPLAY_META[k] || [k, ''];
      return {
        key: k,
        rawKey: k,
        bufferKey: c.id + '::' + k,
        dataUrl: url,
        snr: c.snr_by_channel?.[k] ?? null,
        label: meta[0],
        dirTag: meta[1]
      };
    });
  }

  function decodeBufferByKey(bufKey, dataUrl) {
    if (channelBuffers.has(bufKey)) return Promise.resolve(channelBuffers.get(bufKey));
    return new Promise(resolve => {
      const img = new Image();
      img.onload = () => {
        const w = Math.max(1, img.naturalWidth || 128), h = Math.max(1, img.naturalHeight || 128);
        const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
        const ctx = cv.getContext('2d');
        ctx.drawImage(img, 0, 0);
        const raw = ctx.getImageData(0, 0, w, h).data;
        const arr = new Float32Array(w * h);
        for (let i = 0; i < w * h; i++) {
          arr[i] = (0.299 * raw[i * 4] + 0.587 * raw[i * 4 + 1] + 0.114 * raw[i * 4 + 2]) / 255;
        }
        const entry = {w, h, data: arr};
        channelBuffers.set(bufKey, entry);
        resolve(entry);
      };
      img.onerror = () => {
        const entry = {w: 64, h: 64, data: new Float32Array(64 * 64)};
        channelBuffers.set(bufKey, entry);
        resolve(entry);
      };
      img.src = dataUrl;
    });
  }

  async function ensureActiveViewsDecoded(c) {
    const items = resolveActiveViews(c);
    await Promise.all(items.map(it => decodeBufferByKey(it.bufferKey, it.dataUrl)));
    return items;
  }

  function buildChannelPresets(c, viewItems = null) {
    const items = viewItems || resolveActiveViews(c);
    const keys = items.map(v => v.key);
    const has = k => keys.includes(k);
    const presets = [];
    if (has('InLens')) {
      presets.push({key: 'single:InLens', label: '鏡筒頂視 (In-Lens)', recipe: {InLens: [true, 1, 1.0]}});
    }
    if (has('ETD')) {
      presets.push({key: 'single:ETD', label: '側向斜視 (ETD)', recipe: {ETD: [true, 1, 1.0]}});
    }
    if (has('InLens') && has('ETD')) {
      presets.push({key: 'mix:natural_se', label: '人眼標準 SE+ETD 立體', recipe: {InLens: [true, 1, 0.65], ETD: [true, 1, 0.45]}});
    }
    if (has('BSE_Sector_A') && has('BSE_Sector_B') && has('BSE_Sector_C') && has('BSE_Sector_D')) {
      presets.push({
        key: 'mix:bse_sum4',
        label: '四象限成分總和 (A+B+C+D)',
        recipe: {BSE_Sector_A: [true, 1, 1.0], BSE_Sector_B: [true, 1, 1.0], BSE_Sector_C: [true, 1, 1.0], BSE_Sector_D: [true, 1, 1.0]}
      });
      presets.push({
        key: 'mix:bse_topo_lr',
        label: '左右斜照浮雕 (A+D−B−C)',
        recipe: {BSE_Sector_A: [true, 1, 1.0], BSE_Sector_D: [true, 1, 1.0], BSE_Sector_B: [true, -1, 1.0], BSE_Sector_C: [true, -1, 1.0]}
      });
      if (has('InLens')) {
        presets.push({
          key: 'mix:se_bse_fusion',
          label: '表面形貌 + 深層成分疊合',
          recipe: {InLens: [true, 1, 0.65], BSE_Sector_A: [true, 1, 0.45], BSE_Sector_B: [true, 1, 0.45], BSE_Sector_C: [true, 1, 0.45], BSE_Sector_D: [true, 1, 0.45]}
        });
      }
    }
    if (has('BSE_LOW_FRONT') && has('BSE_LOW_REAR')) {
      presets.push({
        key: 'mix:low_grazing_diff',
        label: '前後掠角陰影 (Front−Rear)',
        recipe: {BSE_LOW_FRONT: [true, 1, 1.0], BSE_LOW_REAR: [true, -1, 1.0]}
      });
    }
    if (!presets.length) {
      for (const k of keys.slice(0, 6)) {
        presets.push({key: 'single:' + k, label: k, recipe: {[k]: [true, 1, 1.0]}});
      }
    }
    return presets;
  }

  function applyViewPresetRecipe(c, presetObj) {
    const items = resolveActiveViews(c);
    channelEnabled = {};
    channelPolarity = {};
    channelWeights = {};
    for (const it of items) {
      const spec = presetObj?.recipe?.[it.key];
      if (spec) {
        channelEnabled[it.key] = Boolean(spec[0]);
        channelPolarity[it.key] = spec[1] < 0 ? -1 : 1;
        channelWeights[it.key] = Number(spec[2]);
      } else if (presetObj?.weights?.[it.key]) {
        channelEnabled[it.key] = true;
        channelPolarity[it.key] = 1;
        channelWeights[it.key] = Number(presetObj.weights[it.key]);
      } else {
        channelEnabled[it.key] = false;
        channelPolarity[it.key] = 1;
        channelWeights[it.key] = 0.0;
      }
    }
    activePresetKey = presetObj?.key || 'custom';
  }

  async function selectSimCase(idx, focusNanoStage = false) {
    if (!simCases.length) return;
    activeCaseIdx = Math.max(0, Math.min(simCases.length - 1, idx));
    const c = currentCase();
    activeConditionIdx = 0;
    activeEnergyFilterKey = 'open_0v';
    await Promise.all(Object.entries(c.channels || {}).map(([k, url]) => decodeChannelImage(c.id, k, url)));
    const items = await ensureActiveViewsDecoded(c);
    const presets = buildChannelPresets(c, items);
    if (presets.length) {
      // Default to natural SE+ETD human-familiar blend or InLens depending on mode
      const cond = getActiveCondition(c);
      const isHV = cond && Number(cond.energy_eV) >= 4500;
      const defPreset = (isHV && presets.find(p => p.key === 'mix:bse_sum4'))
        || presets.find(p => p.key === 'mix:natural_se')
        || presets[0];
      applyViewPresetRecipe(c, defPreset);
    }

    nanoLayerVis = {};
    for (const m of (c.meshes || [])) nanoLayerVis[m.layer || 'Specimen'] = true;
    nanoSpeciesVis = {};
    for (const t of (c.tracks_by_species || [])) nanoSpeciesVis[t.species] = true;
    nanoFieldVis = true;

    selectedScanPointId = 'all';
    selectedTrackId = null;
    selectedVertexIdx = null;
    sampleMechFilter = 'all';
    sampleSpeciesVis = {};
    for (const [sp] of SAMPLE_SPECIES_META) sampleSpeciesVis[sp] = true;
    sampleFateVis = {};
    for (const [fg] of SAMPLE_FATE_META) sampleFateVis[fg] = true;
    if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);

    if (view) {
      view.setNanoCase(c, nanoEnabled || focusNanoStage);
      if (focusNanoStage) {
        nanoEnabled = true;
        sampleEnabled = false;
        syncNanoButtons();
        syncSampleButtons();
        view.focusNano();
      } else if (sampleEnabled) {
        syncSample3DScene(true);
      }
    }
    if (tab === 'sim') renderSimPanel();
    if (tab === 'interact') renderInteractPanel();
    drawCompositeSEM();
  }

  function computeCompositeBuffer() {
    const c = currentCase();
    if (!c) return null;
    const viewItems = resolveActiveViews(c);
    let w = 128, h = 128;
    const activeEntries = [];
    let absWeightSum = 0;
    let hasNegative = false;
    for (const it of viewItems) {
      const enabled = channelEnabled[it.key] !== false;
      const wt = Number(channelWeights[it.key] || 0);
      const pol = Number(channelPolarity[it.key] || 1) < 0 ? -1 : 1;
      if (!enabled || wt <= 0.001) continue;
      const entry = channelBuffers.get(it.bufferKey);
      if (!entry) continue;
      w = entry.w; h = entry.h;
      activeEntries.push([entry, wt * pol, it]);
      absWeightSum += wt;
      if (pol < 0) hasNegative = true;
    }
    const nPx = w * h;
    const rawMix = new Float32Array(nPx);
    const out = new Float32Array(nPx);
    if (!activeEntries.length) {
      lastRenormStats = null;
      return {w, h, values: out, activeLabel: '無啟用視角', snr: null};
    }

    for (let i = 0; i < nPx; i++) {
      let acc = 0;
      for (const [entry, signedWt] of activeEntries) {
        const srcIdx = entry.w === w && entry.h === h ? i : (Math.floor((i / w) * entry.h / h) * entry.w + Math.floor((i % w) * entry.w / w));
        acc += entry.data[srcIdx] * signedWt;
      }
      rawMix[i] = acc;
    }

    let qLo = 0, qHi = Math.max(1, absWeightSum);
    if (autoRenorm && nPx >= 16) {
      const stride = Math.max(1, Math.floor(nPx / 4096));
      const samp = [];
      for (let i = 0; i < nPx; i += stride) samp.push(rawMix[i]);
      samp.sort((a, b) => a - b);
      qLo = samp[Math.floor(samp.length * 0.006)];
      qHi = samp[Math.min(samp.length - 1, Math.floor(samp.length * 0.994))];
      if (qHi - qLo < 1e-5) {
        qLo = samp[0];
        qHi = samp[samp.length - 1];
      }
    } else if (hasNegative) {
      qLo = -0.5 * Math.max(1, absWeightSum);
      qHi = 0.5 * Math.max(1, absWeightSum);
    }

    const span = Math.max(1e-5, qHi - qLo);
    const contrast = imgContrast / 100;
    const bright = imgBrightness / 255;
    const invGamma = 1 / Math.max(0.15, imgGamma);
    let sum255 = 0, sumSq255 = 0;

    for (let i = 0; i < nPx; i++) {
      let u = (rawMix[i] - qLo) / span;
      u = Math.max(0, Math.min(1, u));
      if (autoRenorm) {
        // Human-familiar natural SEM tonal mapping: deep velvety dark floor (0.035) + smooth phosphor S-curve + crisp highlight headroom (0.972)
        const sCurve = u * u * (3 - 2 * u);
        u = 0.035 + 0.937 * (0.84 * u + 0.16 * sCurve);
      }
      let v = (u - 0.5) * contrast + 0.5 + bright;
      v = Math.max(0, Math.min(1, v));
      if (Math.abs(invGamma - 1) > 0.01) v = Math.pow(v, invGamma);
      out[i] = v;
      const v255 = v * 255;
      sum255 += v255;
      sumSq255 += v255 * v255;
    }

    const mean255 = sum255 / nPx;
    const std255 = Math.sqrt(Math.max(0, sumSq255 / nPx - mean255 * mean255));
    lastRenormStats = {lo: qLo, hi: qHi, mean255, std255, hasNegative};

    const cond = getActiveCondition(c);
    const condPrefix = cond ? (cond.energy_label + (cond.mode_badge && /PVC|EBI/i.test(cond.mode_badge) ? ' PVC' : '') + ' · ') : '';
    const viewDesc = activeEntries.length === 1
      ? activeEntries[0][2].key
      : ('合成 ' + activeEntries.length + ' 視角' + (hasNegative ? ' (差分浮雕)' : ''));
    // Effective SNR combines uncorrelated views in quadrature
    let snrSq = 0, snrWt = 0;
    for (const [, signedWt, it] of activeEntries) {
      if (it.snr != null) {
        snrSq += Math.abs(signedWt) * Number(it.snr);
        snrWt += Math.abs(signedWt);
      }
    }
    const effSnr = snrWt > 0 ? (snrSq / snrWt) * Math.sqrt(Math.min(2.2, activeEntries.length * 0.7 + 0.3)) : null;
    return {w, h, values: out, activeLabel: condPrefix + viewDesc, snr: effSnr};
  }

  const _offscreenSrc = document.createElement('canvas');

  function renderToCanvas(canvas, comp, drawCrosshair) {
    if (!canvas || !comp) return;
    const {w, h, values} = comp;
    if (_offscreenSrc.width !== w || _offscreenSrc.height !== h) {
      _offscreenSrc.width = w;
      _offscreenSrc.height = h;
    }
    const sCtx = _offscreenSrc.getContext('2d');
    const imgData = sCtx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const [r, g, b] = lutColor(values[i], imgLut);
      const o = i * 4;
      imgData.data[o] = r; imgData.data[o + 1] = g; imgData.data[o + 2] = b; imgData.data[o + 3] = 255;
    }
    sCtx.putImageData(imgData, 0, 0);

    const targetW = 512;
    const targetH = Math.max(160, Math.min(768, Math.round(targetW * (h / Math.max(1, w)))));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(_offscreenSrc, 0, 0, targetW, targetH);

    if (drawCrosshair) {
      ctx.save();
      ctx.strokeStyle = 'rgba(135, 230, 199, 0.88)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      if (profileAxis === 'h') {
        const y = Math.round(profileFrac * (targetH - 1)) + 0.5;
        ctx.moveTo(0, y); ctx.lineTo(targetW, y);
      } else {
        const x = Math.round(profileFrac * (targetW - 1)) + 0.5;
        ctx.moveTo(x, 0); ctx.lineTo(x, targetH);
      }
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawLineProfile(comp) {
    const pCanvas = $('profileCanvas');
    const c = currentCase();
    if (!pCanvas || !comp || !c) return;
    const W = pCanvas.clientWidth || 280, H = 68;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    pCanvas.width = Math.round(W * dpr); pCanvas.height = Math.round(H * dpr);
    const ctx = pCanvas.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    const {w, h, values} = comp;
    const samples = [];
    if (profileAxis === 'h') {
      const iy = Math.max(0, Math.min(h - 1, Math.round(profileFrac * (h - 1))));
      for (let ix = 0; ix < w; ix++) samples.push(values[iy * w + ix] * 255);
    } else {
      const ix = Math.max(0, Math.min(w - 1, Math.round(profileFrac * (w - 1))));
      for (let iy = 0; iy < h; iy++) samples.push(values[iy * w + ix] * 255);
    }
    if (!samples.length) return;
    let vmin = 255, vmax = 0, sum = 0;
    for (const v of samples) { if (v < vmin) vmin = v; if (v > vmax) vmax = v; sum += v; }
    const mean = sum / samples.length;

    ctx.strokeStyle = '#24323c';
    ctx.lineWidth = 1;
    for (const gy of [14, 34, 54]) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

    ctx.beginPath();
    samples.forEach((v, idx) => {
      const px = (idx / Math.max(1, samples.length - 1)) * (W - 8) + 4;
      const py = H - 6 - (v / 255) * (H - 12);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = '#87e6c7';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const fov = profileAxis === 'h' ? (c.fov_x_nm || c.span_nm || 240) : (c.fov_y_nm || c.span_nm || 240);
    const posNM = ((profileFrac - 0.5) * (profileAxis === 'h' ? (c.fov_y_nm || fov) : (c.fov_x_nm || fov))).toFixed(1);
    if ($('profileInfoLeft')) $('profileInfoLeft').textContent = (profileAxis === 'h' ? 'Y = ' : 'X = ') + posNM + ' nm (跨度 ' + Math.round(fov) + ' nm)';
    if ($('profileInfoRight')) $('profileInfoRight').textContent = 'ΔI ' + (vmax - vmin).toFixed(0) + ' · μ ' + mean.toFixed(0);
  }

  function syncFovAspectBoxes(c, comp) {
    const fovX = Number(c?.fov_x_nm || comp?.w || 240);
    const fovY = Number(c?.fov_y_nm || comp?.h || 240);
    const ratio = Math.max(0.55, Math.min(2.2, fovX / Math.max(1e-3, fovY)));
    const cssAspect = ratio.toFixed(4) + ' / 1';
    for (const id of ['semBox', 'pipCanvasWrap', 'interactScanMapBox']) {
      const el = $(id);
      if (el) el.style.setProperty('--fov-aspect', cssAspect);
    }
  }

  function drawCompositeSEM() {
    const comp = computeCompositeBuffer();
    const c = currentCase();
    if (!comp || !c) return;
    syncFovAspectBoxes(c, comp);
    renderToCanvas($('semCanvas'), comp, true);
    renderToCanvas($('pipCanvas'), comp, false);
    if ($('refSimCompareCanvas')) renderToCanvas($('refSimCompareCanvas'), comp, false);
    drawLineProfile(comp);

    const fovX = Number(c.fov_x_nm || c.span_nm || 240);
    const barNM = [200, 150, 100, 50, 20, 10].find(v => v <= fovX * 0.42) || Math.round(fovX * 0.25);
    if ($('semScaleText')) $('semScaleText').textContent = barNM + ' nm';
    if ($('semScaleBar')) $('semScaleBar').style.width = Math.round((barNM / fovX) * 180) + 'px';
    if ($('semChBadge')) $('semChBadge').textContent = comp.activeLabel;

    const snr = comp.snr;
    const firstActive = Object.keys(channelWeights).find(k => channelEnabled[k] !== false && (channelWeights[k] || 0) > 0.001);
    const dqe = firstActive && (c.dqe_by_channel?.[firstActive] ?? 0.72);
    if ($('pipTitle')) $('pipTitle').textContent = c.title;
    if ($('pipChannel')) $('pipChannel').textContent = comp.activeLabel;
    if ($('pipSNR')) $('pipSNR').textContent = snr != null ? ('SNR ' + Number(snr).toFixed(1)) : (c.recipe?.energy_label || '');
    if ($('recipeSNR')) $('recipeSNR').textContent = snr != null ? Number(snr).toFixed(1) : '—';
    if ($('recipeDQE')) $('recipeDQE').textContent = dqe != null ? Number(dqe).toFixed(2) : '0.74';
    if ($('renormStatsBar') && lastRenormStats) {
      $('renormStatsBar').innerHTML = '<span>原始合成 [' + lastRenormStats.lo.toFixed(2) + ', ' + lastRenormStats.hi.toFixed(2) + '] → 人眼 SEM [9, 248]</span>'
        + '<span>μ=' + lastRenormStats.mean255.toFixed(0) + ' · σ=' + lastRenormStats.std255.toFixed(0) + '</span>';
    }
    if (tab === 'interact') drawInteractScanMap();
  }

  function downloadCurrentSEMPNG() {
    const comp = computeCompositeBuffer();
    const c = currentCase();
    if (!comp || !c) return;
    const tmp = document.createElement('canvas');
    renderToCanvas(tmp, comp, false);
    const W = tmp.width, H = tmp.height + 38;
    const out = document.createElement('canvas'); out.width = W; out.height = H;
    const ctx = out.getContext('2d');
    ctx.fillStyle = '#0b1015'; ctx.fillRect(0, 0, W, H);
    ctx.drawImage(tmp, 0, 0, W, tmp.height);
    ctx.fillStyle = '#87e6c7';
    ctx.font = '12px Consolas, monospace';
    ctx.fillText('SEMVision G10e · ' + c.title + ' [' + comp.activeLabel + ' · FOV ' + Math.round(c.fov_x_nm || 540) + 'x' + Math.round(c.fov_y_nm || 540) + ' nm]', 10, tmp.height + 23);
    const url = out.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = (c.id || 'vsem_g10e') + '_' + comp.activeLabel.replace(/[^a-zA-Z0-9_-]+/g, '_') + '.png';
    a.click();
    notify('已下載目前高解析 SEM 模擬影像 PNG');
  }

  function renderSimPanel() {
    const c = currentCase();
    if (!c) { $('simPanel').innerHTML = '<p>尚無載入模擬案例。</p>'; return; }
    const viewItems = resolveActiveViews(c);
    const presets = buildChannelPresets(c, viewItems);
    const cond = getActiveCondition(c);
    const rec = c.recipe || {};
    const layers = [...new Set((c.meshes || []).map(m => m.layer || 'Specimen'))];
    const speciesList = c.tracks_by_species || [];

    let html = '<div class="sim-sec"><div class="section-head"><span>1. 半導體試片與寬視野參數</span><span>' + simCases.length + ' CASES</span></div>'
      + '<select id="simCaseSelect" class="sim-select" aria-label="選擇模擬試片案例">'
      + simCases.map((item, idx) => '<option value="' + idx + '" ' + (idx === activeCaseIdx ? 'selected' : '') + '>' + esc(item.title) + '</option>').join('')
      + '</select>'
      + '<div class="recipe-grid">'
      + '<div class="recipe-cell"><small>著陸能量</small><b>' + esc(cond?.energy_label || rec.energy_label || '1.0 kV') + '</b></div>'
      + '<div class="recipe-cell"><small>作用深度 R_KO</small><b>' + (cond?.r_ko_nm ? (cond.r_ko_nm + ' nm') : esc((rec.current_pA ?? 50) + ' pA')) + '</b></div>'
      + '<div class="recipe-cell"><small>電荷 / ACC</small><b>' + esc(cond?.acc_mode || rec.acc_mode || 'OFF') + '</b></div>'
      + '<div class="recipe-cell"><small>視野 FOV</small><b>' + Math.round(c.fov_x_nm || c.span_nm || 540) + '×' + Math.round(c.fov_y_nm || c.span_nm || 540) + ' nm</b></div>'
      + '<div class="recipe-cell"><small>合成 SNR</small><b id="recipeSNR">—</b></div>'
      + '<div class="recipe-cell"><small>探測 DQE</small><b id="recipeDQE">—</b></div>'
      + '</div>';

    if (Array.isArray(c.conditions) && c.conditions.length) {
      const flts = cond?.energy_filters || {};
      const fltEntries = Object.entries(flts);
      html += '<div class="cond-box">'
        + '<div class="section-head"><span>SEM 拍攝條件切換 (Landing Energy / PVC)</span><span>' + c.conditions.length + ' 組物理條件</span></div>'
        + '<div class="cond-pills">'
        + c.conditions.map((cd, cIdx) => '<button class="cond-pill ' + (cIdx === activeConditionIdx ? 'active' : '') + '" data-cond-idx="' + cIdx + '" title="' + esc(cd.desc || cd.label) + '">'
            + '<b>' + esc(cd.energy_label) + ' · ' + esc(cd.mode_badge || '') + '</b>'
            + '<small>R_KO ≈ ' + cd.r_ko_nm + ' nm · ' + esc(cd.acc_mode || 'OFF') + '</small>'
            + '</button>').join('')
        + '</div>'
        + (fltEntries.length > 1
            ? '<div style="font-size:10.5px;color:#93aeb8;margin-top:7px">In-Lens 鏡筒能量濾波器 (Energy Filter)：</div>'
              + '<div class="efilter-pills">'
              + fltEntries.map(([fk, fv]) => '<button class="efilter-pill ' + (fk === activeEnergyFilterKey ? 'active' : '') + '" data-efilter-key="' + esc(fk) + '" title="' + esc(fv.label) + '">' + esc(fv.label) + '</button>').join('')
              + '</div>'
            : '')
        + (cond?.desc ? '<div class="cond-desc-bar">' + esc(cond.desc) + '</div>' : '')
        + '</div>';
    }
    if (c.reference_comparison) {
      const rf = c.reference_comparison;
      html += '<div class="ref-cmp-box">'
        + '<div class="section-head"><span>1B. 論文實測參考 CD-SEM · 逆向非理想 3D 對照</span>'
        + '<span class="vtx-ok-pill">' + esc(rf.match_badge || 'SSIM 對齊 ✓') + '</span></div>'
        + '<div class="ref-cmp-grid">'
        + (rf.layout_b64 ? '<div class="ref-cmp-card"><img src="' + rf.layout_b64 + '" alt="原始方正 GDS Layout"><small>① 原始方正 Layout</small></div>' : '')
        + (rf.ref_sem_b64 ? '<div class="ref-cmp-card"><img src="' + rf.ref_sem_b64 + '" alt="論文實測參考 CD-SEM"><small>② 論文實測 CD-SEM</small></div>' : '')
        + '<div class="ref-cmp-card"><canvas id="refSimCompareCanvas" width="192" height="192"></canvas><small>③ VSEM 逆向 3D 模擬</small></div>'
        + '</div>'
        + '<div style="color:#b7ced7;font-size:10.3px">' + esc(rf.citation || '') + '</div>'
        + (Array.isArray(rf.nonideal_tags) && rf.nonideal_tags.length
            ? '<div class="ref-tag-row">' + rf.nonideal_tags.map(t => '<span class="ref-tag">' + esc(t) + '</span>').join('') + '</div>'
            : '')
        + '</div>';
    }
    html += '</div>';

    html += '<div class="sim-sec"><div class="section-head"><span>2. 多視角探測器自由合成與人眼 SEM 影像</span><button class="detail-foot-btn" id="semZoomBtn" title="放大檢視影像">' + icon('screen') + '放大</button></div>'
      + '<div class="sem-viewport-box" id="semBox" title="點擊或拖曳移動量測剖面線"><canvas id="semCanvas" width="512" height="512"></canvas>'
      + '<div class="sem-overlay-bar"><span><i class="sem-scale-line" id="semScaleBar" style="width:42px"></i><b id="semScaleText">100 nm</b></span><span id="semChBadge">InLens</span></div></div>'
      + '<div class="preset-chips">'
      + presets.map(p => '<button class="preset-chip ' + (p.key === activePresetKey ? 'active' : '') + '" data-sim-preset="' + esc(p.key) + '">' + esc(p.label) + '</button>').join('')
      + '</div>'
      + '<div style="font-size:10.8px;color:#93aeb8;margin-top:8px;display:flex;justify-content:space-between"><span>勾選任意探測器視角合成 (+ 疊加 / − 差分浮雕)</span><span>權重</span></div>'
      + '<div class="view-synth-list">'
      + viewItems.map(it => {
          const on = channelEnabled[it.key] !== false && (channelWeights[it.key] || 0) > 0.001;
          const pol = Number(channelPolarity[it.key] || 1) < 0 ? -1 : 1;
          const val = Math.round((channelWeights[it.key] || 0) * 100);
          return '<div class="view-synth-row ' + (on ? '' : 'off') + '">'
            + '<input type="checkbox" data-view-chk="' + esc(it.key) + '" ' + (on ? 'checked' : '') + ' aria-label="啟用 ' + esc(it.label) + '">'
            + '<span class="v-lbl" data-view-lbl="' + esc(it.key) + '" title="' + esc(it.label + (it.dirTag ? ' · ' + it.dirTag : '')) + '">' + esc(it.label) + '</span>'
            + '<button class="polarity-btn ' + (pol < 0 ? 'neg' : '') + '" data-view-pol="' + esc(it.key) + '" title="切換加總 (+) 或差分浮雕 (−)">' + (pol < 0 ? '−' : '+') + '</button>'
            + '<input type="range" min="0" max="150" value="' + val + '" data-ch-slider="' + esc(it.key) + '">'
            + '<span class="mixer-val" id="chv-' + esc(it.key) + '">' + (on ? ((pol < 0 ? '−' : '') + val + '%') : '0%') + '</span>'
            + '</div>';
        }).join('')
      + '</div>'
      + '<div class="renorm-box">'
      + '<label class="toggle-line" style="margin:0;font-size:11.5px"><input type="checkbox" id="autoRenormChk" ' + (autoRenorm ? 'checked' : '') + '><b>合成後自動 Re-Normalize 至標準人眼 SEM 灰階階調</b></label>'
      + '<div class="renorm-stats" id="renormStatsBar"><span>自動拉伸動態範圍 P0.6–P99.4</span><span>—</span></div>'
      + '</div>'
      + '<div class="ctrl-grid">'
      + '<label><span>對比 (' + imgContrast + '%)</span><input id="ctrlContrast" type="range" min="50" max="240" value="' + imgContrast + '"></label>'
      + '<label><span>亮度 (' + (imgBrightness >= 0 ? '+' : '') + imgBrightness + ')</span><input id="ctrlBright" type="range" min="-60" max="60" value="' + imgBrightness + '"></label>'
      + '<label><span>Gamma (' + imgGamma.toFixed(2) + ')</span><input id="ctrlGamma" type="range" min="35" max="240" value="' + Math.round(imgGamma * 100) + '"></label>'
      + '<label><span>色階 LUT</span><select id="ctrlLut" class="sim-select" style="margin-top:0;padding:3px 6px">'
      + [['gray','標準人眼 SEM 灰階'],['cyan','G10e 青藍'],['inferno','熱輻射 Inferno'],['viridis','Viridis'],['rdbu','電位對比 RdBu']].map(([v,n])=>'<option value="'+v+'" '+(v===imgLut?'selected':'')+'>'+n+'</option>').join('')
      + '</select></label></div></div>';

    html += '<div class="sim-sec"><div class="section-head"><span>3. 校準 nm 強度剖面量測 (Line Profile)</span>'
      + '<button class="detail-foot-btn" id="toggleProfileAxis">' + (profileAxis === 'h' ? '水平 X 剖面' : '垂直 Y 剖面') + '</button></div>'
      + '<div class="profile-wrap"><canvas id="profileCanvas"></canvas>'
      + '<div class="profile-meta"><span id="profileInfoLeft">—</span><span id="profileInfoRight">—</span></div></div></div>';

    html += '<div class="sim-sec"><div class="section-head"><span>4. 3D 奈米試片對照與逐層剝離</span></div>'
      + '<div class="detail-actions" style="margin-bottom:7px">'
      + '<button class="secondary-btn accent-btn" id="simTopDownSemBtn" title="將右側 3D 試片切換為 1:1 nm 俯視角 (+X 向右、+Y 向上)，與上方 2D SEM 影像一對一對齊">' + icon('sample') + '1:1 俯視對齊 SEM</button>'
      + '<button class="secondary-btn ' + (sampleEnabled ? 'accent-btn' : '') + '" id="simSampleIsoBtn" title="以 1:1 nm 等角 3D 檢視多層試片結構">' + icon('cube') + '1:1 等角 3D 試片</button>'
      + '</div>'
      + '<div class="detail-actions" style="margin-bottom:7px">'
      + '<button class="secondary-btn ' + (nanoEnabled ? 'accent-btn' : '') + '" id="simNanoToggle">' + icon('nano') + (nanoEnabled ? '已顯示載台疊圖' : '在機台載台疊圖') + '</button>'
      + '<button class="secondary-btn" id="simNanoFocus">' + icon('target') + '聚焦機台載台</button>'
      + '</div>';
    if (layers.length) {
      html += '<div style="font-size:11px;color:var(--faint);margin-top:4px">結構層剝離 (Layer Peel · 支援 1:1 試片與載台)</div><div class="check-grid">'
        + layers.map(l => '<label class="check-item"><input type="checkbox" data-nano-layer="' + esc(l) + '" ' + (nanoLayerVis[l] !== false ? 'checked' : '') + '><span>' + esc(l) + '</span></label>').join('')
        + '</div>';
    }
    if (speciesList.length) {
      html += '<div style="font-size:11px;color:var(--faint);margin-top:8px">3D 電子散射軌跡物種</div><div class="check-grid">'
        + speciesList.map(s => '<label class="check-item"><input type="checkbox" data-nano-species="' + esc(s.species) + '" ' + (nanoSpeciesVis[s.species] !== false ? 'checked' : '') + '><i class="swatch-dot" style="background:' + esc(s.color) + '"></i><span>' + esc(s.species) + ' (' + s.count + ')</span></label>').join('')
        + '</div>';
    }
    if (c.field_slice) {
      html += '<label class="toggle-line" style="margin-top:8px"><input type="checkbox" id="nanoFieldChk" ' + (nanoFieldVis ? 'checked' : '') + '>顯示 3D 靜電位／電場切面 (' + esc(c.field_slice.label || 'Potential V') + ')</label>';
    }
    html += '<div class="detail-actions" style="margin-top:10px"><button class="secondary-btn accent-btn" id="dlSemPngBtn">' + icon('download') + '下載目前 SEM 影像 (PNG)</button></div></div>';

    $('simPanel').innerHTML = html;
    wireSimPanelEvents(presets);
    drawCompositeSEM();
  }

  function align3DTopDownWithSEM(keepCurrentTab = true) {
    const c = currentCase();
    if (!c || !view) return;
    if (!sampleEnabled) {
      toggleSampleMode(true, false, keepCurrentTab);
    } else {
      syncSample3DScene(false);
    }
    view.focusSampleTopDownSEM(c.fov_x_nm || c.span_nm || 540);
    preset = 'sem_top';
    if ($('viewName')) $('viewName').textContent = views.sem_top;
    if (tab === 'sim') renderSimPanel();
    notify('已將 3D 試片切至 1:1 俯視角 (+X 向右、+Y 向上，與 2D SEM 影像完全一對一對齊)');
  }

  function wireSimPanelEvents(presets) {
    $('simCaseSelect').onchange = e => selectSimCase(Number(e.target.value), nanoEnabled);
    $('simPanel').querySelectorAll('[data-cond-idx]').forEach(btn => {
      btn.onclick = async () => {
        const c = currentCase();
        if (!c) return;
        activeConditionIdx = Number(btn.dataset.condIdx);
        const cond = getActiveCondition(c);
        if (cond && cond.energy_filters && !cond.energy_filters[activeEnergyFilterKey]) {
          activeEnergyFilterKey = Object.keys(cond.energy_filters)[0] || 'open_0v';
        }
        await ensureActiveViewsDecoded(c);
        renderSimPanel();
        notify('已切換 SEM 拍攝條件：' + (cond?.label || ''));
      };
    });
    $('simPanel').querySelectorAll('[data-efilter-key]').forEach(btn => {
      btn.onclick = async () => {
        const c = currentCase();
        if (!c) return;
        activeEnergyFilterKey = btn.dataset.efilterKey;
        if (!channelEnabled.InLens || (channelWeights.InLens || 0) < 0.05) {
          channelEnabled.InLens = true;
          channelWeights.InLens = 1.0;
          channelPolarity.InLens = 1;
        }
        await ensureActiveViewsDecoded(c);
        renderSimPanel();
        const fltLbl = getActiveCondition(c)?.energy_filters?.[activeEnergyFilterKey]?.label || activeEnergyFilterKey;
        notify('已套用鏡筒能量濾波器：' + fltLbl);
      };
    });
    $('simPanel').querySelectorAll('[data-sim-preset]').forEach(btn => {
      btn.onclick = () => {
        const found = presets.find(p => p.key === btn.dataset.simPreset);
        if (!found) return;
        applyViewPresetRecipe(currentCase(), found);
        renderSimPanel();
      };
    });
    $('simPanel').querySelectorAll('[data-view-chk]').forEach(chk => {
      chk.onchange = () => {
        const k = chk.dataset.viewChk;
        channelEnabled[k] = chk.checked;
        if (chk.checked && (channelWeights[k] || 0) < 0.05) channelWeights[k] = 0.85;
        activePresetKey = 'custom';
        renderSimPanel();
      };
    });
    $('simPanel').querySelectorAll('[data-view-lbl]').forEach(lbl => {
      lbl.onclick = () => {
        const k = lbl.dataset.viewLbl;
        const chk = $('simPanel').querySelector('[data-view-chk="' + k + '"]');
        if (chk) { chk.checked = !chk.checked; chk.onchange(); }
      };
    });
    $('simPanel').querySelectorAll('[data-view-pol]').forEach(btn => {
      btn.onclick = () => {
        const k = btn.dataset.viewPol;
        channelPolarity[k] = (Number(channelPolarity[k] || 1) < 0) ? 1 : -1;
        channelEnabled[k] = true;
        if ((channelWeights[k] || 0) < 0.05) channelWeights[k] = 1.0;
        activePresetKey = 'custom';
        renderSimPanel();
      };
    });
    $('simPanel').querySelectorAll('[data-ch-slider]').forEach(sl => {
      sl.oninput = () => {
        const k = sl.dataset.chSlider;
        const v = Number(sl.value) / 100;
        channelWeights[k] = v;
        channelEnabled[k] = v > 0.005;
        activePresetKey = 'custom';
        const pol = Number(channelPolarity[k] || 1) < 0 ? -1 : 1;
        const lbl = $('chv-' + k);
        if (lbl) lbl.textContent = channelEnabled[k] ? ((pol < 0 ? '−' : '') + sl.value + '%') : '0%';
        const row = sl.closest('.view-synth-row');
        if (row) {
          row.classList.toggle('off', !channelEnabled[k]);
          const chk = row.querySelector('input[type=checkbox]');
          if (chk) chk.checked = channelEnabled[k];
        }
        $('simPanel').querySelectorAll('[data-sim-preset]').forEach(b => b.classList.remove('active'));
        drawCompositeSEM();
      };
    });
    if ($('autoRenormChk')) {
      $('autoRenormChk').onchange = e => {
        autoRenorm = e.target.checked;
        drawCompositeSEM();
      };
    }
    $('ctrlContrast').oninput = e => { imgContrast = Number(e.target.value); e.target.previousElementSibling.textContent = '對比 (' + imgContrast + '%)'; drawCompositeSEM(); };
    $('ctrlBright').oninput = e => { imgBrightness = Number(e.target.value); e.target.previousElementSibling.textContent = '亮度 (' + (imgBrightness >= 0 ? '+' : '') + imgBrightness + ')'; drawCompositeSEM(); };
    $('ctrlGamma').oninput = e => { imgGamma = Number(e.target.value) / 100; e.target.previousElementSibling.textContent = 'Gamma (' + imgGamma.toFixed(2) + ')'; drawCompositeSEM(); };
    $('ctrlLut').onchange = e => { imgLut = e.target.value; drawCompositeSEM(); };
    $('toggleProfileAxis').onclick = () => { profileAxis = profileAxis === 'h' ? 'v' : 'h'; renderSimPanel(); };

    const semBox = $('semBox');
    let draggingScan = false;
    const updateScanFromEvent = e => {
      const r = semBox.getBoundingClientRect();
      const fx = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
      const fy = Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height)));
      profileFrac = profileAxis === 'h' ? fy : fx;
      drawCompositeSEM();
    };
    semBox.addEventListener('pointerdown', e => { draggingScan = true; updateScanFromEvent(e); });
    semBox.addEventListener('pointermove', e => { if (draggingScan) updateScanFromEvent(e); });
    window.addEventListener('pointerup', () => { draggingScan = false; }, {once: false});

    $('semZoomBtn').onclick = openSemLightbox;
    $('dlSemPngBtn').onclick = downloadCurrentSEMPNG;
    if ($('simTopDownSemBtn')) $('simTopDownSemBtn').onclick = () => align3DTopDownWithSEM(true);
    if ($('simSampleIsoBtn')) $('simSampleIsoBtn').onclick = () => { toggleSampleMode(true, true, true); renderSimPanel(); };
    $('simNanoToggle').onclick = () => toggleNanoMode(!nanoEnabled, false);
    $('simNanoFocus').onclick = () => toggleNanoMode(true, true);

    $('simPanel').querySelectorAll('[data-nano-layer]').forEach(chk => {
      chk.onchange = () => {
        const lk = chk.dataset.nanoLayer;
        nanoLayerVis[lk] = chk.checked;
        view?.setNanoLayerVisible(lk, chk.checked);
        view?.setSampleLayerVisible(lk, chk.checked);
      };
    });
    $('simPanel').querySelectorAll('[data-nano-species]').forEach(chk => {
      chk.onchange = () => {
        const sp = chk.dataset.nanoSpecies;
        nanoSpeciesVis[sp] = chk.checked;
        view?.setNanoSpeciesVisible(sp, chk.checked);
      };
    });
    if ($('nanoFieldChk')) {
      $('nanoFieldChk').onchange = e => {
        nanoFieldVis = e.target.checked;
        view?.setNanoFieldVisible(nanoFieldVis);
        view?.setSampleFieldVisible(nanoFieldVis);
      };
    }
  }

  function openSemLightbox() {
    const comp = computeCompositeBuffer();
    const c = currentCase();
    if (!comp || !c) return;
    const tmp = document.createElement('canvas');
    renderToCanvas(tmp, comp, false);
    showDialog(c.title + ' · ' + comp.activeLabel,
      '<div class="dialog-copy" style="text-align:center"><img src="' + tmp.toDataURL('image/png') + '" alt="SEM Micrograph" style="width:100%;max-width:512px;border-radius:6px;border:1px solid #3c4d57;image-rendering:auto"><p style="font-size:12.5px;color:#9eb3bc">' + esc(c.subtitle || '') + ' · FOV ' + Math.round(c.fov_x_nm || c.span_nm || 540) + '×' + Math.round(c.fov_y_nm || c.span_nm || 540) + ' nm</p></div>');
  }

  function syncNanoButtons() {
    const btn = document.querySelector('[data-action="nano"]');
    if (btn) { btn.classList.toggle('active', nanoEnabled); btn.setAttribute('aria-pressed', checked(nanoEnabled)); }
    $('nanoQuickBtn')?.classList.toggle('active', nanoEnabled);
  }

  function syncSampleButtons() {
    const btn = document.querySelector('[data-action="sample"]');
    if (btn) { btn.classList.toggle('active', sampleEnabled); btn.setAttribute('aria-pressed', checked(sampleEnabled)); }
    $('sampleQuickBtn')?.classList.toggle('active', sampleEnabled);
    if ($('viewportBottom')) $('viewportBottom').hidden = sampleEnabled;
    if ($('sampleHudBadge')) $('sampleHudBadge').hidden = !sampleEnabled;
    if (sampleEnabled) {
      const c = currentCase();
      if ($('stageBannerEyebrow')) $('stageBannerEyebrow').textContent = sampleDetectedOnly ? '1:1 NM DETECTED ELECTRONS & PHYSICS AUDIT' : '1:1 NM SPECIMEN INTERACTION MODE';
      if ($('stageBannerTitle')) $('stageBannerTitle').innerHTML = 'Sample <strong>1:1 nm</strong>';
      if ($('stageBannerSub')) $('stageBannerSub').innerHTML = esc(c?.title || '微觀試片') + '<span> / </span>' + (sampleDetectedOnly ? '只看探測器捕捉電子 · 物理機制與反應合理性稽核' : '單點電子束軌跡、物理定律與探測器去向');
    } else {
      if ($('stageBannerEyebrow')) $('stageBannerEyebrow').textContent = 'DEFECT REVIEW & EBI SEM';
      if ($('stageBannerTitle')) $('stageBannerTitle').innerHTML = 'SEMVision <strong>G10e</strong>';
      if ($('stageBannerSub')) $('stageBannerSub').innerHTML = '晶圓缺陷複檢<span> / </span>多視角電子束模擬與量測';
    }
  }

  function computeAdaptivePct(eligibleCount) {
    if (!eligibleCount || eligibleCount <= 220) return 100;
    return Math.max(12, Math.min(100, Math.round(22000 / eligibleCount)));
  }

  function isDetectedFateGroup(fg) {
    return String(fg || '').startsWith('det_');
  }

  function getSampleFilteredState() {
    const c = currentCase();
    const inter = c?.interaction || {scan_points: [], tracks: []};
    const allTracks = inter.tracks || [];
    const byTrackId = new Map(allTracks.map(t => [Number(t.id), t]));
    const pointScopedTracks = selectedScanPointId === 'all'
      ? allTracks
      : allTracks.filter(t => Number(t.pt) === Number(selectedScanPointId));

    //Causal parent helper when "只看探測器捕捉電子" + "顯示入射母電子鏈" are active
    const causalParentIds = new Set();
    if (sampleDetectedOnly && sampleDetectedWithParents) {
      for (const t of pointScopedTracks) {
        if (!isDetectedFateGroup(t.fg)) continue;
        if (sampleFateVis[t.fg] === false) continue;
        if (sampleMechFilter !== 'all' && !(t.mechs || []).includes(sampleMechFilter)) continue;
        let curPid = Number(t.pid ?? -1);
        let guard = 0;
        while (curPid >= 0 && byTrackId.has(curPid) && guard++ < 8) {
          causalParentIds.add(curPid);
          curPid = Number(byTrackId.get(curPid).pid ?? -1);
        }
      }
    }

    const eligibleTracks = pointScopedTracks.filter(t => {
      const tid = Number(t.id);
      if (sampleDetectedOnly) {
        const detMatch = isDetectedFateGroup(t.fg) && sampleFateVis[t.fg] !== false && sampleSpeciesVis[t.sp] !== false;
        const mechMatch = sampleMechFilter === 'all' || (t.mechs || []).includes(sampleMechFilter);
        if (detMatch && mechMatch) return true;
        if (sampleDetectedWithParents && causalParentIds.has(tid)) return true;
        return false;
      }
      if (sampleSpeciesVis[t.sp] === false || sampleFateVis[t.fg] === false) return false;
      if (sampleMechFilter !== 'all' && !(t.mechs || []).includes(sampleMechFilter)) return false;
      return true;
    });

    const eligibleSet = new Set(eligibleTracks.map(t => Number(t.id)));
    const targetCount = sampleRenderPct >= 100
      ? eligibleTracks.length
      : (eligibleTracks.length ? Math.max(1, Math.round(eligibleTracks.length * sampleRenderPct / 100)) : 0);

    let sampledTracks;
    if (targetCount >= eligibleTracks.length) {
      sampledTracks = eligibleTracks;
    } else {
      const chosen = new Set();
      const addAnc = (tid, force = false) => {
        let cur = Number(tid);
        let guard = 0;
        while (cur >= 0 && byTrackId.has(cur) && guard++ < 8) {
          if (eligibleSet.has(cur) && !chosen.has(cur)) {
            if (!force && chosen.size >= targetCount) break;
            chosen.add(cur);
          }
          if (sampleDetectedOnly && !sampleDetectedWithParents) break;
          cur = Number(byTrackId.get(cur).pid ?? -1);
          if (!force && chosen.size >= targetCount) break;
        }
      };
      if (selectedTrackId != null && eligibleSet.has(Number(selectedTrackId))) {
        addAnc(Number(selectedTrackId), true);
      }
      // Prioritize 1 track from every (scan_point, detector_group) first so all 4 detectors remain visible even at low %
      const detBuckets = new Map();
      const otherBuckets = new Map();
      for (const t of eligibleTracks) {
        if (isDetectedFateGroup(t.fg)) {
          const dKey = t.pt + ':' + t.fg;
          if (!detBuckets.has(dKey)) detBuckets.set(dKey, []);
          detBuckets.get(dKey).push(t);
        } else {
          const oKey = (t.fg || 'other') + ':' + (t.sp || 'PE') + ':' + t.pt;
          if (!otherBuckets.has(oKey)) otherBuckets.set(oKey, []);
          otherBuckets.get(oKey).push(t);
        }
      }
      const bucketLists = [...detBuckets.values(), ...otherBuckets.values()];
      const cursors = new Array(bucketLists.length).fill(0);
      while (chosen.size < targetCount) {
        let progressed = false;
        for (let b = 0; b < bucketLists.length; b++) {
          const lst = bucketLists[b];
          while (cursors[b] < lst.length && chosen.has(Number(lst[cursors[b]].id))) cursors[b]++;
          if (cursors[b] < lst.length) {
            addAnc(Number(lst[cursors[b]].id), false);
            cursors[b]++;
            progressed = true;
            if (chosen.size >= targetCount) break;
          }
        }
        if (!progressed) break;
      }
      sampledTracks = eligibleTracks.filter(t => chosen.has(Number(t.id)));
    }

    const ancestorIds = new Set();
    const descendantIds = new Set();
    if (selectedTrackId != null && byTrackId.has(Number(selectedTrackId))) {
      let cur = byTrackId.get(Number(selectedTrackId));
      let guard = 0;
      while (cur && cur.pid >= 0 && byTrackId.has(Number(cur.pid)) && guard++ < 10) {
        ancestorIds.add(Number(cur.pid));
        cur = byTrackId.get(Number(cur.pid));
      }
      const queue = [Number(selectedTrackId)];
      let qGuard = 0;
      while (queue.length && qGuard++ < 64) {
        const tid = queue.shift();
        const obj = byTrackId.get(tid);
        for (const cid of (obj?.children || [])) {
          const nCid = Number(cid);
          if (!descendantIds.has(nCid) && byTrackId.has(nCid)) {
            descendantIds.add(nCid);
            queue.push(nCid);
          }
        }
      }
    }
    return {inter, byTrackId, pointScopedTracks, eligibleTracks, sampledTracks, ancestorIds, descendantIds};
  }

  function syncSample3DScene(focusCamera = false, focusPoint0 = false) {
    const c = currentCase();
    const st = getSampleFilteredState();
    const pts = st.inter.scan_points || [];
    const activePt = selectedScanPointId === 'all' ? null : pts.find(p => Number(p.id) === Number(selectedScanPointId));
    const ivProfile = activePt?.interaction_volume || st.inter.interaction_volume || null;
    const ivAnchor = activePt || pts[0] || null;
    const nDet = st.sampledTracks.filter(t => isDetectedFateGroup(t.fg)).length;
    const nAbs = st.sampledTracks.filter(t => t.fg === 'absorbed_specimen').length;
    const nEsc = st.sampledTracks.filter(t => t.fg === 'escaped_out').length;
    const audit = st.inter.physics_audit;
    const badge = $('sampleHudBadge');
    if (badge) {
      const ptLabel = activePt
        ? ('掃描點 #' + activePt.id + ' (' + activePt.x_nm + ', ' + activePt.y_nm + ' nm) · ' + esc(activePt.structure || ''))
        : ('全部掃描點 (' + pts.length + ' 點 · 樣本 ' + (st.inter.stored_tracks || (st.inter.tracks || []).length) + ' 粒子)');
      const modeTag = sampleDetectedOnly ? '<b>[只看探測器捕捉]</b> ' : '';
      const auditTag = audit ? (' · 物理合理性 <b>' + audit.pass_rate_pct + '% ✓</b>') : '';
      const ivTag = ivProfile?.r_ko_nm ? (' · R_KO <b>' + ivProfile.r_ko_nm + ' nm</b>') : '';
      const selObj = selectedTrackId != null ? st.byTrackId.get(Number(selectedTrackId)) : null;
      badge.innerHTML = '<div>' + modeTag + '<b>1:1 nm 試片</b> · ' + ptLabel + ivTag + '</div>'
        + '<div>渲染 <b>' + st.sampledTracks.length + ' / ' + st.eligibleTracks.length + '</b> (' + sampleRenderPct + '%) · 偵測 ' + nDet + ' / 吸收 ' + nAbs + ' / 逸出 ' + nEsc + auditTag + '</div>'
        + (selObj ? '<div>追蹤 <b>#' + selObj.id + ' (' + esc(selObj.sp) + ')</b> → ' + esc(selObj.det || selObj.fate || '') + '</div>' : '');
    }
    if (sampleEnabled && view && c) {
      syncSampleButtons();
      view.setSampleOnlyMode(true, c, {
        opacityScale: sampleOpacityScale,
        layerVis: nanoLayerVis,
        fieldVis: nanoFieldVis,
        scanPoints: pts,
        selectedPointId: selectedScanPointId === 'all' ? null : Number(selectedScanPointId),
        tracks: st.sampledTracks,
        selectedTrackId,
        highlightVertex: selectedVertexIdx,
        ancestorIds: st.ancestorIds,
        descendantIds: st.descendantIds,
        ivProfile,
        ivAnchorPoint: ivAnchor,
        showTeardrop3D: Boolean(showTeardrop3D && activePt),
        focusPointObj: focusPoint0 ? ivAnchor : null,
        focusCamera
      });
    }
    return st;
  }

  function toggleSampleMode(on, focusStage = true, keepCurrentTab = false) {
    sampleEnabled = Boolean(on);
    if (sampleEnabled) {
      if (nanoEnabled) {
        nanoEnabled = false;
        syncNanoButtons();
      }
      if (!keepCurrentTab && tab !== 'interact') chooseTab('interact');
      else syncSampleButtons();
      syncSample3DScene(focusStage);
      preset = 'sample';
      if ($('viewName')) $('viewName').textContent = views.sample;
      syncBeam();
      refreshMarkers();
      updateHUD();
      renderInteractPanel();
      notify('已切換為「只看試片」1:1 nm 電子束互動追蹤視圖');
    } else {
      syncSampleButtons();
      view?.setSampleOnlyMode(false);
      preset = 'iso';
      if ($('viewName')) $('viewName').textContent = views.iso;
      if (focusStage) view?.focus(view.focusIds || []);
      syncBeam();
      refreshMarkers();
      updateHUD();
      if (tab === 'interact') renderInteractPanel();
    }
  }

  function drawInteractScanMap() {
    const canvas = $('interactScanCanvas');
    const c = currentCase();
    const comp = computeCompositeBuffer();
    if (!canvas || !c || !comp) return;
    syncFovAspectBoxes(c, comp);
    renderToCanvas(canvas, comp, false);
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const fovX = Math.max(20, Number(c.fov_x_nm || c.span_nm || 540));
    const fovY = Math.max(20, Number(c.fov_y_nm || fovX));
    const pts = c.interaction?.scan_points || [];
    ctx.save();
    for (const pt of pts) {
      const px = Math.max(14, Math.min(w - 18, (0.5 + (Number(pt.x_nm) || 0) / fovX) * w));
      const py = Math.max(16, Math.min(h - 14, (0.5 - (Number(pt.y_nm) || 0) / fovY) * h));
      const isSel = selectedScanPointId !== 'all' && Number(pt.id) === Number(selectedScanPointId);
      const isPt0 = Number(pt.id) === 0;
      if (isSel) {
        ctx.strokeStyle = '#39e5b6';
        ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(px - 16, py); ctx.lineTo(px + 16, py); ctx.moveTo(px, py - 16); ctx.lineTo(px, py + 16); ctx.stroke();
        ctx.fillStyle = '#ffe066';
        ctx.beginPath(); ctx.arc(px, py, 7.8, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#0c151b'; ctx.lineWidth = 2.0; ctx.stroke();
      } else {
        ctx.fillStyle = isPt0 ? '#fbbf24' : 'rgba(86, 216, 230, 0.92)';
        ctx.beginPath(); ctx.arc(px, py, isPt0 ? 6.8 : 5.4, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#0c151b'; ctx.lineWidth = 1.6; ctx.stroke();
      }
      ctx.font = 'bold 13px Consolas, monospace';
      ctx.strokeStyle = 'rgba(6, 12, 18, 0.92)';
      ctx.lineWidth = 3.2;
      const lbl = isPt0 ? '0★' : String(pt.id);
      ctx.strokeText(lbl, px + 8, py - 6);
      ctx.fillStyle = isSel ? '#ffe066' : (isPt0 ? '#fde68a' : '#f1fbfd');
      ctx.fillText(lbl, px + 8, py - 6);
    }
    ctx.restore();
  }

  function drawInteractionVolumeCanvas(iv) {
    const canvas = $('ivTeardropCanvas');
    if (!canvas || !iv) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Background: Vacuum top band + solid specimen cross-section below surfaceY
    const surfaceY = 44;
    ctx.fillStyle = '#081117';
    ctx.fillRect(0, 0, W, surfaceY);
    const grad = ctx.createLinearGradient(0, surfaceY, 0, H);
    grad.addColorStop(0, '#10222d');
    grad.addColorStop(1, '#091319');
    ctx.fillStyle = grad;
    ctx.fillRect(0, surfaceY, W, H - surfaceY);

    const zones = iv.zones || {};
    const zCont = zones.continuum_teardrop || zones.primary_volume || {};
    const rKo = Math.max(8, Number(iv.r_ko_nm || 60));
    const maxDepthPlot = Math.max(
      rKo * 1.06,
      Number(iv.max_depth_p95_nm || 0) * 1.12,
      Number(zCont.p90_nm || 0) * 1.18,
      14
    );
    const zEff = Number(iv.Z_eff ?? iv.mat_z_eff ?? 14);
    const matName = iv.material || iv.mat_name || 'Si';
    const isHighZ = zEff >= 24;
    const neckFrac = isHighZ ? 0.14 : 0.42;

    const cx = Math.round(W * 0.43);
    const pxPerNmY = (H - surfaceY - 24) / maxDepthPlot;
    const maxRPlot = Math.max(rKo * 0.68, Number(iv.lateral_p90_nm || rKo * 0.45) * 1.25, 10);
    const pxPerNmX = Math.min(pxPerNmY * 1.12, (cx - 34) / maxRPlot);

    // Grid lines
    ctx.strokeStyle = 'rgba(130, 175, 192, 0.13)';
    ctx.lineWidth = 1;
    const stepNm = maxDepthPlot > 240 ? 50 : (maxDepthPlot > 90 ? 20 : (maxDepthPlot > 35 ? 10 : 5));
    ctx.font = '10px Consolas, monospace';
    ctx.fillStyle = '#7ea3b2';
    for (let d = stepNm; d <= maxDepthPlot; d += stepNm) {
      const py = surfaceY + d * pxPerNmY;
      if (py > H - 14) break;
      ctx.beginPath(); ctx.moveTo(28, py); ctx.lineTo(W - 14, py); ctx.stroke();
      ctx.fillText(d + 'nm', 3, py + 3);
    }

    // Specimen surface line
    ctx.strokeStyle = '#62d7c2';
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(24, surfaceY); ctx.lineTo(W - 10, surfaceY); ctx.stroke();
    ctx.fillStyle = '#9be8d8';
    ctx.font = '10.5px sans-serif';
    ctx.fillText('試片表面 z_surf (' + matName + ', Z=' + zEff + ')', 28, surfaceY - 6);

    // Incident electron beam arrow
    ctx.strokeStyle = '#9be7ff';
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(cx, 6); ctx.lineTo(cx, surfaceY - 2); ctx.stroke();
    ctx.fillStyle = '#9be7ff';
    ctx.beginPath(); ctx.moveTo(cx - 5, surfaceY - 9); ctx.lineTo(cx + 5, surfaceY - 9); ctx.lineTo(cx, surfaceY); ctx.closePath(); ctx.fill();
    ctx.font = 'bold 10.5px Consolas, monospace';
    ctx.fillText('PE ' + ((Number(iv.beam_energy_eV || 1000) / 1000).toFixed(2)) + ' keV', cx + 8, 17);

    // Helper to draw a Thermo Fisher pear/teardrop shell from depth 0..dMax with max half-width rMax
    const drawTeardropZone = (dMaxNm, rMaxNm, fillRgba, strokeHex, dash = []) => {
      const dClamped = Math.max(1.5, Math.min(maxDepthPlot * 1.02, dMaxNm));
      const rClamped = Math.max(2.2, rMaxNm);
      ctx.save();
      ctx.beginPath();
      const N = 40;
      for (let i = 0; i <= N; i++) {
        const u = i / N;
        const profile = u < neckFrac
          ? (0.14 + 0.86 * Math.pow(u / Math.max(0.05, neckFrac), 0.72))
          : Math.sqrt(Math.max(0, 1 - Math.pow((u - neckFrac) / Math.max(0.05, 1 - neckFrac), 2)));
        const x = cx + rClamped * profile * pxPerNmX;
        const y = surfaceY + dClamped * u * pxPerNmY;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      for (let i = N; i >= 0; i--) {
        const u = i / N;
        const profile = u < neckFrac
          ? (0.14 + 0.86 * Math.pow(u / Math.max(0.05, neckFrac), 0.72))
          : Math.sqrt(Math.max(0, 1 - Math.pow((u - neckFrac) / Math.max(0.05, 1 - neckFrac), 2)));
        const x = cx - rClamped * profile * pxPerNmX;
        const y = surfaceY + dClamped * u * pxPerNmY;
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = fillRgba;
      ctx.fill();
      ctx.setLineDash(dash);
      ctx.strokeStyle = strokeHex;
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.restore();
      return surfaceY + dClamped * pxPerNmY;
    };

    const dKo = Math.min(maxDepthPlot, Math.max(rKo, Number(iv.max_depth_p95_nm || 0)));
    const dChar = Math.max(dKo * 0.54, Number(zones.char_xray?.p90_nm || dKo * 0.60));
    const dBse = Math.max(3.5, Number(zones.bse?.p90_nm || dKo * 0.30));
    const dSe = Math.max(1.8, Number(zones.se?.p90_nm || Math.min(6.0, dKo * 0.08)));
    const dAug = Math.max(1.0, Number(zones.auger?.p90_nm || Math.min(2.4, dSe * 0.55)));

    const rLatFull = Math.max(6.0, Number(iv.lateral_p90_nm || maxRPlot * 0.75));
    const yKo = drawTeardropZone(dKo, rLatFull, 'rgba(167, 139, 250, 0.10)', '#a78bfa', [4, 3]);
    const yChar = drawTeardropZone(dChar, Math.max(4.5, Number(zones.char_xray?.r_p90_nm || rLatFull * 0.68)), 'rgba(244, 114, 182, 0.11)', '#f472b6');
    const yBse = drawTeardropZone(dBse, Math.max(4.0, Number(zones.bse?.r_p90_nm || rLatFull * 0.50)), 'rgba(255, 159, 67, 0.16)', '#ff9f43');
    const ySe = drawTeardropZone(dSe, Math.max(3.2, Number(zones.se?.r_p90_nm || rLatFull * 0.24)), 'rgba(56, 226, 178, 0.28)', '#38e2b2');
    drawTeardropZone(dAug, Math.max(2.2, Number(zones.auger?.r_p90_nm || rLatFull * 0.14)), 'rgba(253, 224, 71, 0.40)', '#fde047');

    // Plot actual Monte Carlo simulated rz_cloud points [r_signed_nm, depth_nm, zone_code]
    // 0=Auger_esc, 1=SE_esc, 2=BSE_turn, 3=CharXray_Ion, 4=Brem_PE_stop, 5=Internal_SE_abs
    const cloud = iv.rz_cloud || [];
    const zonePalette = {
      0: '#fde047',
      1: '#38e2b2',
      2: '#ff9f43',
      3: '#f472b6',
      4: 'rgba(196, 181, 253, 0.72)',
      5: 'rgba(125, 211, 252, 0.45)'
    };
    for (let i = 0; i < cloud.length; i++) {
      const [rSignedNm, dNm, zc] = cloud[i];
      const px = cx + Number(rSignedNm) * pxPerNmX;
      const py = surfaceY + Math.max(0, Number(dNm)) * pxPerNmY;
      if (px < 26 || px > W - 95 || py < surfaceY || py > H - 6) continue;
      ctx.fillStyle = zonePalette[zc] || '#9be7ff';
      const rad = (zc === 0 || zc === 1 || zc === 2) ? 2.1 : 1.6;
      ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();
    }

    // Right-hand Thermo Fisher zone callout legend
    const labelX = W - 118;
    const callouts = [
      [Math.max(surfaceY + 12, Math.min(surfaceY + 20, ySe)), 'Auger (~0.5-3nm)', '#fde047'],
      [Math.max(surfaceY + 27, Math.min(surfaceY + 42, ySe + 12)), 'SE 逸出層 (~1-8nm)', '#38e2b2'],
      [Math.max(surfaceY + 46, Math.min(H - 58, yBse)), 'BSE 背向散射層', '#ff9f43'],
      [Math.max(surfaceY + 66, Math.min(H - 36, yChar)), '特性 X-ray 區', '#f472b6'],
      [Math.max(surfaceY + 86, Math.min(H - 14, yKo)), '連續 X-ray / R_KO', '#c4b5fd']
    ];
    ctx.font = '10px sans-serif';
    let prevY = surfaceY + 2;
    for (const [rawY, txt, col] of callouts) {
      const y = Math.max(prevY + 15, Math.min(H - 8, rawY));
      prevY = y;
      ctx.fillStyle = col;
      ctx.fillRect(labelX - 8, y - 6, 5, 5);
      ctx.fillText(txt, labelX, y - 1);
    }
  }

  function formatMatSpec(matName, matCat) {
    const m = matCat?.[matName];
    if (!m || matName === 'Vacuum') return esc(matName || 'Vacuum');
    const parts = [m.category || 'solid', 'Z=' + m.Z_eff];
    if (m.Eg_eV > 0) parts.push('Eg=' + m.Eg_eV + 'eV');
    else if (m.EF_eV > 0) parts.push('EF=' + m.EF_eV + 'eV');
    if (m.lo_eV > 0) parts.push('ħω_LO=' + m.lo_eV + 'eV');
    return esc(matName) + ' <span style="color:#8cb0be;font-size:10px">[' + esc(parts.join(', ')) + ']</span>';
  }

  function updateInteractInspectorAndList(st = null) {
    const state = st || getSampleFilteredState();
    const inspWrap = $('interactInspectorWrap');
    const listWrap = $('interactTrackList');
    const inter = state.inter;
    const pts = inter?.scan_points || [];
    const physCat = inter?.physics_catalog || {};
    const matCat = inter?.material_catalog || {};
    const spColors = Object.fromEntries(SAMPLE_SPECIES_META.map(([k, _, col]) => [k, col]));

    if ($('renderPctReadout')) {
      $('renderPctReadout').textContent = state.sampledTracks.length + ' / ' + state.eligibleTracks.length + ' 條 (' + sampleRenderPct + '%)';
    }
    if ($('renderCountCaption')) {
      const simTotal = inter.total_sim_tracks || (inter.tracks || []).length;
      const storedTotal = inter.stored_tracks || (inter.tracks || []).length;
      $('renderCountCaption').textContent = '目前渲染：' + state.sampledTracks.length + ' / ' + state.eligibleTracks.length + ' 條篩選粒子（' + sampleRenderPct + '%）· 抽樣庫 ' + storedTotal + ' / 總模擬 ' + simTotal + ' 條';
    }

    if (inspWrap) {
      const trk = selectedTrackId != null ? state.byTrackId.get(Number(selectedTrackId)) : null;
      if (trk) {
        const ptObj = pts.find(p => Number(p.id) === Number(trk.pt));
        const bp = trk.b_pt || [0, 0, 0];
        const ep = trk.e_pt || [0, 0, 0];
        const trkOk = trk.ok !== 0;
        const mechNames = (trk.mechs || []).map(mc => physCat[mc]?.short || mc);
        const matListHtml = (trk.mats || []).length
          ? trk.mats.map(mn => formatMatSpec(mn, matCat)).join(' · ')
          : formatMatSpec(trk.b_mat || trk.e_mat || 'Vacuum', matCat);

        let vtxHtml = '';
        const vtxArr = trk.vtx || [];
        if (vtxArr.length) {
          vtxHtml = '<div style="font-size:11px;color:#9ec5bd;margin-top:7px;font-weight:600">逐點物理機制 · 材料交互 · 觸發定律 · 地點合理性 (點選高亮 3D 位置)</div>'
            + '<div class="vtx-audit-list">'
            + vtxArr.map((vx, idx) => {
                const [vxX, vxY, vxZ, shortLbl, dE, mechCode, volShort, matName, okInt, verdict] = vx;
                const lawInfo = physCat[mechCode] || {};
                const isOk = okInt == null || Number(okInt) === 1;
                const isVtxSel = selectedVertexIdx != null && Number(selectedVertexIdx) === idx;
                const dEStr = dE != null ? ('ΔE=' + Number(dE).toFixed(2) + ' eV') : '';
                const dispShort = shortLbl || lawInfo.short || mechCode || '散射';
                const dispVerdict = verdict || (isOk ? ('合理：於 ' + (matName || trk.b_mat || 'Vacuum') + ' 區域觸發「' + dispShort + '」，符合材料能帶／原子序與空間幾何判據') : '異常：該位置與材料參數不符物理觸發門檻');
                return '<button class="vtx-audit-card ' + (isVtxSel ? 'selected' : '') + '" data-vtx-idx="' + idx + '">'
                  + '<div class="vtx-card-top">'
                  + '<span class="vtx-mech-tag">#' + (idx + 1) + ' ' + esc(dispShort) + '</span>'
                  + '<span>' + esc(dEStr) + ' <span class="' + (isOk ? 'vtx-ok-pill' : 'vtx-bad-pill') + '">' + (isOk ? '✓ 合理' : '⚠ 異常') + '</span></span>'
                  + '</div>'
                  + '<div>位置 <b>(' + vxX + ', ' + vxY + ', ' + vxZ + ') nm</b> · 區域 <b>' + esc(volShort || trk.b_vol || '—') + '</b> (' + formatMatSpec(matName || trk.b_mat || 'Vacuum', matCat) + ')</div>'
                  + (lawInfo.name ? '<div class="vtx-law-line"><b>物理機制：</b>' + esc(lawInfo.name) + '</div>' : '')
                  + (lawInfo.interaction ? '<div class="vtx-law-line"><b>材料交互：</b>' + esc(lawInfo.interaction) + '</div>' : '')
                  + (lawInfo.law ? '<div class="vtx-law-line"><b>適用定律：</b>' + esc(lawInfo.law) + '</div>' : '')
                  + '<div style="color:' + (isOk ? '#86efac' : '#fca5a5') + ';margin-top:2px">' + esc(dispVerdict) + '</div>'
                  + '</button>';
              }).join('')
            + '</div>';
        } else {
          vtxHtml = '<div style="font-size:10.5px;color:#8fa6b0;margin-top:6px">真空無碰撞飛行或連續減速段（無額外離散散射節點）。</div>';
        }

        let genLinks = '';
        if (trk.pid >= 0 && state.byTrackId.has(Number(trk.pid))) {
          const pTrk = state.byTrackId.get(Number(trk.pid));
          genLinks += '<button class="gen-link-btn" data-jump-track="' + pTrk.id + '">↑ 父電子 #' + pTrk.id + ' (' + esc(pTrk.sp) + ')</button>';
        }
        for (const cid of (trk.children || []).slice(0, 8)) {
          const cTrk = state.byTrackId.get(Number(cid));
          if (cTrk) genLinks += '<button class="gen-link-btn" data-jump-track="' + cTrk.id + '">↓ 子代 #' + cTrk.id + ' (' + esc(cTrk.sp) + ')</button>';
        }
        inspWrap.innerHTML = '<div class="track-inspector-card">'
          + '<div class="track-inspector-head"><span class="track-badge"><i class="swatch-dot" style="background:' + esc(spColors[trk.sp] || '#44e6bc') + '"></i>#' + trk.id + ' · ' + esc(trk.sp) + ' · Gen ' + trk.gen + ' <span class="' + (trkOk ? 'vtx-ok-pill' : 'vtx-bad-pill') + '">' + (trkOk ? '✓ 物理檢核通過' : '⚠ 檢核異常') + '</span></span>'
          + '<button class="tiny-btn" id="clearTrackBtn" title="取消鎖定此電子">' + icon('close') + '</button></div>'
          + '<div class="track-kv">'
          + '<span>掃描落點</span><b>#' + trk.pt + ' (' + (ptObj?.x_nm ?? '—') + ', ' + (ptObj?.y_nm ?? '—') + ' nm) · ' + esc(ptObj?.structure || '') + '</b>'
          + '<span>生成原因</span><b>' + esc(trk.b_proc || '—') + '</b>'
          + '<span>誕生位置</span><b>(' + bp[0] + ', ' + bp[1] + ', ' + bp[2] + ') nm · ' + esc(trk.b_vol || '—') + ' (' + esc(trk.b_mat || '—') + ')</b>'
          + '<span>能量 / 路徑</span><b>' + trk.e0 + ' eV → ' + trk.e1 + ' eV · 路徑 ' + trk.plen + ' nm' + (trk.tof != null ? ' · TOF ' + trk.tof + ' ns' : '') + '</b>'
          + '<span>交互材料</span><b>' + matListHtml + '</b>'
          + '<span>觸發機制</span><b>' + (mechNames.length ? esc(mechNames.join(' → ')) : '真空電磁場飛行') + '</b>'
          + '<span>最終去向</span><b>' + esc(trk.det || trk.fate || '—') + ' · 終點 ' + esc(trk.e_vol || '') + ' @ (' + ep[0] + ', ' + ep[1] + ', ' + ep[2] + ') nm</b>'
          + '</div>'
          + vtxHtml
          + (genLinks ? '<div class="genealogy-links">' + genLinks + '</div>' : '')
          + '</div>';
        $('clearTrackBtn').onclick = () => {
          selectedTrackId = null;
          selectedVertexIdx = null;
          syncSample3DScene(false);
          updateInteractInspectorAndList();
        };
        inspWrap.querySelectorAll('[data-vtx-idx]').forEach(vBtn => {
          vBtn.onclick = () => {
            const idx = Number(vBtn.dataset.vtxIdx);
            selectedVertexIdx = (selectedVertexIdx === idx) ? null : idx;
            syncSample3DScene(false);
            updateInteractInspectorAndList();
          };
        });
        inspWrap.querySelectorAll('[data-jump-track]').forEach(btn => {
          btn.onclick = () => jumpToSampleTrack(Number(btn.dataset.jumpTrack));
        });
      } else {
        inspWrap.innerHTML = '<div class="track-inspector-card" style="color:#9db1b8;border-color:#2c3f49">'
          + '點選右側 3D <b>電子軌跡</b>或下方粒子清單，即可逐點檢視該電子觸發的<b>物理機制</b>、<b>與哪種材料交互</b>、<b>適用哪條物理定律</b>，以及<b>該 3D 地點發生此反應是否物理合理</b>。</div>';
      }
    }

    if (listWrap) {
      const displayRows = [...state.sampledTracks];
      if (selectedTrackId != null) {
        const selObj = state.byTrackId.get(Number(selectedTrackId));
        if (selObj && !displayRows.some(r => Number(r.id) === Number(selectedTrackId))) {
          displayRows.unshift(selObj);
        }
      }
      const capped = displayRows.slice(0, 150);
      listWrap.innerHTML = capped.length
        ? capped.map(t => {
            const sel = Number(t.id) === Number(selectedTrackId);
            const col = spColors[t.sp] || '#44e6bc';
            return '<button class="track-row ' + (sel ? 'selected' : '') + '" data-pick-track="' + t.id + '">'
              + '<span class="sp-tag"><i class="swatch-dot" style="background:' + esc(col) + '"></i>#' + t.id + '</span>'
              + '<span>' + esc(t.sp) + '</span>'
              + '<span class="fate-txt" title="' + esc(t.det || t.fate || '') + '">' + esc(t.det || t.fate || '') + '</span>'
              + '<span class="e-txt">' + Math.round(t.e0) + '→' + Math.round(t.e1) + '</span>'
              + '</button>';
          }).join('') + (displayRows.length > 150 ? '<div style="padding:5px 8px;font-size:10.5px;color:var(--faint)">列出前 150 條抽樣粒子，可直接於 3D 畫面點選或透過機制/探測器篩選</div>' : '')
        : '<div style="padding:10px;font-size:11.5px;color:var(--faint)">目前篩選條件下無符合軌跡。</div>';

      listWrap.querySelectorAll('[data-pick-track]').forEach(row => {
        row.onclick = () => {
          selectedTrackId = Number(row.dataset.pickTrack);
          selectedVertexIdx = null;
          if (!sampleEnabled) toggleSampleMode(true, true);
          else syncSample3DScene(false);
          updateInteractInspectorAndList();
        };
      });
    }
  }

  function jumpToSampleTrack(tid) {
    const st = getSampleFilteredState();
    const trk = st.byTrackId.get(Number(tid));
    if (!trk) return;
    if (sampleDetectedOnly && !isDetectedFateGroup(trk.fg) && !sampleDetectedWithParents) {
      sampleDetectedWithParents = true;
    }
    sampleSpeciesVis[trk.sp] = true;
    sampleFateVis[trk.fg] = true;
    sampleMechFilter = 'all';
    if (selectedScanPointId !== 'all' && Number(trk.pt) !== Number(selectedScanPointId)) {
      selectedScanPointId = String(trk.pt);
    }
    selectedTrackId = Number(tid);
    selectedVertexIdx = null;
    if (!sampleEnabled) toggleSampleMode(true, true);
    else syncSample3DScene(false);
    renderInteractPanel();
  }

  function renderInteractPanel() {
    const c = currentCase();
    if (!c) { $('interactPanel').innerHTML = '<p>尚無載入模擬案例。</p>'; return; }
    const st = getSampleFilteredState();
    const inter = st.inter;
    const pts = inter.scan_points || [];
    const ptTotal = Math.max(1, st.pointScopedTracks.length);
    const layers = [...new Set((c.meshes || []).map(m => m.layer || 'Specimen'))];
    const physCat = inter.physics_catalog || {};
    const audit = inter.physics_audit || null;

    const fateCounts = {};
    const spCounts = {};
    const mechCountsScoped = {};
    for (const [fg] of SAMPLE_FATE_META) fateCounts[fg] = 0;
    for (const [sp] of SAMPLE_SPECIES_META) spCounts[sp] = 0;
    for (const t of st.pointScopedTracks) {
      fateCounts[t.fg] = (fateCounts[t.fg] || 0) + 1;
      spCounts[t.sp] = (spCounts[t.sp] || 0) + 1;
      if (!sampleDetectedOnly || isDetectedFateGroup(t.fg)) {
        for (const mc of (t.mechs || [])) {
          mechCountsScoped[mc] = (mechCountsScoped[mc] || 0) + 1;
        }
      }
    }

    const activePtObj = selectedScanPointId === 'all' ? null : pts.find(p => Number(p.id) === Number(selectedScanPointId));
    const pt0Obj = pts.find(p => Number(p.id) === 0) || pts[0] || null;
    const pt0Stored = pt0Obj?.stored_tracks || inter.point0_stored_tracks || (inter.tracks || []).filter(t => Number(t.pt) === 0).length;
    const activeIv = activePtObj?.interaction_volume || inter.interaction_volume || pt0Obj?.interaction_volume || null;

    let coveredPairs = 0;
    const totalPairs = Math.max(1, pts.length * DETECTOR_GROUP_META.length);
    for (const p of pts) {
      const dc = p.stored_det_counts || p.det_counts || {};
      for (const [dfg] of DETECTOR_GROUP_META) {
        if ((dc[dfg] || 0) >= 1) coveredPairs++;
      }
    }
    const allCovered = pts.length > 0 && coveredPairs === pts.length * DETECTOR_GROUP_META.length;

    let html = '<div class="sim-sec">'
      + '<div class="section-head"><span>只看試片 · 1:1 nm 電子互動</span><span>' + simCases.length + ' CASES</span></div>'
      + '<div class="detail-actions" style="margin-bottom:7px">'
      + '<button class="secondary-btn ' + (sampleEnabled ? 'accent-btn' : '') + '" id="interactModeToggleBtn">' + icon('sample') + (sampleEnabled ? '返回整機' : '只看試片 3D') + '</button>'
      + '<button class="secondary-btn" id="interactFocusBtn">' + icon('target') + '等角對焦</button>'
      + '<button class="secondary-btn accent-btn" id="interactTopDownBtn" title="俯視對齊 2D SEM (+X 向右、+Y 向上)">俯視對齊 SEM</button>'
      + '</div>'
      + '<select id="interactCaseSelect" class="sim-select" aria-label="選擇試片案例">'
      + simCases.map((item, idx) => '<option value="' + idx + '" ' + (idx === activeCaseIdx ? 'selected' : '') + '>' + esc(item.title) + '</option>').join('')
      + '</select>'
      + '<button class="pt0-hero-btn" id="focusPt0DenseBtn" title="切至第 #0 號電子束點並展開完整密集軌跡與理論淚滴 Interaction Volume 包絡殼">'
      + '<span>🎯 聚焦第 #0 點密集 Interaction Volume (' + pt0Stored + ' 條 3D 軌跡)</span>'
      + '<small>' + (String(selectedScanPointId) === '0' && !sampleDetectedOnly ? '已啟用 ✓' : '一鍵展示') + '</small>'
      + '</button>'
      + '<div class="det-mode-switch" role="group" aria-label="電子軌跡展示範圍">'
      + '<button class="det-mode-btn ' + (!sampleDetectedOnly ? 'active' : '') + '" id="modeAllTracksBtn" aria-pressed="' + (!sampleDetectedOnly) + '">全部電子 (含吸收/逸出)</button>'
      + '<button class="det-mode-btn ' + (sampleDetectedOnly ? 'active' : '') + '" id="modeDetectedOnlyBtn" aria-pressed="' + sampleDetectedOnly + '">🎯 只看探測器捕捉電子</button>'
      + '</div>'
      + (sampleDetectedOnly
          ? '<label class="toggle-line" style="margin:6px 0 2px;font-size:11.5px"><input type="checkbox" id="detectedWithParentsChk" ' + (sampleDetectedWithParents ? 'checked' : '') + '>連同顯示觸發該偵測電子的入射母電子鏈</label>'
          : '')
      + '<div class="cov-matrix-box">'
      + '<div class="cov-head"><span>' + (activePtObj ? ('掃描點 #' + activePtObj.id + ' 四探測器捕捉數') : ('全掃描點 × 4 探測器覆蓋 (' + pts.length + '×4)')) + '</span>'
      + '<b class="' + (allCovered ? '' : 'warn') + '">' + (allCovered ? ('100% 全覆蓋 (' + coveredPairs + '/' + totalPairs + ') ✓') : (coveredPairs + '/' + totalPairs + ' 組命中')) + '</b></div>'
      + '<div class="cov-pills">'
      + DETECTOR_GROUP_META.map(([dfg, shortName, col]) => {
          const storedCnt = activePtObj
            ? ((activePtObj.stored_det_counts?.[dfg] ?? activePtObj.det_counts?.[dfg]) ?? (fateCounts[dfg] || 0))
            : (fateCounts[dfg] || 0);
          const simCnt = activePtObj
            ? (activePtObj.det_counts?.[dfg] ?? storedCnt)
            : ((inter.fate_totals?.[dfg]) ?? storedCnt);
          const ok = storedCnt >= 1;
          return '<div class="cov-pill ' + (ok ? 'ok' : '') + '" title="抽樣庫 ' + storedCnt + ' 條 / 總模擬 ' + simCnt + ' 條">'
            + '<span style="color:' + col + '">' + esc(shortName) + '</span>'
            + '<strong>' + storedCnt + ' <small style="color:#88a4ae;font-weight:400">(' + simCnt + ')</small></strong>'
            + '</div>';
        }).join('')
      + '</div></div>'
      + '<div class="ctrl-grid" style="margin-top:7px"><label style="grid-column:1 / -1"><span>試片結構透明度 (<b id="sampleOpacityVal">' + Math.round(sampleOpacityScale * 100) + '%</b>，透視內部散射淚滴)</span>'
      + '<input id="sampleOpacitySlider" type="range" min="15" max="100" step="5" value="' + Math.round(sampleOpacityScale * 100) + '"></label></div>'
      + '</div>';

    html += '<div class="sim-sec">'
      + '<div class="section-head"><span>1. 電子束掃描點選擇 (共 ' + pts.length + ' 點 · ★#0 為密集淚滴展示點)</span>'
      + '<button class="detail-foot-btn" id="selectAllPtsBtn">' + (selectedScanPointId === 'all' ? '已顯示全部點' : '顯示全部點') + '</button></div>'
      + '<div class="scan-map-box" id="interactScanMapBox" title="在 2D SEM 影像點選任一電子束落點"><canvas id="interactScanCanvas" width="512" height="384"></canvas>'
      + '<div class="sem-overlay-bar"><span>FOV ' + Math.round(c.fov_x_nm || c.span_nm || 540) + '×' + Math.round(c.fov_y_nm || c.span_nm || 540) + ' nm</span><span>點擊選取落點 (★0=密集點)</span></div></div>'
      + '<select id="scanPointSelect" class="sim-select" aria-label="選擇電子束掃描點">'
      + '<option value="all" ' + (selectedScanPointId === 'all' ? 'selected' : '') + '>全部掃描點總覽 (' + pts.length + ' 個落點 · ' + (inter.stored_tracks || (inter.tracks || []).length) + ' 抽樣粒子)</option>'
      + pts.map(p => {
          const dc = p.stored_det_counts || p.det_counts || {};
          const fourTag = DETECTOR_GROUP_META.every(([dfg]) => (dc[dfg] || 0) >= 1) ? ' ✓4探頭' : '';
          const pStored = p.stored_tracks ? (' · 存' + p.stored_tracks) : '';
          return '<option value="' + p.id + '" ' + (String(p.id) === String(selectedScanPointId) ? 'selected' : '') + '>' + (Number(p.id) === 0 ? '★ ' : '') + '#' + p.id + ' (' + p.x_nm + ', ' + p.y_nm + ' nm) · ' + esc(p.structure) + ' [偵' + p.n_detected + '/吸' + p.n_absorbed + pStored + fourTag + ']</option>';
        }).join('')
      + '</select></div>';

    if (activeIv) {
      const zn = activeIv.zones || {};
      const fmtZoneRow = (color, title, zObj, note) => {
        const cnt = zObj?.count ?? 0;
        const dm = cnt > 0 ? (Number(zObj.med_nm ?? zObj.d_med ?? 0).toFixed(1) + ' nm') : '—';
        const dp = cnt > 0 ? (Number(zObj.p90_nm ?? zObj.d_p90 ?? 0).toFixed(1) + ' nm') : note;
        const rVal = Number(zObj?.r_p90_nm ?? zObj?.r_p90 ?? 0);
        const rp = (cnt > 0 && rVal > 0) ? (rVal.toFixed(1) + ' nm') : '—';
        return '<tr><td><i class="swatch-dot" style="background:' + color + ';display:inline-block;margin-right:4px"></i>' + esc(title) + '</td>'
          + '<td>' + cnt + '</td><td>' + esc(dm) + '</td><td>' + esc(dp) + '</td><td>' + esc(rp) + '</td></tr>';
      };
      const stratOk = activeIv.depth_order_valid !== false && activeIv.stratification_ok !== false;
      const matNm = activeIv.material || activeIv.mat_name || 'Si';
      const matZ = activeIv.Z_eff ?? activeIv.mat_z_eff ?? 14;
      const matRho = activeIv.density_g_cm3 ?? activeIv.mat_density ?? 2.33;
      const shapeTxt = activeIv.shape_class || activeIv.shape_zh || '梨形淚滴';
      const reabs = activeIv.se_reabsorption_pct ?? activeIv.se_internal_reabsorbed_pct ?? 0;
      html += '<div class="sim-sec">'
        + '<div class="section-head"><span>1B. Interaction Volume 淚滴深度分層驗證</span>'
        + '<span>' + (activePtObj ? ('點 #' + activePtObj.id) : '全試片統計') + '</span></div>'
        + '<div class="iv-box">'
        + '<div class="iv-head-row">'
        + '<span><b>' + esc(matNm) + '</b> (Z=' + matZ + ', ρ=' + matRho + ') · R_KO = <b>' + (activeIv.r_ko_nm ?? '—') + ' nm</b></span>'
        + '<span class="' + (stratOk ? 'vtx-ok-pill' : 'vtx-bad-pill') + '">' + (stratOk ? '✓ 符合 Thermo Fisher 分層' : '⚠ 奈米薄層穿透') + '</span>'
        + '</div>'
        + '<div style="color:#9eb8c4;font-size:10.5px;margin-bottom:4px">幾何形態：<b style="color:#e6f7f3">' + esc(shapeTxt) + '</b> · η_BSE=<b>' + (activeIv.bse_yield_eta ?? 0) + '</b> · δ_SE=<b>' + (activeIv.se_yield_delta ?? 0) + '</b> · 內部 SE 再吸收 <b>' + reabs + '%</b></div>'
        + '<div class="iv-canvas-wrap"><canvas id="ivTeardropCanvas" width="460" height="260"></canvas></div>'
        + '<label class="toggle-line" style="margin:6px 0 4px;font-size:11px"><input type="checkbox" id="showTeardrop3DChk" ' + (showTeardrop3D ? 'checked' : '') + '>於 3D 試片內顯示理論淚滴分層包絡殼 (SE / BSE / R_KO，選取單點時生效)</label>'
        + '<table class="iv-zone-table">'
        + '<thead><tr><th>訊號 / 作用分層</th><th>數量</th><th>中位深度</th><th>P90 深度</th><th>P90 半徑</th></tr></thead>'
        + '<tbody>'
        + fmtZoneRow('#fde047', 'Auger 歐傑電子', zn.auger, '< 2 nm 極表層')
        + fmtZoneRow('#38e2b2', 'SE 二次電子逸出', zn.se, '~1–8 nm 表層')
        + fmtZoneRow('#ff9f43', 'BSE 背散射折返', zn.bse, '~0.2–0.45 R_KO')
        + fmtZoneRow('#f472b6', '特性 X-ray 游離', zn.char_xray, 'E > E_edge')
        + fmtZoneRow('#a78bfa', '連續 X-ray / R_max', (zn.continuum_teardrop || zn.primary_volume), '<= R_KO')
        + '</tbody></table>'
        + '</div></div>';
    }

    html += '<div class="sim-sec">'
      + '<div class="section-head"><span>2. 渲染電子取樣比例 (GPU/WebGL 負載調節)</span></div>'
      + '<div class="render-pct-box">'
      + '<div class="render-pct-top"><span>目前顯示電子軌跡</span><b id="renderPctReadout">' + st.sampledTracks.length + ' / ' + st.eligibleTracks.length + ' 條 (' + sampleRenderPct + '%)</b></div>'
      + '<input id="renderPctSlider" type="range" min="1" max="100" step="1" value="' + sampleRenderPct + '" style="width:100%" aria-label="渲染電子取樣比例">'
      + '<div id="renderCountCaption" style="font-size:10.5px;color:#99aeb6;margin-top:4px">目前渲染：' + st.sampledTracks.length + ' / ' + st.eligibleTracks.length + ' 條（' + sampleRenderPct + '%）</div>'
      + '<div class="pct-chips">'
      + '<button class="pct-chip ' + (sampleAutoPct ? 'active' : '') + '" data-pct-preset="auto">智慧適量</button>'
      + [10, 25, 50, 75, 100].map(p => '<button class="pct-chip ' + (!sampleAutoPct && sampleRenderPct === p ? 'active' : '') + '" data-pct-preset="' + p + '">' + p + '%</button>').join('')
      + '</div></div></div>';

    if (audit) {
      const matSummary = Object.entries(audit.material_interaction_counts || {})
        .slice(0, 6)
        .map(([mn, cnt]) => esc(mn) + ' (' + cnt + ')')
        .join(' · ');
      const sortedMechs = Object.entries(mechCountsScoped).sort((a, b) => b[1] - a[1]);
      html += '<div class="sim-sec">'
        + '<div class="section-head"><span>3. 物理機制 · 材料交互 · 定律合理性稽核</span></div>'
        + '<div class="audit-summary-box">'
        + '<div class="audit-kpi-row">'
        + '<div class="audit-kpi"><small>抽樣粒子數</small><b>' + audit.audited_tracks + (audit.audited_tracks >= 1000 ? ' ✓' : '') + '</b></div>'
        + '<div class="audit-kpi"><small>稽核反應節點</small><b>' + audit.audited_vertices + '</b></div>'
        + '<div class="audit-kpi"><small>地點反應合理率</small><b>' + audit.pass_rate_pct + '% ✓</b></div>'
        + '</div>'
        + (matSummary ? '<div style="color:#a9c2cb;font-size:10.5px;margin-bottom:4px">材料交互統計：<b style="color:#d9efe9;font-weight:500">' + matSummary + '</b></div>' : '')
        + '<div style="color:var(--faint);font-size:10.5px">依觸發物理機制篩選粒子：</div>'
        + '<div class="mech-chips">'
        + '<button class="mech-chip ' + (sampleMechFilter === 'all' ? 'active' : '') + '" data-mech-chip="all">全部機制</button>'
        + sortedMechs.map(([mc, cnt]) => {
            const info = physCat[mc] || {};
            return '<button class="mech-chip ' + (sampleMechFilter === mc ? 'active' : '') + '" data-mech-chip="' + esc(mc) + '" title="' + esc((info.name || mc) + ' — ' + (info.law || '')) + '">'
              + esc(info.short || mc) + '<b>' + cnt + '</b></button>';
          }).join('')
        + '</div></div></div>';
    }

    html += '<div class="sim-sec">'
      + '<div class="section-head"><span>4. 電子種類與最終探測器 / 吸收去向</span></div>'
      + '<div class="fate-grid">'
      + SAMPLE_FATE_META.map(([fg, label, col]) => {
          const cnt = fateCounts[fg] || 0;
          const pct = Math.round((cnt / ptTotal) * 100);
          const lockedOff = sampleDetectedOnly && !isDetectedFateGroup(fg);
          const on = !lockedOff && sampleFateVis[fg] !== false;
          return '<label class="fate-card ' + (on ? '' : 'off') + '" title="' + (lockedOff ? '目前處於「只看探測器捕捉電子」模式' : esc(label)) + '"><span class="fate-card-left"><input type="checkbox" data-sample-fate="' + esc(fg) + '" ' + (on ? 'checked' : '') + (lockedOff ? ' disabled' : '') + '><i class="swatch-dot" style="background:' + esc(col) + '"></i><span>' + esc(label) + '</span></span><b>' + cnt + ' (' + pct + '%)</b></label>';
        }).join('')
      + '</div>'
      + '<div style="font-size:11px;color:var(--faint);margin-top:8px">電子物種篩選</div>'
      + '<div class="check-grid">'
      + SAMPLE_SPECIES_META.filter(([sp]) => (spCounts[sp] || 0) > 0 || (inter.species_totals?.[sp] || 0) > 0).map(([sp, label, col]) => {
          const on = sampleSpeciesVis[sp] !== false;
          return '<label class="check-item"><input type="checkbox" data-sample-sp="' + esc(sp) + '" ' + (on ? 'checked' : '') + '><i class="swatch-dot" style="background:' + esc(col) + '"></i><span title="' + esc(label) + '">' + esc(sp) + ' (' + (spCounts[sp] || 0) + ')</span></label>';
        }).join('')
      + '</div>';
    if (layers.length) {
      html += '<div style="font-size:11px;color:var(--faint);margin-top:8px">試片結構層開關</div><div class="check-grid">'
        + layers.map(l => '<label class="check-item"><input type="checkbox" data-sample-layer="' + esc(l) + '" ' + (nanoLayerVis[l] !== false ? 'checked' : '') + '><span>' + esc(l) + '</span></label>').join('')
        + '</div>';
    }
    if (c.field_slice) {
      html += '<label class="toggle-line" style="margin-top:7px"><input type="checkbox" id="sampleFieldChk" ' + (nanoFieldVis ? 'checked' : '') + '>顯示 3D 靜電位切面</label>';
    }
    html += '</div>';

    html += '<div class="sim-sec">'
      + '<div class="section-head"><span>5. 單一粒子物理機制 · 定律與反應合理性追蹤</span></div>'
      + '<div id="interactInspectorWrap"></div>'
      + '<div id="interactTrackList" class="track-list"></div>'
      + '</div>';

    $('interactPanel').innerHTML = html;
    drawInteractScanMap();
    if (activeIv) drawInteractionVolumeCanvas(activeIv);
    updateInteractInspectorAndList(st);
    wireInteractPanelEvents();
  }

  function wireInteractPanelEvents() {
    $('interactModeToggleBtn').onclick = () => toggleSampleMode(!sampleEnabled, true);
    $('interactFocusBtn').onclick = () => { if (!sampleEnabled) toggleSampleMode(true, true); else view?.focusSample(); };
    if ($('interactTopDownBtn')) $('interactTopDownBtn').onclick = () => align3DTopDownWithSEM(true);
    $('interactCaseSelect').onchange = e => selectSimCase(Number(e.target.value), false);
    if ($('focusPt0DenseBtn')) {
      $('focusPt0DenseBtn').onclick = () => {
        selectedScanPointId = '0';
        selectedTrackId = null;
        selectedVertexIdx = null;
        sampleDetectedOnly = false;
        sampleAutoPct = false;
        sampleRenderPct = 100;
        showTeardrop3D = true;
        sampleOpacityScale = Math.min(sampleOpacityScale, 0.35);
        for (const [fg] of SAMPLE_FATE_META) sampleFateVis[fg] = true;
        for (const [sp] of SAMPLE_SPECIES_META) sampleSpeciesVis[sp] = true;
        sampleMechFilter = 'all';
        if (!sampleEnabled) {
          sampleEnabled = true;
          if (nanoEnabled) { nanoEnabled = false; syncNanoButtons(); }
          preset = 'sample';
          if ($('viewName')) $('viewName').textContent = views.sample;
          syncSampleButtons();
          syncBeam();
          refreshMarkers();
          updateHUD();
        }
        syncSample3DScene(false, true);
        renderInteractPanel();
        notify('已聚焦第 #0 號電子束點：100% 密集軌跡 + 3D 理論 Interaction Volume 淚滴分層包絡殼');
      };
    }
    if ($('showTeardrop3DChk')) {
      $('showTeardrop3DChk').onchange = e => {
        showTeardrop3D = e.target.checked;
        if (selectedScanPointId === 'all' && showTeardrop3D) {
          selectedScanPointId = '0';
        }
        if (!sampleEnabled && showTeardrop3D) toggleSampleMode(true, true);
        else syncSample3DScene(false);
        renderInteractPanel();
      };
    }
    $('modeAllTracksBtn').onclick = () => {
      if (!sampleDetectedOnly) return;
      sampleDetectedOnly = false;
      if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
      if (!sampleEnabled) toggleSampleMode(true, true);
      else syncSample3DScene(false);
      renderInteractPanel();
      notify('已切換為顯示全部電子（含試片內吸收與逸出）');
    };
    $('modeDetectedOnlyBtn').onclick = () => {
      sampleDetectedOnly = true;
      for (const [dfg] of DETECTOR_GROUP_META) sampleFateVis[dfg] = true;
      if (selectedTrackId != null) {
        const selT = getSampleFilteredState().byTrackId.get(Number(selectedTrackId));
        if (selT && !isDetectedFateGroup(selT.fg) && !sampleDetectedWithParents) {
          selectedTrackId = null;
          selectedVertexIdx = null;
        }
      }
      if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
      if (!sampleEnabled) toggleSampleMode(true, true);
      else syncSample3DScene(false);
      renderInteractPanel();
      notify('已切換為「只看被探測器捕捉的電子」模式');
    };
    if ($('detectedWithParentsChk')) {
      $('detectedWithParentsChk').onchange = e => {
        sampleDetectedWithParents = e.target.checked;
        if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
        syncSample3DScene(false);
        renderInteractPanel();
      };
    }
    $('selectAllPtsBtn').onclick = () => {
      selectedScanPointId = 'all';
      selectedTrackId = null;
      selectedVertexIdx = null;
      if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
      syncSample3DScene(false);
      renderInteractPanel();
    };
    $('sampleOpacitySlider').oninput = e => {
      sampleOpacityScale = Number(e.target.value) / 100;
      if ($('sampleOpacityVal')) $('sampleOpacityVal').textContent = Math.round(sampleOpacityScale * 100) + '%';
      view?.setSampleOpacity(sampleOpacityScale);
    };
    $('interactScanMapBox').onclick = e => {
      const c = currentCase();
      const pts = c?.interaction?.scan_points || [];
      if (!pts.length) return;
      const r = $('interactScanMapBox').getBoundingClientRect();
      const u = (e.clientX - r.left) / Math.max(1, r.width);
      const v = (e.clientY - r.top) / Math.max(1, r.height);
      const fovX = Math.max(20, Number(c.fov_x_nm || c.span_nm || 540));
      const fovY = Math.max(20, Number(c.fov_y_nm || fovX));
      const tx = (u - 0.5) * fovX;
      const ty = (0.5 - v) * fovY;
      let best = pts[0], bestD = Infinity;
      for (const pt of pts) {
        const d = Math.hypot((Number(pt.x_nm) || 0) - tx, (Number(pt.y_nm) || 0) - ty);
        if (d < bestD) { bestD = d; best = pt; }
      }
      selectedScanPointId = String(best.id);
      selectedTrackId = null;
      selectedVertexIdx = null;
      if (Number(best.id) === 0) {
        sampleAutoPct = false;
        sampleRenderPct = 100;
      } else if (sampleAutoPct) {
        sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
      }
      if (!sampleEnabled) toggleSampleMode(true, true);
      else syncSample3DScene(false, Number(best.id) === 0);
      renderInteractPanel();
      notify('已切換掃描點 #' + best.id + ' (' + best.structure + ')');
    };
    $('scanPointSelect').onchange = e => {
      selectedScanPointId = e.target.value;
      selectedTrackId = null;
      selectedVertexIdx = null;
      if (selectedScanPointId === '0') {
        sampleAutoPct = false;
        sampleRenderPct = 100;
      } else if (sampleAutoPct) {
        sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
      }
      syncSample3DScene(false, selectedScanPointId === '0');
      renderInteractPanel();
    };
    $('renderPctSlider').oninput = e => {
      sampleAutoPct = false;
      sampleRenderPct = Math.max(1, Math.min(100, Number(e.target.value)));
      $('interactPanel').querySelectorAll('[data-pct-preset]').forEach(b => b.classList.remove('active'));
      const st = syncSample3DScene(false);
      updateInteractInspectorAndList(st);
    };
    $('interactPanel').querySelectorAll('[data-pct-preset]').forEach(btn => {
      btn.onclick = () => {
        const val = btn.dataset.pctPreset;
        if (val === 'auto') {
          sampleAutoPct = true;
          sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
        } else {
          sampleAutoPct = false;
          sampleRenderPct = Number(val);
        }
        $('renderPctSlider').value = String(sampleRenderPct);
        $('interactPanel').querySelectorAll('[data-pct-preset]').forEach(b => {
          b.classList.toggle('active', val === b.dataset.pctPreset);
        });
        const st = syncSample3DScene(false);
        updateInteractInspectorAndList(st);
      };
    });
    $('interactPanel').querySelectorAll('[data-mech-chip]').forEach(chip => {
      chip.onclick = () => {
        const mc = chip.dataset.mechChip;
        sampleMechFilter = (mc !== 'all' && sampleMechFilter === mc) ? 'all' : mc;
        if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
        if (!sampleEnabled) toggleSampleMode(true, true);
        else syncSample3DScene(false);
        renderInteractPanel();
      };
    });
    $('interactPanel').querySelectorAll('[data-sample-fate]').forEach(chk => {
      chk.onchange = () => {
        sampleFateVis[chk.dataset.sampleFate] = chk.checked;
        chk.closest('.fate-card')?.classList.toggle('off', !chk.checked);
        if (sampleAutoPct) {
          sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
          $('renderPctSlider').value = String(sampleRenderPct);
        }
        const st = syncSample3DScene(false);
        updateInteractInspectorAndList(st);
      };
    });
    $('interactPanel').querySelectorAll('[data-sample-sp]').forEach(chk => {
      chk.onchange = () => {
        sampleSpeciesVis[chk.dataset.sampleSp] = chk.checked;
        if (sampleAutoPct) {
          sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
          $('renderPctSlider').value = String(sampleRenderPct);
        }
        const st = syncSample3DScene(false);
        updateInteractInspectorAndList(st);
      };
    });
    $('interactPanel').querySelectorAll('[data-sample-layer]').forEach(chk => {
      chk.onchange = () => {
        const lk = chk.dataset.sampleLayer;
        nanoLayerVis[lk] = chk.checked;
        view?.setSampleLayerVisible(lk, chk.checked);
        view?.setNanoLayerVisible(lk, chk.checked);
      };
    });
    if ($('sampleFieldChk')) {
      $('sampleFieldChk').onchange = e => {
        nanoFieldVis = e.target.checked;
        view?.setSampleFieldVisible(nanoFieldVis);
        view?.setNanoFieldVisible(nanoFieldVis);
      };
    }
  }

  function toggleNanoMode(on, focusStage = true) {
    nanoEnabled = Boolean(on);
    if (nanoEnabled && sampleEnabled) {
      sampleEnabled = false;
      syncSampleButtons();
      view?.setSampleOnlyMode(false);
    }
    syncNanoButtons();
    if (view) {
      if (!view.nanoGroup && currentCase()) view.setNanoCase(currentCase(), nanoEnabled);
      view.setNanoActive(nanoEnabled, focusStage);
      if (!nanoEnabled && !sampleEnabled) view.focus(view.focusIds || []);
    }
    if (nanoEnabled && focusStage) {
      preset = 'nano';
      $('viewName').textContent = views.nano;
      notify('已進入晶圓奈米試片與 3D 蒙地卡羅電子軌跡檢視');
    }
    if (tab === 'sim') renderSimPanel();
    updateHUD();
  }

  function modeIDs() {
    const ids=[...new Set((window.SEM_MODE_PARTS?.[activeMode] || []).filter(id=>byId.has(id)))];
    if(!angularMode()||channel==='all')return ids;
    return ids.filter(id=>{
      const assignment=detectorChannel(id);
      return !assignment || assignment===channel;
    });
  }
  const panelMobile=()=>matchMedia('(max-width:760px)').matches;
  const allIn=(ids,set)=>ids.length>0 && ids.every(id=>set.has(id));
  const checked = x=>x?'true':'false';
  const treeGroup=id=>id==='all'?allIDs():byCat.get(id)||detectorBranches.get(id)?.ids||groups.find(g=>g.key===id)?.ids||[];
  const searchStr=s=>s.toLocaleLowerCase().replace(/[\s_-]+/g,'');
  const renderStaticIcons=()=>document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
  function notify(message) {
    $('toast').textContent=message; $('toast').hidden=false;
    clearTimeout(toastTimer); toastTimer=setTimeout(()=>$('toast').hidden=true,2500);
  }
  function showDialog(title,html) {
    closeMenus(); $('dialogTitle').textContent=title; $('dialogBody').innerHTML=html;
    if (!$('dialog').open) $('dialog').showModal();
  }
  function showPanel(open) {
    $('sidebar').classList.toggle('open',open); $('shade').hidden=!open;
    $('openPanel').setAttribute('aria-expanded',checked(open));
  }
  function chooseTab(name) {
    tab=name;
    $('treePanel').hidden=name!=='tree';
    $('modePanel').hidden=name!=='modes';
    $('simPanel').hidden=name!=='sim';
    $('interactPanel').hidden=name!=='interact';
    for (const [id,active] of [['treeTab',name==='tree'],['modeTab',name==='modes'],['simTab',name==='sim'],['interactTab',name==='interact']]) {
      $(id).classList.toggle('active',active); $(id).setAttribute('aria-pressed',checked(active));
    }
    if(name==='modes') renderModes();
    if(name==='sim') renderSimPanel();
    if(name==='interact') renderInteractPanel();
    syncBeam(); refreshMarkers();
  }
  function updateCount() {
    $('counts').textContent=visible.size+' / '+parts.length+' 個元件可見';
    $('appearanceName').textContent=isolation?'隔離檢視':appearances[appearance] || '自訂顯示';
  }
  function selectIDs(ids,add=false) {
    const unique=[...new Set(ids.filter(id=>byId.has(id)))];
    if(!add) selected=new Set(unique);
    else if(allIn(unique,selected)) unique.forEach(id=>selected.delete(id));
    else unique.forEach(id=>selected.add(id));
    if(view) view.setSelection(selected);
    renderTree(); renderDetails(); refreshMarkers(); refreshExplode();
  }
  function applyVisible(ids) {
    visible=new Set(ids); view?.setVisibility(visible); updateCount(); renderTree(); renderDetails(); refreshMarkers(); syncBeam();
  }
  function toggleVisibility(ids) {
    isolation=null; appearance='custom';
    const next=new Set(visible), hide=allIn(ids,visible);
    ids.forEach(id=>hide?next.delete(id):next.add(id)); applyVisible(next);
  }
  function focusIDs(ids) {
    if(!ids.length || !view) return;
    if(ids.some(id=>!visible.has(id))) {
      const next=new Set([...visible,...ids]); appearance='custom'; isolation=null; applyVisible(next);
    }
    view.focus(ids); if(panelMobile()) showPanel(false);
  }
  function isolateIDs(ids) {
    if (!ids.length || !view) return;
    if (!isolation) isolation={ids:[...visible],appearance};
    applyVisible(ids); view.focus(ids);
    if(panelMobile()) showPanel(false);
  }
  function restore() {
    if(!isolation) return;
    const old=isolation; isolation=null; appearance=old.appearance;
    applyVisible(old.ids); view?.focus([]);
  }
  function setAppearance(key) {
    const keys=new Set(['gun','optics','stage','detectors','charge']);
    isolation=null; appearance=key;
    applyVisible(parts.filter(p=>key==='closed' || (key==='cut' ? p.category!=='covers' : keys.has(p.category))).map(p=>p.id));
    view?.focus([]); closeMenus();
  }
  function visibilityButton(ids,key) {
    const n=ids.filter(id=>visible.has(id)).length;
    const name=n===ids.length?'隱藏':'顯示';
    return '<button class="eye-btn '+(!n?'off':n<ids.length?'mixed':'')+'" data-eye="'+esc(key)+'" title="'+name+'元件" aria-label="'+name+'元件">'+icon(n?'eye':'eyeoff')+'</button>';
  }
  function groupHtml(key,title,ids,search,custom=false) {
    const groupMatch=search && searchStr(title).includes(search);
    const matches=!search || groupMatch?ids:ids.filter(id=>byId.get(id).matchText.includes(search));
    if(!matches.length) return '';
    const branch=detectorBranches.has(key);
    const expand=!!search||opened.has(key), single=allIn(ids,selected), pri=categories[branch?'detectors':key];
    const treeKey='g:'+key;
    let html='<div class="group-row '+(single?'chosen ':'')+(branch?'branch':'')+'"><button class="chevron '+(expand?'expanded':'')+'" data-fold="'+esc(key)+'" aria-expanded="'+expand+'" aria-label="展開或收合 '+esc(title)+'">'+icon('right')+'</button>'
      + '<button class="group-item" data-select="'+esc(treeKey)+'" title="選取 '+esc(title)+'"><span class="group-icon" style="--c:'+(pri?.[1]||'#95dbc3')+'">'+icon(custom?'link':branch?'layers':key)+'</span><span>'+esc(title)+'</span><span class="qty">'+(search?matches.length:ids.length)+'</span></button>'
      + (custom?'<button class="delete-btn" data-ungroup="'+esc(key)+'" title="解除群組" aria-label="解除群組">'+icon('unlink')+'</button>':'')+visibilityButton(ids,treeKey)+'</div>';
    if(expand && key==='detectors') {
      return html+Array.from(detectorBranches,([k,node])=>groupHtml(k,node.title,node.ids,groupMatch?'':search)).join('');
    }
    if(expand) html+=matches.map(id=>{
      const p=byId.get(id);
      return '<div class="leaf-row '+(branch?'branch-leaf ':'')+(selected.has(id)?'chosen ':'')+(visible.has(id)?'':'disabled-part')+'"><button class="leaf-item" data-select="p:'+esc(id)+'" title="'+esc(p.label+' · '+p.en)+'"><span class="leaf-name">'+esc(p.label)+'</span></button>'+visibilityButton([id],'p:'+id)+'</div>';
    }).join('');
    return html;
  }
  function renderTree() {
    const q=searchStr(query), rootVisible=rootOpen||!!q;
    let html='<div class="root-row '+(allIn(allIDs(),selected)?'chosen':'')+'"><button class="chevron '+(rootVisible?'expanded':'')+'" aria-expanded="'+rootVisible+'" aria-label="展開或收合主機" data-fold="all">'+icon('right')+'</button><button class="root-item" data-select="g:all">'+icon('cube')+'<span>SEM 主機組裝</span><span class="qty">'+parts.length+'</span></button>'+visibilityButton(allIDs(),'g:all')+'</div>';
    if(rootVisible) {
      const rows=Object.entries(categories).map(([key,[title]])=>groupHtml(key,title,treeGroup(key),q)).join('');
      const custom=groups.map(g=>groupHtml(g.key,g.name,g.ids,q,true)).join('');
      html+=rows+(custom?'<div class="tree-subtitle">自訂群組</div>'+custom:'')+(!rows&&!custom?'<div class="no-results">找不到符合的元件。</div>':'');
    }
    $('tree').innerHTML=html;
  }
  function renderDetails() {
    const ids=[...selected], p=byId.get(ids[0]), single=ids.length===1;
    let html='<div class="section-head"><span>元件屬性</span><span class="selection-summary"><i></i> '+ids.length+' SELECTED</span></div>';
    if(!ids.length) html+='<p>點選模型或階層中的元件，查看材質、功能與組裝關係。</p>';
    else {
      const groupName=groups.find(g=>g.ids.length===ids.length&&allIn(g.ids,selected))?.name
        ||Array.from(detectorBranches.values()).find(g=>g.ids.length===ids.length&&allIn(g.ids,selected))?.title
        ||Object.entries(categories).find(([k])=>treeGroup(k).length===ids.length&&allIn(treeGroup(k),selected))?.[1][0];
      const label=single?p.label:groupName||'已選取 '+ids.length+' 個元件';
      html+='<div class="part-title"><div class="part-emblem">'+icon(single?p.category:'layers')+'</div><div><h3>'+esc(label)+'</h3><span class="component-en">'+esc(single?p.en:ids.length+' components')+'</span></div></div>';
      if(single) html+='<p>'+esc(p.description)+'</p><div class="part-meta"><span>材質</span><span>'+esc(p.material)+'</span></div>';
      else html+='<div class="part-meta"><span>系統</span><span>'+[...new Set(ids.map(id=>categories[byId.get(id).category][0]))].map(esc).join('、')+'</span></div>';
      html+='<div class="detail-actions"><button class="secondary-btn" data-detail="focus">'+icon('target')+'聚焦</button><button class="secondary-btn accent-btn" data-detail="'+(isolation?'restore':'isolate')+'">'+icon(isolation?'reset':'isolate')+(isolation?'還原檢視':'單獨檢視')+'</button>'
        +(ids.length>1?'<button class="secondary-btn" data-detail="group" title="把選取的元件加入自訂群組">'+icon('link')+'群組</button>':'')+'</div>';
    }
    if(!ids.length && isolation) html+='<button class="detail-foot-btn" data-detail="restore">'+icon('reset')+'還原檢視</button>';
    $('details').innerHTML=html;
  }
  function persistGroups() {try{localStorage.setItem('sem-atlas-groups-v1',JSON.stringify(groups));}catch{}}
  function groupDialog() {
    const ids=[...selected]; if(ids.length<2) return;
    showDialog('建立元件群組','<form class="dialog-copy group-form" id="groupForm"><label for="groupName">群組名稱 · '+ids.length+' 個元件</label><input id="groupName" maxlength="48" required value="自訂群組 '+(groups.length+1)+'"><button class="solid-btn" type="submit">建立群組</button></form>');
    $('groupName').select();
    $('groupForm').onsubmit=e=>{
      e.preventDefault(); const name=$('groupName').value.trim(); if(!name) return;
      const key='custom-'+Date.now().toString(36); groups.push({key,name,ids}); persistGroups(); rootOpen=true;
      $('search').value=query=''; renderTree(); $('dialog').close(); $('tree').scrollTop=$('tree').scrollHeight; notify('已建立「'+name+'」');
    };
  }
  function syncModeToSimChannel() {
    const c = currentCase();
    if (!c) return;
    const prefs = modes[activeMode]?.prefCh || [];
    const chNames = Object.keys(c.channels || {});
    const match = prefs.map(pref => chNames.find(k => k.toLowerCase().includes(pref.toLowerCase()))).find(Boolean);
    if (match) {
      Object.keys(channelWeights).forEach(k => { channelWeights[k] = k === match ? 1.0 : 0.0; });
      activePresetKey = 'single:' + match;
      drawCompositeSEM();
    }
  }
  function renderModes() {
    const data=modes[activeMode], ids=modeIDs();
    let html='<h3>成像與電荷控制模式</h3><div class="mode-choices">';
    for(const [code,mode] of Object.entries(modes)) html+='<button class="mode-choice '+(code===activeMode?'active':'')+'" data-mode="'+code+'" aria-pressed="'+(code===activeMode)+'"><b>'+code+'</b><span>'+mode.name+'</span>'+icon(code===activeMode?'check':'right')+'</button>';
    html+='</div><div class="mode-detail"><span class="section-head">'+activeMode+'</span><h3>'+data.title+'</h3><p>'+data.desc+'</p><div class="flow">'+data.chain.map(esc).map(s=>'<span>'+s+'</span>').join(icon('right'))+'</div><div class="evidence">'+data.evidence+'</div>'
      +(angularMode()?'<label for="channel" class="channel-label">收集方位</label><select id="channel">'+Object.entries(channels).map(([value,name])=>'<option value="'+value+'" '+(value===channel?'selected':'')+'>'+name+'</option>').join('')+'</select>':'')
      + '<label class="toggle-line"><input id="beamSwitch" type="checkbox" '+(beam?'checked':'')+'>組裝時顯示電子路徑示意</label>'
      + '<div class="mode-actions"><button class="secondary-btn" data-mode-action="focus">'+icon('target')+'聚焦元件</button><button class="secondary-btn accent-btn" data-mode-action="'+(isolation?'restore':'isolate')+'">'+icon('isolate')+(isolation?'還原檢視':'隔離此模式')+'</button><button class="secondary-btn" data-mode-action="opensim">'+icon('sim')+'模擬影像</button></div>'
      + '<h4 class="section-head" style="margin-top:12px">關聯元件 <span>'+ids.length+'</span></h4><div class="mode-list">'+ids.map(id=>'<button data-mode-part="'+esc(id)+'">'+esc(byId.get(id).label)+'</button>').join('')+'</div></div>';
    $('modePanel').innerHTML=html;
    $('beamSwitch').onchange=e=>{beam=e.target.checked;syncBeam();};
    if($('channel'))$('channel').onchange=e=>{
      const wasIsolated=isolation&&allIn(modeIDs(),visible)&&modeIDs().length===visible.size;
      channel=e.target.value;
      const ids=modeIDs();
      if(wasIsolated)isolateIDs(ids);
      selectIDs(ids);syncBeam();renderModes();
      if (!wasIsolated && channel!=='all') focusIDs(['wafer',sectorID()]);
    };
  }
  function syncBeam() {
    const next=tab==='modes'&&beam&&visible.has('wafer')&&!nanoEnabled&&!sampleEnabled?activeMode:null;
    const key=next?next+'/'+(angularMode()?channel:'all'):'';
    if(view && view.uiBeam!==key){view.setBeam(next,angularMode()?channel:'all');view.uiBeam=key;}
  }
  function refreshMarkers() {
    markerSpecs=[];
    if (view && showTags && sampleEnabled) {
      const cw = $('scene').clientWidth || 800;
      for (const a of (view.getSampleAnchors?.() || [])) {
        markerSpecs.push({id: a.id, text: a.text, flip: a.x > cw * 0.55, secondary: false});
      }
    } else if(view && showTags && !nanoEnabled && (appearance!=='closed' || isolation)) {
      if (tab==='modes') {
        const ids=modeIDs();
        const collector=angularMode()?sectorID():ids.find(id=>/^(inlens-detector|se-grid|acc-gun)/.test(id))||ids.find(id=>byId.get(id)?.category==='detectors');
        for(const [id,text,flip] of [['wafer','晶圓表面',true],[collector,collector?byId.get(collector)?.label:'',false]]) if(id&&visible.has(id)) markerSpecs.push({id,text,flip});
      } else {
        const actual=[...selected].filter(id=>visible.has(id));
        if(actual.length===1) markerSpecs.push({id:actual[0],text:actual[0]==='wafer'?'300 mm 矽晶圓':byId.get(actual[0]).label,flip:true});
        if(!isolation && appearance!=='closed' && (!actual.length||actual[0]==='wafer')) {
          for(const [id,text,flip] of [['gun-shell','冷場發射電子槍',false],['inlens-detector','鏡筒內 In-Lens 探頭',false],['digitizer-pcb','訊號擷取電路',false]]) if(visible.has(id)) markerSpecs.push({id,text,flip,secondary:true});
        }
      }
    }
    $('markers').innerHTML=markerSpecs.map((m,i)=>{
      const s=m.flip?-1:1;
      return '<div class="annotation '+(m.flip?'flip ':'')+(m.secondary?'secondary':'primary')+'" data-marker="'+i+'"><svg class="leader" width="1" height="1" aria-hidden="true"><path d="M0 0 L'+(s*18)+' -16 H'+(s*65)+'" stroke="var(--tag-color)" stroke-width=".8" fill="none" opacity=".75"/></svg><span class="pin"></span><button class="tag-text" data-mark="'+esc(m.id)+'" title="選取 '+esc(m.text)+'">'+esc(m.text)+'</button></div>';
    }).join('');
    updateHUD();
  }
  function updateHUD() {
    if(!view) return;
    const w=$('scene').clientWidth,h=$('scene').clientHeight;
    const taken=[];
    markerSpecs.forEach((m,i)=>{
      const el=$('markers').children[i], p=view.getAnchor(m.id); if(!el) return;
      const tw=el.lastElementChild.offsetWidth || Math.min(170,14*m.text.length+12);
      const left=p&&(m.flip?p.x-65-tw:p.x+65), top=p&&p.y-28;
      const box=p&&{l:left,r:left+tw,t:top,b:top+24};
      const ok=p?.visible && left>=5 && box.r<w-12 && top>=6 && box.b<h-55 &&
        !(box.l<w*.38 && top<(panelMobile()?134:108)) &&
        !(box.r>w-65 && top>h*.25 && top<h*.71) &&
        !taken.some(b=>box.l<b.r+6 && box.r>b.l-6 && box.t<b.b+6 && box.b>b.t-6);
      el.style.visibility=ok?'visible':'hidden';
      if(ok){el.style.transform='translate('+p.x.toFixed(1)+'px,'+p.y.toFixed(1)+'px)';taken.push(box);}
    });
    const dirs=view.getAxisDirections(), colors={x:'#e89280',y:'#92d3a4',z:'#80b2de'};
    const axes=Object.entries(dirs).sort((a,b)=>a[1][2]-b[1][2]);
    $('axes').innerHTML=axes.map(([axis,[dx,dy]])=>{
      const x=39+dx*23,y=37+dy*23;
      return '<g stroke="'+colors[axis]+'"><path d="M39 37 L'+x+' '+y+'" stroke-width="1.7"/><circle cx="'+x+'" cy="'+y+'" r="2" fill="'+colors[axis]+'"/></g><text x="'+(39+dx*34)+'" y="'+(40+dy*32)+'" fill="'+colors[axis]+'" font-family="Consolas,monospace" font-size="10" text-anchor="middle">'+axis.toUpperCase()+'</text>';
    }).join('')+'<circle cx="39" cy="37" r="2.6" fill="#b4c4c6"/>';

    const phys = view.scalePhysical(82);
    const rawVal = Math.max(1e-6, phys.value);
    const power = 10 ** Math.floor(Math.log10(rawVal));
    const length = [5, 2, 1].map(n => n * power).find(n => n <= rawVal) || power / 2;
    $('scaleRule').style.width = (82 * length / rawVal) + 'px';
    if (phys.unit === 'nm') {
      if (length >= 1000) $('scaleLabel').textContent = Number((length / 1000).toPrecision(4)) + ' µm';
      else $('scaleLabel').textContent = Number(length.toPrecision(4)) + ' nm';
    } else {
      if (length < 0.001) $('scaleLabel').textContent = Number((length * 1e6).toPrecision(4)) + ' nm';
      else if (length < 1) $('scaleLabel').textContent = Number((length * 1000).toPrecision(4)) + ' µm';
      else $('scaleLabel').textContent = Number(length.toPrecision(4)) + ' mm';
    }
  }
  function closeMenus() {
    for(const [b,m] of [['viewBtn','viewMenu'],['appearance','appearanceMenu'],['explodeScope','scopeMenu']]) {$(m).hidden=true;$(b).setAttribute('aria-expanded','false');}
  }
  function menu(id,button,entries,current,callback) {
    const el=$(id), open=el.hidden; closeMenus(); if(!open) return;
    el.innerHTML=Object.entries(entries).map(([key,name])=>'<button data-option="'+esc(key)+'" class="'+(current===key?'current':'')+'">'+esc(name)+(current===key?icon('check'):'')+'</button>').join('');
    el.hidden=false;$(button).setAttribute('aria-expanded','true');
    el.onclick=e=>{const opt=e.target.closest('[data-option]');if(opt){callback(opt.dataset.option);closeMenus();}};
  }
  function chooseView(key) {
    if (key === 'sem_top') {
      align3DTopDownWithSEM(true);
      return;
    }
    if (key === 'sample') {
      toggleSampleMode(true, true);
      return;
    }
    if (key === 'nano') {
      toggleNanoMode(true, true);
      return;
    }
    if (sampleEnabled && (key === 'iso' || key === 'chamber')) {
      toggleSampleMode(false, false);
    }
    if (nanoEnabled && key !== 'chamber') {
      nanoEnabled = false;
      syncNanoButtons();
      view?.setNanoActive(false, false);
    }
    view?.setView(key);
    preset = key;
    $('viewName').textContent = sampleEnabled ? ('試片 · ' + (views[key] || key)) : (views[key] || '視圖');
    refreshMarkers();
  }
  function refreshExplode() {
    const scopeIDs=explodeScope==='all'?allIDs():[...selected];
    const values=new Set(scopeIDs.map(id=>Math.round((view?.getPartExplosion(id)||0)*100)));
    const value=values.size===1?[...values][0]:0;
    $('explode').value=value;$('explode').style.setProperty('--val',value+'%');$('explode').disabled=!scopeIDs.length;
    $('explodeValue').textContent=values.size>1?'混合':value+'%';
    $('explodeName').textContent=explodeScope==='all'?'分解檢視':'分解選取';
  }
  function setExplode(value,fit=false) {
    if(explodeScope==='all')view?.setExplosion(Number(value)/100);
    else view?.setPartExplosion(selected,Number(value)/100);
    refreshExplode();
    if(fit)view?.focus(explodeScope==='all'?[]:[...selected]);updateHUD();
  }
  function toolAction(action) {
    if(!view) return;
    if (action === 'sample') {
      toggleSampleMode(!sampleEnabled, true);
      return;
    }
    if (action === 'nano') {
      toggleNanoMode(!nanoEnabled, true);
      return;
    }
    const buttons={orbit:tool==='orbit',pan:tool==='pan',tags:showTags,grid:showGrid};
    if(action==='orbit'||action==='pan'){
      tool=action;view.setTool(tool);buttons.orbit=tool==='orbit';buttons.pan=tool==='pan';
      $('scene').style.cursor=tool==='pan'?'grab':'default';
    }
    if(action==='zoomIn'||action==='zoomOut') view.zoom(action==='zoomIn'?1.25:.8);
    if(action==='fit') { if (sampleEnabled) view.focusSample(); else if (nanoEnabled) view.focusNano(); else view.focus([]); }
    if(action==='tags'){showTags=!showTags;buttons.tags=showTags;refreshMarkers();}
    if(action==='grid'){showGrid=!showGrid;buttons.grid=showGrid;view.setGrid(showGrid);}
    for(const [key,on] of Object.entries(buttons)) {
      const btn=document.querySelector('[data-action="'+key+'"]');if(btn){btn.classList.toggle('active',on);btn.setAttribute('aria-pressed',checked(on));}
    }
  }
  function togglePip() {
    showPip = !showPip;
    $('pipCard').hidden = !showPip;
    $('stage').classList.toggle('has-pip', showPip);
    $('pipToggle').classList.toggle('active-hud', showPip);
  }
  function wireEvents() {
    $('guide').onclick=()=>showDialog('SEMVision G10e 模型與模擬說明',EVIDENCE);
    $('sampleQuickBtn').onclick=()=>toggleSampleMode(!sampleEnabled, true);
    $('nanoQuickBtn').onclick=()=>{ chooseTab('sim'); toggleNanoMode(!nanoEnabled, true); };
    $('pipToggle').onclick=togglePip;
    $('pipExpand').onclick=()=>{ chooseTab('sim'); if (panelMobile()) showPanel(true); };
    $('pipCanvasWrap').onclick=openSemLightbox;
    $('keys').onclick=()=>showDialog('操作方式','<div class="dialog-copy shortcuts">'+[
      ['拖曳旋轉／平移','R / H'],['縮放','滾輪、雙指或 + / −'],['符合視窗','F'],['只看試片：1:1 nm 電子互動追蹤','S'],['微觀試片與電子軌跡','N'],['顯示／隱藏左下即時影像窗','M'],['多選或取消選取','Shift + 點選'],['聚焦所選元件','雙擊階層元件'],['搜尋元件','/'],['顯示元件標示／地面格線','L / G'],['還原隔離檢視','Esc']
    ].map(([x,k])=>'<div><span>'+x+'</span><kbd>'+k+'</kbd></div>').join('')+'</div>');
    $('export').onclick=()=>{
      const desc=sampleEnabled ? '只看試片 1:1 nm 結構與電子軌跡網格' : ('保留目前可見的 '+visible.size+' 個機台元件、分解位置'+(nanoEnabled?'與奈米試片網格':''));
      showDialog('匯出三維模型與模擬影像','<div class="dialog-copy">'
        + '<button id="exportVisible" class="export-option" '+(!view||(!sampleEnabled&&!visible.size)?'disabled':'')+'>'+icon('layers')+'<span><strong>目前檢視 · 3D GLB 模型</strong><small>'+desc+'</small></span></button>'
        + '<button id="exportSemPng" class="export-option">'+icon('sim')+'<span><strong>目前混成 · 2D SEM 模擬影像 (PNG)</strong><small>含校準比例尺與目前多視角通道混成結果</small></span></button>'
        + '</div>');
      $('exportVisible').onclick=async()=>{
        const btn=$('exportVisible');btn.disabled=true;btn.querySelector('strong').textContent='正在建立 GLB…';
        try{await view.exportModel(groups);$('dialog').close();notify('已匯出目前檢視的 GLB');}
        catch(e){btn.disabled=false;btn.querySelector('strong').textContent='重新匯出目前檢視';notify('GLB 匯出失敗，請重新嘗試');console.error(e);}
      };
      $('exportSemPng').onclick=()=>{ $('dialog').close(); downloadCurrentSEMPNG(); };
    };
    $('dialogClose').onclick=()=>$('dialog').close();
    $('dialog').addEventListener('click',e=>{if(e.target===$('dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
    $('openPanel').onclick=()=>showPanel(true);$('closePanel').onclick=$('shade').onclick=()=>showPanel(false);
    $('treeTab').onclick=()=>chooseTab('tree');
    $('modeTab').onclick=()=>chooseTab('modes');
    $('simTab').onclick=()=>chooseTab('sim');
    $('interactTab').onclick=()=>{ chooseTab('interact'); if (!sampleEnabled) toggleSampleMode(true, true); };
    $('search').oninput=e=>{query=e.target.value;renderTree();};
    $('collapse').onclick=()=>{opened.clear();rootOpen=true;query=$('search').value='';renderTree();$('tree').scrollTop=0;};
    $('multi').onclick=()=>{multi=!multi;$('multi').setAttribute('aria-pressed',checked(multi));};
    const idsFor=key=>key.startsWith('g:')?treeGroup(key.slice(2)):[key.slice(2)];
    $('tree').onclick=e=>{
      const b=e.target.closest('button');if(!b)return;
      if(b.dataset.select)selectIDs(idsFor(b.dataset.select),multi||e.shiftKey||e.ctrlKey||e.metaKey);
      else if(b.dataset.eye)toggleVisibility(idsFor(b.dataset.eye));
      else if(b.dataset.fold) {
        const k=b.dataset.fold;
        if(k==='all')rootOpen=!rootOpen;
        else if(opened.has(k))opened.delete(k);else opened.add(k);
        renderTree();
      } else if(b.dataset.ungroup) {
        groups=groups.filter(g=>g.key!==b.dataset.ungroup);persistGroups();renderTree();notify('已解除自訂群組');
      }
    };
    let lastRow=null, lastClick=0;
    $('tree').addEventListener('click',e=>{
      const b=e.target.closest('[data-select]');if(!b)return;
      const now=performance.now();
      if(b.dataset.select===lastRow&&now-lastClick<380&&!multi&&!e.shiftKey){focusIDs(idsFor(b.dataset.select));lastRow=null;}
      else lastRow=b.dataset.select;
      lastClick=now;
    });
    $('details').onclick=e=>{
      const act=e.target.closest('[data-detail]')?.dataset.detail;
      if(act==='focus')focusIDs([...selected]);if(act==='isolate')isolateIDs([...selected]);if(act==='restore')restore();if(act==='group')groupDialog();
    };
    $('modePanel').onclick=e=>{
      const b=e.target.closest('button');if(!b)return;
      if(b.dataset.mode){
        const wasModeIsolation=isolation && modeIDs().length===visible.size && allIn(modeIDs(),visible);
        activeMode=b.dataset.mode;
        if(wasModeIsolation)isolateIDs(modeIDs());
        selectIDs(modeIDs());syncBeam();syncModeToSimChannel();renderModes();
      }
      if(b.dataset.modePart){const id=b.dataset.modePart;selectIDs([id]);focusIDs([id]);}
      if(b.dataset.modeAction) {
        if (b.dataset.modeAction === 'opensim') { chooseTab('sim'); return; }
        const ids=modeIDs();selectIDs(ids);
        if(b.dataset.modeAction==='restore')restore();
        else if(b.dataset.modeAction==='focus')focusIDs(ids);else isolateIDs(ids);
        renderModes();
      }
    };
    $('markers').onclick=e=>{
      const id=e.target.closest('[data-mark]')?.dataset.mark;
      if(!id) return;
      if (sampleEnabled && id.startsWith('det-')) {
        const fgMap = {'det-inlens':'det_inlens','det-etd':'det_etd','det-bse-annular':'det_bse_annular','det-bse-low':'det_bse_low'};
        const targetFg = fgMap[id];
        if (targetFg) {
          const soloNow = Object.entries(sampleFateVis).every(([k,v]) => k === targetFg ? v !== false : v === false);
          for (const [fg] of SAMPLE_FATE_META) sampleFateVis[fg] = soloNow ? true : (fg === targetFg);
          const st = syncSample3DScene(false);
          if (tab === 'interact') renderInteractPanel(); else updateInteractInspectorAndList(st);
          notify(soloNow ? '已恢復全部探測與吸收去向' : ('已篩選只看 ' + id.replace('det-','').toUpperCase() + ' 收集電子'));
        }
        return;
      }
      chooseTab('tree');selectIDs([id],multi||e.shiftKey);
    };
    $('viewBtn').onclick=()=>menu('viewMenu','viewBtn',views,preset,chooseView);
    $('explodeScope').onclick=()=>menu('scopeMenu','explodeScope',{all:'分解整機',selection:'只分解選取元件'},explodeScope,k=>{explodeScope=k;refreshExplode();});
    $('appearance').onclick=()=>menu('appearanceMenu','appearance',isolation?{restore:'還原隔離前檢視',...appearances}:appearances,isolation?'restore':appearance,k=>k==='restore'?restore():setAppearance(k));
    document.addEventListener('pointerdown',e=>{if(!e.target.closest('.popover-wrap'))closeMenus();});
    $('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{notify('目前視窗無法切換全螢幕');}};
    $('explode').oninput=e=>setExplode(e.target.value);
    $('explode').onchange=()=>{if(view&&(!view.focusIds?.length || isolation))view.focus([]);};
    $('assemble').onclick=()=>setExplode(0,true);
    document.querySelector('.viewport-tools').onclick=e=>{const b=e.target.closest('[data-action]');if(b)toolAction(b.dataset.action);};
    $('scene').addEventListener('pointerdown',e=>{motionStart=[e.clientX,e.clientY];});
    $('scene').addEventListener('pointermove',e=>{if(motionStart&&e.buttons&&tool==='orbit'&&e.button!==2&&Math.hypot(e.clientX-motionStart[0],e.clientY-motionStart[1])>5){preset='free';$('viewName').textContent='自由視角';motionStart=null;}});
    $('scene').addEventListener('pointerup',()=>motionStart=null);
    document.addEventListener('keydown',e=>{
      if($('dialog').open || e.ctrlKey||e.metaKey||e.altKey || e.isComposing)return;
      const input=e.target.tagName==='INPUT'||e.target.tagName==='SELECT';
      if(e.key==='Escape'){if(input)e.target.blur();if(!$('viewMenu').hidden||!$('appearanceMenu').hidden)closeMenus();else if($('sidebar').classList.contains('open'))showPanel(false);else if(isolation){restore();if(tab==='modes')renderModes();}return;}
      if(input)return;
      if(e.key==='/'){e.preventDefault();chooseTab('tree');if(panelMobile())showPanel(true);$('search').focus();return;}
      const kl = e.key.toLowerCase();
      if(kl==='s'){e.preventDefault();toggleSampleMode(!sampleEnabled, true);return;}
      if(kl==='n'){e.preventDefault();toggleNanoMode(!nanoEnabled, true);return;}
      if(kl==='m'){e.preventDefault();togglePip();return;}
      const actions={r:'orbit',h:'pan',f:'fit',l:'tags',g:'grid','+':'zoomIn','=':'zoomIn','-':'zoomOut'};
      if(actions[kl]){e.preventDefault();toolAction(actions[kl]);}
    });
    matchMedia('(max-width:760px)').addEventListener('change',()=>{showPanel(false);requestAnimationFrame(()=>{view?.resize();view?.focus(view.focusIds||[]);});});
  }
  async function boot() {
    renderStaticIcons();wireEvents();
    try {
      view=new SEMViewport($('scene'),{
        onPick:(id,add)=>{if(id){if(tab!=='tree')chooseTab('tree');selectIDs([id],multi||add);}else if(!add&&!multi)selectIDs([]);},
        onNanoPick:meta=>{if(meta?.nanoLabel)notify('奈米結構：'+meta.nanoLabel+' · 材質 '+meta.nanoMaterial+' ('+meta.nanoLayer+')');},
        onSamplePointPick:ptId=>{
          selectedScanPointId = String(ptId);
          selectedTrackId = null;
          selectedVertexIdx = null;
          if (sampleAutoPct) sampleRenderPct = computeAdaptivePct(getSampleFilteredState().eligibleTracks.length);
          syncSample3DScene(false);
          if (tab === 'interact') renderInteractPanel();
          const pt = (currentCase()?.interaction?.scan_points || []).find(p => Number(p.id) === Number(ptId));
          notify('已選取電子束掃描點 #' + ptId + (pt?.structure ? ' (' + pt.structure + ')' : ''));
        },
        onSampleTrackPick:trkId=>{
          selectedTrackId = Number(trkId);
          selectedVertexIdx = null;
          if (tab !== 'interact') chooseTab('interact');
          const st = syncSample3DScene(false);
          updateInteractInspectorAndList(st);
        },
        onChange:updateHUD
      });
      parts=view.parts;byId=new Map(parts.map(p=>[p.id,p]));
      for(const p of parts) {
        p.matchText=searchStr([p.label,p.en,p.id,p.material,p.description].join(' '));
        if(!byCat.has(p.category))byCat.set(p.category,[]);
        byCat.get(p.category).push(p.id);
      }
      for(const [key,title] of Object.entries({
        inlens:'In-Lens 鏡筒內探測',
        a:'BSE 扇區 A',b:'BSE 扇區 B',c:'BSE 扇區 C',d:'BSE 扇區 D',
        front:'前側低角度 BSE',rear:'後側低角度 BSE',
        se:'SE 收集與倍增管',common:'探測器支承與共用讀出'
      })){
        detectorBranches.set('channel-'+key,{title,ids:[]});
      }
      for(const id of byCat.get('detectors')||[]) {
        const branchKey = id.startsWith('inlens-') ? 'inlens' : (detectorChannel(id) || (id.startsWith('se-')?'se':'common'));
        const node=detectorBranches.get('channel-'+branchKey);
        node.ids.push(id);
        byId.get(id).matchText+=' '+searchStr(node.title);
      }
      try{
        const saved=JSON.parse(localStorage.setItem ? (localStorage.getItem('sem-atlas-groups-v1')||'[]') : '[]');
        if(Array.isArray(saved))groups=saved.filter(g=>typeof g.key==='string' && typeof g.name==='string'&&Array.isArray(g.ids)).map(g=>({...g,ids:[...new Set(g.ids.filter(id=>byId.has(id)))]})).filter(g=>g.ids.length>=2);
      }catch{}

      let extCases = window.VSEM_G10E_DATA?.cases;
      if (!extCases && window.VSEM_G10E_DATA?.cases_gz_b64 && typeof DecompressionStream !== 'undefined') {
        const b64 = window.VSEM_G10E_DATA.cases_gz_b64;
        const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
        const stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'));
        extCases = JSON.parse(await new Response(stream).text());
      }
      simCases = Array.isArray(extCases) && extCases.length ? extCases : buildFallbackSimCases();
      await selectSimCase(0, Boolean(window.VSEM_G10E_DATA?.defaultNanoView));

      visible=new Set(parts.filter(p=>p.category!=='covers').map(p=>p.id));
      view.setVisibility(visible);toolAction('orbit');selectIDs(['wafer']);updateCount();
      if (window.VSEM_G10E_DATA?.defaultSampleView) {
        chooseTab('interact');
        toggleSampleMode(true, true);
      } else if (window.VSEM_G10E_DATA?.defaultTab === 'interact') {
        chooseTab('interact');
      } else if (window.VSEM_G10E_DATA?.defaultTab === 'sim') {
        chooseTab('sim');
      }
      $('loadState').hidden=true;$('engineState').textContent='模型與模擬就緒';
      $('scene').addEventListener('webglcontextlost',e=>{e.preventDefault();$('engineState').textContent='繪圖暫停';notify('繪圖資源已中斷，重新載入頁面可恢復檢視');});
    }catch(err){
      console.error(err);$('loadState').classList.add('failed');
      $('loadState').innerHTML='無法啟動 WebGL 三維視圖。請在支援硬體加速的瀏覽器開啟。';
      $('engineState').textContent='三維繪圖未啟動';$('counts').textContent='離線模式';
    }
  }
  boot();
})();
