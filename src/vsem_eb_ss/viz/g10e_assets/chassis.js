/* SEM review tool service-side reconstruction. Lengths are in millimetres. */
function buildChassis(m) {
  const T = m.T;
  const halfPi = Math.PI / 2;
  const faceZ = [halfPi, 0, 0];
  const faceX = [0, 0, -halfPi];
  const palette = {
    shell: m.mat(0xd7dfdf, 0.28, 0.31),
    trim: m.mat(0x92a1a4, 0.54, 0.36),
    edge: m.mat(0x444f57, 0.62, 0.37),
    base: m.mat(0x27323a, 0.48, 0.42),
    graphite: m.mat(0x18252d, 0.32, 0.46),
    alu: m.mat(0xaebfc3, 0.79, 0.29),
    steel: m.mat(0xccd5d2, 0.84, 0.24),
    seal: m.mat(0x30383c, 0.04, 0.67),
    aqua: m.mat(0x356f79, 0.32, 0.36),
    blue: m.mat(0x387683, 0.35, 0.33),
    pcb: m.mat(0x205d4e, 0.20, 0.39),
    glass: m.mat(0x285663, 0.54, 0.16),
    copper: m.mat(0xbd8557, 0.77, 0.34),
    gold: m.mat(0xc7ac67, 0.66, 0.33),
    brass: m.mat(0xa69260, 0.71, 0.27),
    black: m.mat(0x161d23, 0.12, 0.53),
    white: m.mat(0xe1e6df, 0.19, 0.39),
    amber: m.mat(0xf6ac38, 0.23, 0.32),
    red: m.mat(0xbf5445, 0.21, 0.40),
    green: m.mat(0x6cbc9a, 0.19, 0.34),
    wafer: m.mat(0x777889, 0.79, 0.20)
  };
  const P = palette;
  const part = (group, id, zh, en, material, description, vector) =>
    m.part(group, id, zh, en, material, description, vector);
  const box = (g, x, y, z, w, h, d, mat, rot) => m.box(g, [x,y,z], [w,h,d], mat, rot);
  const cyl = (g, x, y, z, radius, height, mat, rot, sides = 24) =>
    m.cyl(g, [x,y,z], radius, radius, height, mat, rot, sides);
  const ring = (g, x, y, z, inside, outside, height, mat, rot) =>
    m.ring(g, [x,y,z], inside, outside, height, mat, rot);
  const line = (g, points, radius, mat) => m.tube(g, points, radius, mat);

  // Sheet-metal pressings and machined blocks have clipped corners.
  function plate(g, x, y, z, width, height, depth, corner, mat, rot, holes = []) {
    const a = width/2, b = height/2, c = Math.min(corner,a,b);
    const s = new T.Shape();
    s.moveTo(-a+c,-b); s.lineTo(a-c,-b); s.lineTo(a,-b+c);
    s.lineTo(a,b-c); s.lineTo(a-c,b); s.lineTo(-a+c,b);
    s.lineTo(-a,b-c); s.lineTo(-a,-b+c); s.closePath();
    for (const [px,py,widthOrRadius,rectHeight] of holes) {
      const cutout = new T.Path();
      if(rectHeight) {
        const l=px-widthOrRadius/2, r=px+widthOrRadius/2, b=py-rectHeight/2, t=py+rectHeight/2;
        cutout.moveTo(l,b);cutout.lineTo(l,t);cutout.lineTo(r,t);cutout.lineTo(r,b);cutout.closePath();
      } else cutout.absarc(px,py,widthOrRadius,0,Math.PI*2,true);
      s.holes.push(cutout);
    }
    const geom = new T.ExtrudeGeometry(s, {depth,bevelEnabled:false,steps:1,curveSegments:holes.length ? 20 : 1});
    geom.translate(0,0,-depth/2);
    m.mesh(g,geom,mat,[x,y,z],rot || [0,0,0]);
  }
  function bar(g, start, end, width, depth, mat) {
    const v = new T.Vector3(...end).sub(new T.Vector3(...start));
    const quat = new T.Quaternion().setFromUnitVectors(new T.Vector3(0,1,0),v.clone().normalize());
    const rot = new T.Euler().setFromQuaternion(quat);
    box(g,(start[0]+end[0])/2,(start[1]+end[1])/2,(start[2]+end[2])/2,width,v.length(),depth,mat,[rot.x,rot.y,rot.z]);
  }
  function boltsZ(g, x, y, z, w, h, radius = 5) {
    for (const dx of [-w/2,w/2]) for (const dy of [-h/2,h/2]) {
      cyl(g,x+dx,y+dy,z,radius,4,P.steel,faceZ,6);
      box(g,x+dx,y+dy,z+2.2,radius,1.6,1,P.edge);
    }
  }
  function pull(g, x, y, z, height) {
    for (const dy of [-height/2,height/2]) {
      box(g,x,y+dy,z+6,17,13,12,P.edge);
      box(g,x,y+dy,z+20,10,9,24,P.alu);
    }
    box(g,x,y,z+31,11,height+7,10,P.edge);
  }
  function slots(g, x, y, z, w, count, spacing, mat=P.graphite) {
    for (let i=0;i<count;i++) box(g,x,y+i*spacing,z,w,3,1.8,mat);
  }
  function nameplate(g, x,y,z, w=62) {
    box(g,x,y,z,w,21,1.5,P.edge);
    box(g,x-w*.24,y+3,z+1,w*.33,4,1,P.white);
    for(let i=0;i<9;i++) box(g,x+w*.04+i*w*.042,y,z+1,i%3===0?2:1,10,1,P.white);
  }
  function legend(g,x,y,z,w,h,title,subtitle='',style='dark'){
    if(typeof document==='undefined'||!document.createElement) {
      box(g,x,y,z,w,h,.65,style==='hazard'?P.amber:P.edge);
      return;
    }
    const canvas=document.createElement('canvas');
    canvas.width=512;
    canvas.height=128;
    const ctx=canvas.getContext('2d');
    if(!ctx)return;
    const hazard=style==='hazard', pale=style==='light';
    ctx.fillStyle=hazard?'#edb745':pale?'#e1e7e3':'#24353b';
    ctx.fillRect(0,0,512,128);
    ctx.strokeStyle=hazard?'#372e1f':pale?'#788d89':'#718486';
    ctx.lineWidth=3;ctx.strokeRect(3,3,506,122);
    if(hazard) {
      ctx.beginPath();ctx.moveTo(69,16);ctx.lineTo(119,106);ctx.lineTo(19,106);ctx.closePath();
      ctx.lineJoin='round';ctx.lineWidth=7;ctx.strokeStyle='#252b29';ctx.stroke();
      ctx.beginPath();ctx.moveTo(75,35);ctx.lineTo(54,73);ctx.lineTo(67,71);ctx.lineTo(63,93);
      ctx.lineTo(86,58);ctx.lineTo(71,60);ctx.closePath();ctx.fillStyle='#252b29';ctx.fill();
    } else {
      ctx.fillStyle=pale?'#376d74':'#84b5ad';
      ctx.fillRect(14,16,7,96);
    }
    const left=hazard?137:38, fg=hazard?'#282c26':pale?'#22373e':'#ecf1e9';
    ctx.fillStyle=fg;
    ctx.font='bold 45px Arial, sans-serif';
    ctx.fillText(title,left,subtitle?63:80,495-left);
    if(subtitle){
      ctx.font='24px Arial, sans-serif';
      ctx.fillText(subtitle,left,101,492-left);
    }
    const texture=new T.CanvasTexture(canvas);
    texture.name=title;
    texture.encoding=T.sRGBEncoding;
    texture.anisotropy=4;
    const ink=new T.MeshStandardMaterial({map:texture,metalness:.08,roughness:.6});
    ink.name=title+' printed legend';
    m.mesh(g,new T.PlaneGeometry(w,h),ink,[x,y,z],[0,0,0]);
  }
  function vacuumFlange(g, x,y,z, r, axis) {
    const rot = axis==='x' ? faceX : axis==='z' ? faceZ : [0,0,0];
    ring(g,x,y,z,r*.52,r,12,P.steel,rot);
    for(let i=0;i<8;i++){
      const a=i*Math.PI/4, u=Math.cos(a)*r*.78,v=Math.sin(a)*r*.78;
      cyl(g,x+(axis==='x'?8:u),y+(axis==='y'?8:axis==='x'?u:v),
        z+(axis==='z'?8:v),r*.072,6,P.edge,rot,6);
    }
  }

  const skid = part('frame','base-skid','焊接底座與踢腳板','Welded base skid','粉體烤漆鋼板','機體與前端搬送模組共用的基準底架，承載機櫃與隔振支座。',[0,-230,0]);
  plate(skid,15,101,-6,1990,1070,97,32,P.base,faceZ);
  plate(skid,15,159,-6,1990,1070,22,26,P.trim,faceZ);
  for(const x of [-795,-307,228,767]) slots(skid,x,88,530,200,3,10,P.edge);
  const feet = part('frame','leveling-feet','可調式水平腳座','Adjustable leveling feet','不鏽鋼、丁腈橡膠','螺紋支柱調整整機水平，底部彈性墊提供與地面的接觸。',[0,-310,0]);
  for(const x of [-850,-515,478,890]) for(const z of [-394,412]) {
    cyl(feet,x,16,z,46,22,P.seal);
    m.cyl(feet,[x,33,z],27,45,18,P.trim);
    cyl(feet,x,51,z,15,23,P.steel); cyl(feet,x,55,z,26,10,P.edge,undefined,6);
  }
  const frame = part('frame','structural-bays','主機承重機架','Main structural frame','烤漆鋼、鋁擠型','後柱、底層橫樑及上框共同限定外罩基準；前側保持檢修通道。',[0,0,-150]);
  for(const x of [-552,550]) {
    box(frame,x,1116,-443,57,1890,63,P.shell);
    box(frame,x,1115,-405,15,1880,8,P.alu);
    box(frame,x,215,0,55,81,903,P.edge);
  }
  // Only the far front pillar is left in the cutaway.
  box(frame,-556,1100,455,45,1853,45,P.shell);
  box(frame,-556,1100,477,12,1843,3,P.trim);
  for(const z of [-443,451]) box(frame,0,201,z,1135,65,53,P.edge);
  box(frame,0,2051,-439,1154,63,73,P.shell);
  box(frame,-555,2050,6,56,60,936,P.shell);
  const rear = part('frame','rear-bulkhead','後側維修隔板','Rear service bulkhead','烤漆鋼板','後壁有分片接縫、通風區及配線固定面。',[0,10,-330]);
  for(const x of [-281,281]){
    plate(rear,x,1145,-472,554,1753,24,13,P.shell);
    for(const dx of [-221,221]) for(const y of [330,1000,1895]) cyl(rear,x+dx,y,-457,5,4,P.edge,faceZ,6);
    for(const h of [0,1]) for(let i=0;i<8;i++) box(rear,x+(h?116:-116),1735+i*15,-457,137,4,2,P.trim);
  }
  box(rear,-534,943,-442,25,1430,27,P.trim);
  const sideSpine = part('frame','left-service-column','左側設備隔艙','Left service partition','烤漆鋼板、陽極處理鋁','隔開電子光學區與晶圓前端模組，並保留晶圓傳送開口。',[-230,0,-30]);
  for(const y of [416,1552]) {
    const h=y===416?490:735;
    plate(sideSpine,-571,y,-247,411,h,31,12,P.shell,[0,halfPi,0]);
  }
  const isol = part('frame','pneumatic-isolators','氣動隔振支座','Pneumatic vibration isolators','鋼、織物增強橡膠','四支氣囊隔振器承載真空腔及載台所在的平台。',[0,-130,0]);
  for(const x of [-310,310]) for(const z of [-216,215]) {
    box(isol,x,240,z,123,23,125,P.edge);
    cyl(isol,x,282,z,53,68,P.trim);
    for(let i=0;i<3;i++) cyl(isol,x,316+i*16,z,53-i*1.5,12,P.seal);
    cyl(isol,x,368,z,52,20,P.alu); cyl(isol,x,405,z,25,55,P.steel);
    box(isol,x,431,z,114,24,115,P.trim);
  }
  const bench = part('frame','metrology-bench','量測基準平台','Metrology reference bench','精密研磨花崗岩、鋼','中央支撐基準採低反射深色表面，固定腔體底部支柱。',[0,-105,0]);
  plate(bench,0,462,0,857,635,61,35,P.graphite,faceZ);
  plate(bench,0,498,0,825,612,11,28,P.edge,faceZ);
  for(const x of [-318,318]) for(const z of [-210,210]){
    cyl(bench,x,582,z,31,160,P.alu); cyl(bench,x,512,z,49,12,P.steel);
    cyl(bench,x,658,z,43,15,P.steel);
  }
  const head = part('covers','cabinet-top','主機上蓋與上飾板','Roof and front header','粉體烤漆鋼板','包覆主機頂面與前方上樑，供電子光柱上方維修。',[0,470,0]);
  plate(head,0,2083,0,1210,1020,34,22,P.shell,faceZ,[[28,-65,300,270]]);
  for(const x of [-130,186]) box(head,x,2110,-65,15,54,296,P.shell);
  for(const z of [-205,75]) box(head,28,2110,z,302,54,15,P.shell);
  plate(head,28,2141,-65,341,305,12,10,P.shell,faceZ);
  for(const x of [-119,175]) for(const z of [-190,60]) cyl(head,x,2149,z,5,4,P.trim,undefined,6);
  plate(head,0,2024,493,1190,115,23,12,P.shell);
  box(head,-310,2007,507,305,9,2,P.aqua);
  legend(head,-311,2044,506,303,49,'WAFER REVIEW','ELECTRON BEAM SYSTEM','light');
  box(head,0,1953,490,1151,22,24,P.trim);
  // Back-facing returns close the perimeter of the service compartment.
  for(const side of [-1,1]) box(head,side*578,1104,-485,53,1834,26,P.shell);
  for(const side of [-1,1]) box(head,side*596,2049,0,25,37,978,P.shell);
  box(head,0,2021,-484,1152,101,27,P.shell);
  box(head,0,1142,-483,9,1740,5,P.seal);
  for(const x of [-515,-45,45,515]) for(const y of [321,1112,1963]) cyl(head,x,y,-487,5.2,5,P.trim,faceZ,6);
  plate(head,0,252,488,1150,47,24,5,P.shell);
  plate(head,0,214,-484,1153,97,26,7,P.shell);
  const leftCover = part('covers','left-skin','左側外罩','Left cabinet skins','烤漆鋼板','分片式側板包含通風口與服務側拆卸固定點。',[-540,0,0]);
  plate(leftCover,-597,1111,3,987,1843,25,12,P.shell,[0,halfPi,0],[[3,-120,355,174]]);
  for(const y of [550,1538]) box(leftCover,-611,y,3,2,y===550?710:900,3,P.trim);
  for(const z of [-244,251]) for(let i=0;i<11;i++) box(leftCover,-612,385+i*12,z,2,4,255,P.edge);
  const rightCover = part('covers','right-skin','右側隔音外罩','Right cabinet enclosure','粉體烤漆鋼板','主機右側兩片可拆面板。',[580,0,0]);
  for(const z of [-244,251]) plate(rightCover,594,1113,z,491,1843,24,12,P.shell,[0,halfPi,0]);
  const doors = part('covers','front-service-doors','前方雙開維修門','Front service doors','鋼板、鋁把手、壓縮密封條','拆開雙門即可進入柱體、腔室及下層維護空間。',[0,0,625]);
  for(const x of [-285,285]) {
    plate(doors,x,1107,493,562,1668,29,14,P.shell);
    box(doors,x,365,509,523,3,1.6,P.trim);
    pull(doors,x<0?-51:51,1027,510,128);
    for(const y of [450,1690]) box(doors,x<0?-547:547,y,512,15,57,11,P.trim);
  }
  legend(doors,-331,1834,510,106,28,'SERVICE ACCESS','COLUMN / CHAMBER');
  box(doors,398,1804,510,78,59,3,P.base);
  cyl(doors,398,1806,516,21,9,P.amber,faceZ);
  cyl(doors,398,1806,527,11,20,P.red,faceZ);
  cyl(doors,398,1806,539,16,10,P.red,faceZ);
  const beacon = part('frame','stack-beacon','三色狀態燈塔','Equipment stack light','著色聚碳酸酯、不鏽鋼','燈塔固定於後樑，可顯示設備運行與警示狀態。',[-85,155,-27]);
  cyl(beacon,-477,2098,-415,15,66,P.steel);
  for(let i=0;i<3;i++){
    cyl(beacon,-477,2145+i*30,-415,22,24,[P.green,P.amber,P.red][i]);
    cyl(beacon,-477,2159+i*30,-415,23,5,P.edge);
  }

  const vessel = part('vacuum','chamber-weldment','試片真空腔本體','Specimen chamber weldment','鋁合金、真空密封件','底板、後壁與部分側壁圍成載台空間；正向剖開可看見載台構造。',[0,-65,-140]);
  plate(vessel,0,690,0,792,618,49,40,P.alu,faceZ,[[250,100,37],[-290,129,21]]);
  plate(vessel,0,720,0,752,572,11,35,P.edge,faceZ,[[0,0,451,386],[250,100,24],[-290,129,21]]);
  plate(vessel,0,1007,-289,761,605,25,22,P.alu,undefined,[
    [236,83,32], [313,163,17], [263,-67,6], [-86,49,8], [226,-31,7], [159,26,12]
  ]);
  box(vessel,0,1299,-287,776,23,48,P.steel);
  // A transfer aperture interrupts the left wall at wafer elevation.
  for(const y of [814,1180]) box(vessel,-370,y,0,22,y===814?178:221,553,P.alu);
  for(const z of [-218,218]) box(vessel,-370,986,z,22,172,114,P.alu);
  box(vessel,-364,1298,0,43,22,578,P.steel);
  for(const x of [-337,-225,-112,0,112,225,337]) {
    cyl(vessel,x,1302,-274,5,9,P.edge,undefined,6);
    cyl(vessel,x,719,273,5,8,P.edge,undefined,6);
  }
  const columnMount = part('frame','column-saddle','電子光柱支撐鞍座','Column mounting saddle','鋁合金、不鏽鋼','兩支機加工懸臂把柱體定位環連接至腔體基準，支撐力經後腔壁傳回隔振平台。',[0,92,-170]);
  for(const sign of [-1,1]){
    const x=sign*154;
    box(columnMount,x,1311,-277,99,20,85,P.steel);
    box(columnMount,x,1405,-277,60,184,64,P.trim);
    box(columnMount,x,1488,-277,84,30,80,P.alu);
    bar(columnMount,[x,1488,-281],[sign*68,1488,-56],39,43,P.alu);
    bar(columnMount,[x,1369,-274],[sign*95,1470,-110],22,23,P.trim);
    for(const dx of [-33,33]) cyl(columnMount,x+dx,1325,-272,6,8,P.edge,undefined,6);
  }
  // The cradle remains open at the front of the functional column cutaway.
  function saddleArc(g,y,inside,outside,height,angleStart,angleEnd,mat){
    const path=new T.Shape(), n=36;
    for(let k=0;k<=n;k++){
      const a=angleStart+(angleEnd-angleStart)*k/n;
      if(k===0)path.moveTo(Math.sin(a)*outside,-Math.cos(a)*outside);
      else path.lineTo(Math.sin(a)*outside,-Math.cos(a)*outside);
    }
    for(let k=n;k>=0;k--){
      const a=angleStart+(angleEnd-angleStart)*k/n;
      path.lineTo(Math.sin(a)*inside,-Math.cos(a)*inside);
    }
    path.closePath();
    const geom=new T.ExtrudeGeometry(path,{depth:height,bevelEnabled:false,steps:1,curveSegments:1});
    geom.translate(0,0,-height/2);
    m.mesh(g,geom,mat,[0,y,0],faceZ);
  }
  saddleArc(columnMount,1507,66,110,18,-1.77,1.77,P.steel);
  for(const sign of [-1,1]) {
    cyl(columnMount,sign*91,1520,-10,8,9,P.edge,undefined,6);
    cyl(columnMount,sign*49,1520,-79,8,9,P.edge,undefined,6);
  }
  const sourceMount = part('frame','source-stabilizer','電子源側向定位支架','Source stabilizer','鋁合金、不鏽鋼','上段支架連接柱體後側法蘭與鞍座支柱，抑制電子源側向位移。',[0,139,-201]);
  for(const sign of [-1,1]){
    const x=sign*154;
    cyl(sourceMount,x,1653,-277,14,308,P.steel);
    cyl(sourceMount,x,1509,-277,24,12,P.alu);
    cyl(sourceMount,x,1807,-277,23,19,P.trim);
    bar(sourceMount,[x,1809,-277],[sign*69,1827,-47],17,22,P.trim);
  }
  saddleArc(sourceMount,1829,70,92,13,-1.45,1.45,P.trim);
  const wallF = part('covers','chamber-access-face','試片腔前檢修板','Chamber access plate','鋁合金、不鏽鋼緊固件','厚壁前蓋以螺栓及壓縮密封圈接合，中央設觀察窗。',[0,35,400]);
  for(const x of [-229,229]) box(wallF,x,1008,289,310,580,29,P.alu);
  for(const y of [797,1219]) box(wallF,0,y,289,150,158,29,P.alu);
  ring(wallF,0,1008,308,69,109,32,P.steel,faceZ);
  cyl(wallF,0,1008,322,70,8,P.glass,faceZ);
  for(const x of [-326,-165,0,165,326]) for(const y of [751,1264]) cyl(wallF,x,y,306,7,9,P.edge,faceZ,6);
  const wallR = part('covers','chamber-right-wall','試片腔右側板與上蓋','Right wall and chamber lid','鋁、不鏽鋼','右側壁與中央具有電子光柱通孔的上蓋，拆開可看見晶圓與物鏡。',[360,230,0]);
  plate(wallR,373,1010,0,572,585,25,8,P.alu,[0,halfPi,0],[[45,108,62,70]]);
  for(const x of [-242,242]) box(wallR,x,1298,0,276,23,572,P.alu);
  for(const z of [-197,197]) box(wallR,0,1298,z,208,23,178,P.alu);
  ring(wallR,0,1302,0,95,152,19,P.steel);
  // A rear ledge carries a sight glass without obscuring the cutaway.
  const optic = part('vacuum','aux-viewport','光學觀察視窗','Optical viewport','熔融石英、不鏽鋼','法蘭將光學通道與真空腔密封隔離；窗口的大小與安裝位置為配置示意。',[35,35,-225]);
  vacuumFlange(optic,236,1090,-261,59,'z');
  cyl(optic,236,1090,-251,32,7,P.glass,faceZ);

  const turbo = part('vacuum','turbo-pump','渦輪分子幫浦','Turbomolecular pump','鋁、不鏽鋼','進氣法蘭與腔底相接，下段為馬達及排氣端。',[120,-125,143]);
  box(turbo,250,514,100,145,20,146,P.trim);
  cyl(turbo,250,558,100,68,75,P.aqua);
  for(let i=0;i<6;i++) cyl(turbo,250,532+i*10,100,75,4,P.trim);
  m.cyl(turbo,[250,613,100],76,67,50,P.alu);
  ring(turbo,250,647,100,49,68,25,P.steel);
  vacuumFlange(turbo,250,664,100,89,'y');
  box(turbo,307,556,133,43,39,50,P.edge);
  const rotor=part('vacuum','turbo-inlet-rotor','分子幫浦入口轉子','Turbopump inlet rotor','高強度鋁合金','傾斜葉片位於進氣法蘭下方，轉動時將氣體分子向後級輸送。',[155,-85,108]);
  cyl(rotor,250,647,100,13,22,P.alu);
  for(let n=0;n<18;n++){
    const a=n*2*Math.PI/18;
    box(rotor,250+28*Math.cos(a),648,100+28*Math.sin(a),37,3,8,P.steel,[.36,-a,0]);
  }
  const rough = part('vacuum','roughing-pump','乾式前級幫浦','Dry backing pump','鋁鑄件、烤漆鋼','乾式幫浦接收渦輪幫浦的前級管線，底腳與機體彈性連接。',[125,-70,270]);
  plate(rough,254,218,306,333,153,25,15,P.edge,faceZ);
  for(const x of [144,351]) box(rough,x,239,306,42,23,134,P.seal);
  plate(rough,250,306,306,300,126,112,24,P.aqua);
  for(let i=0;i<10;i++) box(rough,142+i*23,310,367,6,78,12,P.trim);
  cyl(rough,250,311,306,59,275,P.blue,faceX);
  cyl(rough,390,311,306,58,20,P.alu,faceX);
  for(const x of [170,327]) cyl(rough,x,382,306,22,41,P.steel);
  legend(rough,270,348,370,90,20,'DRY PUMP','FORELINE');
  const foreline = part('vacuum','foreline','前級真空波紋管','Vacuum foreline bellows','不鏽鋼、氟橡膠','波紋管與夾箍降低幫浦振動傳遞，連接渦輪排氣口與前級泵。',[100,-30,160]);
  line(foreline,[[311,557,134],[390,548,153],[440,534,174],[463,505,210],[463,462,218],[463,430,230],[427,411,307],[381,407,331],[327,403,306]],15,P.steel);
  for(let i=0;i<8;i++) cyl(foreline,464,453+i*6,220-i*.9,18,3.3,P.trim);
  cyl(foreline,327,403,306,29,9,P.steel);
  const valve = part('vacuum','isolation-valve','隔離閥與氣動致動器','Vacuum isolation valve','不鏽鋼、鋁','隔離腔室支路的氣動閥與連接法蘭。',[-68,-40,175]);
  ring(valve,-290,627,129,23,38,75,P.steel);
  ring(valve,-290,660,129,23,54,12,P.trim);
  box(valve,-290,589,129,85,42,81,P.alu);
  cyl(valve,-290,554,129,31,40,P.blue);
  cyl(valve,-290,584,179,17,46,P.steel,faceZ);
  line(valve,[[-290,584,198],[-283,584,254],[-251,579,305],[-220,553,353],[-188,463,365],[-135,411,367],[52,404,361],[119,404,338],[170,403,306]],12,P.steel);
  cyl(valve,170,403,306,26,9,P.steel);
  const gauge = part('vacuum','vacuum-gauge','腔體真空計','Chamber vacuum gauge','不鏽鋼、陽極處理鋁','經由小口徑法蘭與腔室相通，電氣端將壓力量測訊號送往控制器。',[36,55,-175]);
  cyl(gauge,313,1170,-357,19,102,P.steel,faceZ);
  vacuumFlange(gauge,313,1170,-323,36,'z');
  cyl(gauge,313,1170,-391,37,45,P.aqua,faceZ);
  box(gauge,313,1201,-391,32,25,27,P.black);

  const loadStand = part('handling','loadport-pedestal','晶圓盒裝載埠','FOUP load port','鋁合金、烤漆鋼','承載前開式晶圓盒的平台，三點定位銷搭配前方固定裝置。',[-300,0,180]);
  plate(loadStand,-781,510,271,321,660,250,18,P.shell);
  plate(loadStand,-781,848,294,397,453,29,18,P.trim,faceZ);
  plate(loadStand,-781,876,311,367,420,18,15,P.alu,faceZ);
  for(const x of [-910,-653]) cyl(loadStand,x,894,389,9,16,P.brass);
  cyl(loadStand,-781,894,194,9,16,P.brass);
  slots(loadStand,-782,300,398,148,10,11,P.trim);
  legend(loadStand,-782,743,398,166,39,'LOAD PORT 01','300 mm WAFER CARRIER');
  const loadControls = part('handling','loadport-controls','裝載埠操作面板','Load-port controls','鋁、聚碳酸酯、矽橡膠','面板提供載入狀態及本地操作按鍵。',[-200,-20,200]);
  plate(loadControls,-779,786,405,233,56,10,7,P.edge);
  for(let i=0;i<4;i++){
    box(loadControls,-865+i*28,792,411,14,6,2,[P.green,P.green,P.amber,P.trim][i]);
    box(loadControls,-865+i*28,778,411,14,3,2,P.white);
  }
  for(const x of [-726,-694]) cyl(loadControls,x,786,412,10,6,P.graphite,faceZ);
  const carrier = part('handling','foup-shell','前開式晶圓盒殼體','FOUP shell','著色工程塑膠','晶圓盒遮蔽搬送中的晶圓；外殼、提把、定位板與門板分件呈現。',[-300,100,180]);
  const polymer = m.mat(0xb4974e,0.14,0.26);
  polymer.transparent = true; polymer.opacity = .45;
  polymer.depthWrite = false;
  const housingX = -782, housingZ = 306;
  plate(carrier,housingX,915,housingZ,345,353,24,29,P.edge,faceZ);
  plate(carrier,housingX,1175,housingZ,338,349,16,30,polymer,faceZ);
  plate(carrier,housingX,1045,housingZ+165,326,247,10,22,polymer);
  for(const dx of [-163,163]) {
    plate(carrier,housingX+dx,1046,housingZ,337,250,9,19,polymer,[0,halfPi,0]);
    for(const zz of [-126,126]) box(carrier,housingX+dx,1042,housingZ+zz,13,224,10,P.trim);
    box(carrier,housingX+dx,1176,housingZ,18,17,258,P.edge);
  }
  for(const dx of [-49,49]) box(carrier,housingX+dx,1195,housingZ,16,28,43,P.trim);
  plate(carrier,housingX,1212,housingZ,153,85,11,14,P.edge,faceZ);
  const combs = part('handling','foup-slot-combs','晶圓盒定位梳齒','FOUP slot combs','工程塑膠','兩側成對梳齒提供 25 個固定間距的晶圓儲位。',[-340,30,105]);
  for(const dx of [-139,139]) {
    box(combs,housingX+dx,1047,312,10,235,125,P.base);
    for(let slot=0;slot<25;slot++) box(combs,housingX+dx,932+slot*9.2,307,22,2.4,129,P.trim);
  }
  for(const [index,slot] of [1,5,8,12,18,22].entries()){
    const wafer=part('handling','foup-wafer-'+(slot+1),'匣內晶圓 '+(slot+1)+' 號槽','Stored wafer · slot '+(slot+1),'單晶矽','晶圓盒中的 300 mm 晶圓；各片可獨立取出或檢視。',[-360-index*15,20+index*30,210]);
    cyl(wafer,housingX,934+slot*9.2,307,150,1.2,P.wafer,undefined,64);
  }
  const door = part('handling','foup-door','晶圓盒前門與開門器','FOUP door opener','工程塑膠、不鏽鋼、鋁合金','開門機構位於晶圓盒與前端搬送區之間。',[-260,-130,25]);
  plate(door,-782,1041,125,332,265,18,20,P.base);
  for(const x of [-890,-674]){
    cyl(door,x,1045,111,17,10,P.alu,faceZ);
    box(door,x,1045,104,18,4,1.5,P.edge);
  }
  for(const x of [-902,-661]) box(door,x,698,96,19,340,25,P.trim);
  box(door,-782,793,100,250,60,25,P.alu);
  const robotBase=part('handling','efem-robot-drive','晶圓機械手 Z 軸','EFEM robot Z drive','鋁合金、不鏽鋼、線性導軌','搬送機構的升降基座與旋轉軸位於晶圓盒與負載鎖之間。',[-315,-70,-110]);
  box(robotBase,-802,221,-121,254,37,243,P.edge);
  plate(robotBase,-802,445,-121,154,422,129,15,P.shell);
  for(const x of [-851,-753]) cyl(robotBase,x,728,-114,14,286,P.steel);
  cyl(robotBase,-800,788,-120,51,212,P.trim);
  cyl(robotBase,-800,882,-120,69,51,P.edge);
  cyl(robotBase,-800,910,-120,73,20,P.alu);
  const arm=part('handling','efem-scara','雙連桿搬送臂','Articulated transfer arm','陽極處理鋁合金','水平雙連桿把晶圓自前端裝載埠傳至負載鎖。',[-300,60,-100]);
  bar(arm,[-800,928,-120],[-890,928,-278],58,38,P.shell);
  cyl(arm,-800,934,-120,55,37,P.shell);
  cyl(arm,-890,942,-278,38,55,P.edge);
  bar(arm,[-890,968,-278],[-694,968,-161],43,32,P.alu);
  cyl(arm,-694,978,-161,33,43,P.edge);
  const fork=part('handling','efem-wafer-fork','晶圓搬送叉','Wafer end effector','氧化鋁陶瓷、陽極處理鋁','薄型雙叉支撐晶圓下緣，避免接觸圖案表面。',[-190,140,-90]);
  bar(fork,[-694,998,-161],[-621,998,-112],27,9,P.alu);
  for(const side of [-1,1]){
    bar(fork,[-622,998,-112],[-592,998,-111+side*52],9,9,P.white);
    bar(fork,[-592,998,-111+side*52],[-504,998,-70+side*56],12,8,P.white);
    cyl(fork,-516,1006,-76+side*55,6,3,P.seal);
  }
  const loadlock=part('handling','wafer-load-lock','晶圓負載鎖','Wafer load lock','真空級鋁合金、不鏽鋼','將前端常壓搬送區與主腔的真空環境分隔，附薄型門與氣缸。',[-240,25,0]);
  for(const y of [918,1066]) plate(loadlock,-493,y,0,216,343,18,18,P.alu,faceZ);
  for(const z of [-161,161]) box(loadlock,-493,993,z,217,141,20,P.trim);
  for(const x of [-580,-407]) {
    for(const z of [-132,132]) cyl(loadlock,x,1081,z,6,7,P.edge,undefined,6);
    box(loadlock,x,1088,-23,42,32,203,P.edge);
    for(const z of [-75,26]) cyl(loadlock,x,1129,z,17,60,P.trim);
  }
  const miniEnv=part('handling','efem-air-filter','前端潔淨過濾機組','EFEM fan filter unit','鋼板、纖維濾材','前端上方的風扇與濾網向搬送空間供應過濾空氣。',[-260,250,-100]);
  for(const x of [-959,-623]) box(miniEnv,x,911,-391,25,1479,28,P.trim);
  plate(miniEnv,-794,1647,-114,377,600,105,22,P.shell,faceZ);
  for(const z of [-235,17]){
    cyl(miniEnv,-794,1702,z,93,10,P.edge);
    for(const r of [19,40,62,85]) ring(miniEnv,-794,1708,z,r-2,r+2,4,P.trim);
    for(const rz of [0,Math.PI/3,Math.PI*2/3]) box(miniEnv,-794,1712,z,167,5,4,P.trim,[0,rz,0]);
  }
  for(let k=0;k<21;k++) box(miniEnv,-794,1592,-356+k*24,332,7,5,P.alu);
  const efemSkin=part('covers','efem-enclosure','前端搬送潔淨外罩','EFEM enclosure and viewing window','烤漆鋼板、著色聚碳酸酯','濾網、側板與觀察窗圍成前端搬送微環境，正面保留晶圓盒開口。',[-425,40,-80]);
  const tint=m.mat(0x446976,.17,.23);
  tint.transparent=true; tint.opacity=.63; tint.depthWrite=false;
  plate(efemSkin,-982,882,-149,552,1426,18,12,P.shell,[0,halfPi,0],[[0,277,288,524]]);
  plate(efemSkin,-974,1159,-149,300,536,4,6,tint,[0,halfPi,0]);
  plate(efemSkin,-791,881,-425,379,1425,16,12,P.shell);
  plate(efemSkin,-791,885,113,377,1416,14,9,P.shell,undefined,[
    [9,155,337,256],[0,489,245,264]
  ]);
  plate(efemSkin,-791,1374,105,259,279,5,8,tint);
  for(const x of [-965,-619]) for(const y of [492,807,1269,1555]) cyl(efemSkin,x,y,122,4,4,P.trim,faceZ,6);
  // The load port docks outside the clean enclosure.
  for(const x of [-956,-608]) box(efemSkin,x,1040,125,10,274,11,P.seal);
  for(const y of [908,1172]) box(efemSkin,-782,y,125,345,10,11,P.seal);

  const rack=part('electronics','instrument-rack','電子儀器機架','Electronics rack','鋁擠型、烤漆鋼','右後方機櫃承載高壓電源、取樣板、控制器及配電區。',[270,0,-80]);
  const rackX=797;
  for(const x of [638,956]) for(const z of [-426,44]){
    box(rack,x,868,z,25,1376,28,P.trim);
    if(z>0) for(let i=0;i<22;i++) box(rack,x,276+i*55,z+15,7,8,2,P.edge);
  }
  for(const y of [191,474,793,1064,1294,1545]){
    plate(rack,rackX,y,-188,351,505,17,9,P.edge,faceZ);
    box(rack,rackX,y+9,66,346,11,6,P.alu);
  }
  box(rack,rackX,867,-439,332,1347,12,P.base);
  const rackSkins=part('covers','electronics-rack-skin','電子機櫃外板','Electronics rack panels','烤漆鈑金、導電墊圈','右外板、機櫃上蓋與可拆門提供機械防護。',[435,70,-40]);
  plate(rackSkins,974,867,-141,605,1360,20,12,P.shell,[0,halfPi,0]);
  plate(rackSkins,rackX,1560,-139,373,625,29,13,P.shell,faceZ);
  plate(rackSkins,rackX,872,155,347,1360,18,13,P.shell);
  pull(rackSkins,918,947,165,100);
  for(const y of [385,1246]) slots(rackSkins,rackX-14,y,165,200,12,9);
  legend(rackSkins,rackX-9,1443,165.5,125,32,'HIGH VOLTAGE','ISOLATE BEFORE SERVICE','hazard');
  box(rackSkins,635,872,107,15,1340,101,P.shell);
  box(rackSkins,rackX,201,111,346,21,95,P.edge);
  plate(rackSkins,rackX,873,-452,343,1363,16,11,P.shell,[0,Math.PI,0],[[108,584,107,114]]);
  for(const y of [380,1231]) for(let i=0;i<10;i++) box(rackSkins,rackX,y+i*10,-461,178,3.7,2,P.trim);
  for(const x of [648,947]) for(const y of [227,834,1517]) cyl(rackSkins,x,y,-462,4.3,5,P.trim,faceZ,6);
  const hv=part('electronics','hv-power-unit','電子槍高壓電源','Electron gun HV supply','鋁外殼、工程塑膠、絕緣灌封材料','隔離高壓輸出經屏蔽線送至電子槍，面板保留輸出指示與接頭。',[300,115,-50]);
  plate(hv,rackX,1415,-192,304,201,445,11,P.base);
  plate(hv,rackX,1415,37,308,193,13,8,P.trim);
  pull(hv,661,1416,44,98);pull(hv,933,1416,44,98);
  slots(hv,757,1361,45,114,9,9);
  legend(hv,735,1471,45,114,27,'HV SUPPLY','ELECTRON SOURCE');
  legend(hv,853,1469,45,75,24,'CAUTION','HIGH VOLTAGE','hazard');
  for(const x of [847,878]){
    cyl(hv,x,1405,46,14,9,P.black,faceZ);
    cyl(hv,x,1405,52,6,5,P.brass,faceZ);
  }
  cyl(hv,898,1359,46,4,4,P.green,faceZ);
  // Rear high voltage plug terminates at the cable outlet.
  for(const x of [730,842]) cyl(hv,x,1410,-411,19,38,P.seal,faceZ);
  const psu=part('electronics','lv-power-supply','低壓交換式電源','Low-voltage power supply','鋁、鐵氧體、銅繞線','供應量測板與數位控制器所需的低壓電源。',[295,-55,75]);
  plate(psu,rackX,326,-185,304,170,431,12,P.base);
  plate(psu,rackX,326,35,305,163,12,8,P.alu);
  boltsZ(psu,rackX,326,44,285,140);
  for(const x of [727,806]){
    cyl(psu,x,329,44,31,4,P.graphite,faceZ);
    for(const r of [9,19,28]) ring(psu,x,329,49,r-1,r+1.5,3,P.trim,faceZ);
  }
  for(let i=0;i<3;i++) box(psu,859+i*17,327,45,13,34,5,[P.red,P.black,P.gold][i]);
  const ctrl=part('electronics','control-computer','運動與整機控制器','Motion and system controller','鋁、FR-4、矽','機架式模組連接載台驅動、真空監測及安全互鎖 I/O。',[345,-10,40]);
  plate(ctrl,rackX,1190,-189,303,153,436,9,P.base);
  plate(ctrl,rackX,1190,35,306,145,14,7,P.trim);
  boltsZ(ctrl,rackX,1190,45,281,118);
  for(const x of [675,919]) pull(ctrl,x,1190,45,70);
  for(let i=0;i<4;i++){
    const x=732+i*40;
    box(ctrl,x,1180,45,31,25,6,P.steel);
    box(ctrl,x,1181,50,23,15,5,P.black);
    for(let n=0;n<5;n++) box(ctrl,x-7+n*3.5,1176,53,1.1,7,1,P.gold);
    box(ctrl,x-7,1198,46,5,3,2,P.green);
  }
  legend(ctrl,795,1236,44,126,27,'SYSTEM CONTROL','MOTION / VACUUM');

  // Open instrument card cages expose the signal chain in the service view.
  const cage=part('electronics','instrument-card-cage','量測卡匣與導軌','Acquisition card cage','鋁擠型、導電鈹銅簧片','開放式卡匣承接訊號採集板與線圈驅動板，板後方插入背板。',[235,10,0]);
  for(const y of [639,920]) {
    for(const x of [651,943]) box(cage,x,y,-155,13,15,418,P.trim);
    box(cage,rackX,y,-348,303,14,16,P.edge);
    box(cage,rackX,y,49,307,14,16,P.edge);
  }
  box(cage,799,915,58,104,20,2,P.trim);
  legend(cage,799,915,60,100,18,'SIGNAL ACQ','DATA RECEIVER');
  const fpgaBoard=part('electronics','digitizer-pcb','多通道資料接收板','Detector acquisition PCB','FR-4、銅、阻焊層','接收探測器端已數位化的資料，進行通道同步與緩衝後傳往控制器。',[275,76,155]);
  plate(fpgaBoard,rackX,934,-155,279,394,3.3,5,P.pcb,faceZ);
  for(const x of [668,925]) for(const z of [-339,29]){
    cyl(fpgaBoard,x,931,z,7,9,P.brass);
    cyl(fpgaBoard,x,937,z,4,4,P.steel,undefined,6);
  }
  // Routing paths are visible on the board surface and turn at 45 degrees.
  for(let n=0;n<9;n++){
    const x=722+n*5;
    line(fpgaBoard,[[x,936,8],[x,936,-50],[x+21,936,-71],[x+21,936,-95]],.85,P.gold);
    line(fpgaBoard,[[801+n*5,936,-135],[833+n*5,936,-167],[833+n*5,936,-226]],.7,P.copper);
  }
  function leadPackage(g,x,y,z,w,d,count) {
    box(g,x,y,z,w,8,d,P.black);
    cyl(g,x-w*.36,y+4.5,z+d*.32,1.4,1,P.trim,undefined,10);
    for(let k=0;k<count;k++) {
      const delta=(k-(count-1)/2)*(d/(count+1));
      for(const sign of [-1,1]) box(g,x+sign*(w/2+1.7),y-2,z+delta,4.3,1.6,1.4,P.alu);
    }
  }
  for(let channel=0;channel<4;channel++) {
    const x=697+channel*62;
    const receiver=part('electronics','receiver-channel-'+(channel+1),'高速資料接收器 '+(channel+1),'Serial receiver '+(channel+1),'矽、環氧樹脂、鍍錫引腳','將前端取樣後傳來的序列資料轉為平行資料供 FPGA 同步；位置與通道數為工程配置。',[230+channel*35,125,206]);
    leadPackage(receiver,x,943,-49,25,31,9);
    for(const zz of [-74,-82]) {
      box(receiver,x,940,zz,12,4,4,P.white);
      for(const s of [-1,1]) box(receiver,x+s*6.3,940,zz,2,4,4,P.alu);
    }
    const socket=part('electronics','receiver-coax-'+(channel+1),'擷取板同軸接頭 '+(channel+1),'Acquisition coax input '+(channel+1),'鍍鎳黃銅、PTFE','屏蔽線與接收板的端接點，含介電體及中心接點。',[265+channel*24,72,268]);
    box(socket,x,949,27,21,23,28,P.alu);
    cyl(socket,x,949,45,10,23,P.brass,faceZ,16);
    cyl(socket,x,949,58,7,3,P.white,faceZ,20);
    cyl(socket,x,949,61,2,5,P.brass,faceZ,12);
  }
  const fpga=part('electronics','fpga-package','同步與資料彙整 FPGA','Acquisition FPGA','矽、樹脂基板、鍍鎳散熱蓋','接收多角度探測通道的數位資料並與電子束掃描時序同步。',[350,156,130]);
  box(fpga,799,943,-140,58,9,55,P.black);
  plate(fpga,799,950,-140,42,40,4,3,P.alu,faceZ);
  const ram=part('electronics','digitizer-buffer','板載緩衝記憶體','Digitizer buffer memory','矽、環氧樹脂、鍍錫引腳','取樣訊號的板上緩衝區與資料匯流排終端。',[315,155,15]);
  for(const x of [729,863]) for(const z of [-204,-242]) leadPackage(ram,x,942,z,29,22,7);
  const backplane=part('electronics','rack-backplane','儀器訊號背板','Instrument backplane','FR-4、鍍金銅接點','卡邊插座連結模組電源、控制匯流排與時序訊號。',[245,20,-205]);
  box(backplane,rackX,810,-363,294,325,4.5,P.pcb);
  for(const y of [654,938]){
    box(backplane,rackX,y,-355,231,17,11,P.black);
    for(let i=0;i<22;i++) box(backplane,695+i*9.5,y,-348,2.5,9,2,P.gold);
  }
  const driver=part('electronics','scan-drive-board','磁透鏡與掃描驅動板','Lens and scan driver PCB','FR-4、銅、矽功率元件','寬頻線圈驅動與聚焦電流源使用分立功率晶體與散熱片。',[295,21,175]);
  plate(driver,rackX,653,-155,279,394,3.3,5,P.pcb,faceZ);
  for(const x of [703,872]){
    box(driver,x,661,-165,62,10,120,P.edge);
    for(let n=0;n<7;n++) box(driver,x-24+n*8,676,-165,3,24,119,P.alu);
    for(const z of [-70,0]) {
      cyl(driver,x,674,z,12,35,P.black);
      cyl(driver,x,693,z,11,3,P.alu);
      box(driver,x,695,z,10,1,1,P.edge);
    }
  }
  for(const x of [751,790,829]) {
    leadPackage(driver,x,662,-281,22,26,7);
    box(driver,x,665,20,30,19,24,P.aqua);
    cyl(driver,x,676,20,5,2.5,P.steel,undefined,8);
  }
  const powerDist=part('utilities','mains-distribution','配電與接地匯流排','Power distribution and ground bus','銅、絕緣工程塑膠','底部配電排分流至機櫃電源，獨立等電位匯流排連至機架。',[330,-90,-120]);
  box(powerDist,800,220,-309,278,44,75,P.base);
  for(let n=0;n<5;n++){
    box(powerDist,709+n*43,249,-302,31,34,48,P.white);
    box(powerDist,709+n*43,265,-285,15,15,9,P.edge);
  }
  box(powerDist,812,238,-386,204,10,17,P.copper);
  for(let n=0;n<7;n++) cyl(powerDist,732+n*25,247,-386,4.2,8,P.steel,undefined,6);

  const hvWire=part('utilities','hv-shielded-cable','電子槍屏蔽高壓線','Shielded gun HV cable','銅、聚合物絕緣、編織屏蔽層','高壓電源從機櫃背部沿機架配置，終端接到電子槍饋通。',[110,105,-200]);
  line(hvWire,[[730,1410,-427],[694,1446,-452],[625,1516,-453],[516,1530,-411],[479,1596,-405],[476,1834,-401],[435,1893,-367],[224,1912,-330],[121,1907,-249],[87,1895,-196]],12,P.black);
  for(const y of [1635,1730,1810]) {
    box(hvWire,477,y,-425,45,14,34,P.trim);
    cyl(hvWire,478,y,-399,15,12,P.edge);
  }
  const signals=part('utilities','coax-harness','探測器同軸線束','Detector signal harness','鍍銀銅、低雜訊介電層、編織屏蔽','由腔外訊號介面通往採集板的四路同軸線束，兩端設連接與應變消除。',[130,45,-96]);
  plate(signals,428,850,-322,44,22,26,3,P.edge);
  for(let i=0;i<4;i++){
    const x=697+i*62;
    line(signals,[[420+i*4,850,-320],[475+i*5,842,-350],[536+i*5,837,-334],[566+i*5,826,-161],[571+i*6,838,45],[603+i*7,875,96+i*5],[x-27,901,112+i*5],[x,940,83],[x,949,66]],3.8,[P.black,P.edge,P.base,P.black][i]);
    cyl(signals,x,949,69,9,19,P.trim,faceZ);
  }
  const coilWire=part('utilities','coil-power-harness','磁透鏡驅動線束','Lens drive harness','絞合銅、矽膠絕緣、屏蔽外套','連接驅動板與物鏡勵磁線圈的電流線束。',[94,-53,-105]);
  line(coilWire,[[751,674,36],[749,667,81],[683,634,109],[593,611,71],[551,620,-132],[536,686,-314],[472,719,-382],[321,804,-389],[195,992,-371],[159,1033,-309]],6,P.base);
  for(const side of [0,1]){
    const s=side*4;
    line(coilWire,[[159+s,1033,-309],[159+s,1033,-280],[155+s,1037,-252],[131+s,1052,-195],[119,1061+side*5,-158]],3.5,side?P.base:P.red);
  }
  vacuumFlange(coilWire,159,1033,-308,19,'z');
  for(const [y,r] of [[1715,86],[1552,79]]) {
    for(const s of [0,1]) {
      line(coilWire,[[r+20,y-112+s*5,-158],[r+28+s*4,y-123,-177],[149+s*4,y-140,-220],[185+s*5,y-159,-292],[220+s*5,y-184,-360],[249+s*8,1372,-397],[378+s*8,1325,-401],[513+s*8,1090,-397],[559+s*5,733,-390],[665+s*8,678,-370],[749+s*7,666,-342]],3.5,s?P.base:P.red);
    }
  }
  const accFeed=part('vacuum','chamber-bias-feedthrough','腔室偏壓與控制饋通','Chamber bias feedthroughs','不鏽鋼、金屬化氧化鋁','金屬與陶瓷密封接頭讓試片偏壓及電荷控制線穿過真空後壁。',[30,30,-105]);
  for(const [x,y] of [[263,940],[-86,1056],[226,976]]){
    ring(accFeed,x,y,-302,4.2,13,9,P.steel,faceZ);
    ring(accFeed,x,y,-304,2,6.2,28,P.white,faceZ);
  }
  const chargeCable=part('utilities','charge-bias-cable','電荷控制偏壓線','Charge control bias cable','屏蔽導線、絕緣護套','與腔外偏壓控制端相連；線路位置及接頭形式為工程推估。',[60,20,-150]);
  line(chargeCable,[[402,850,-330],[436,828,-373],[530,817,-393],[578,858,-398],[604,1034,-416],[671,1091,-412],[731,1093,-409]],4.2,P.blue);
  const bias=part('electronics','charge-bias-module','偏壓控制模組','Bias control module','鋁、矽功率元件、絕緣材料','提供可調偏壓來源以示意電荷控制功能，實際機型接法未公開。',[360,110,-120]);
  plate(bias,791,1097,-301,179,47,221,7,P.trim);
  cyl(bias,731,1094,-409,11,16,P.black,faceZ);
  const ion=part('vacuum','source-ion-pump','電子源離子幫浦','Source ion pump','不鏽鋼、永磁體、鈦陰極','獨立抽氣支路維持電子源區域的高真空，外部磁體安裝於泵體兩側。',[-130,90,-270]);
  line(ion,[[-174,1840,-124],[-207,1840,-161],[-237,1840,-196],[-256,1840,-240]],25,P.steel);
  cyl(ion,-257,1840,-278,43,82,P.alu,faceZ);
  vacuumFlange(ion,-257,1840,-245,56,'z');
  for(const x of [-307,-210]) plate(ion,x,1838,-292,104,153,29,8,P.blue,[0,halfPi,0]);
  box(ion,-258,1768,-295,114,15,90,P.edge);
  box(ion,-258,1911,-300,114,15,90,P.edge);
  box(ion,-207,1766,-279,112,12,43,P.trim);
  cyl(ion,-154,1772,-277,20,24,P.edge);
  line(ion,[[-258,1770,-302],[-258,1741,-326],[-267,1685,-383],[-310,1650,-410]],4,P.black);
  const cooling=part('utilities','coolant-manifold','冷卻水分歧管','Coolant distribution manifold','不鏽鋼、黃銅、絕緣軟管','供回水分歧管沿後壁引向受熱的功率模組及透鏡周邊。',[-30,-60,-235]);
  plate(cooling,437,240,-499,146,83,9,7,P.edge);
  for(const [k,x] of [384,423].entries()){
    cyl(cooling,x,846,-380,12,486,P.steel);
    for(const y of [649,770,903,1026]){
      cyl(cooling,x,y,-364,9,28,P.brass,faceZ,8);
      cyl(cooling,x,y,-347,6,10,k?P.blue:P.red,faceZ);
    }
    line(cooling,[[x,608,-380],[x,561,-401],[x+20,440,-406],[x+48,307,-408],[x+34,240,-453],[x+34,240,-504]],8,k?P.blue:P.graphite);
    cyl(cooling,x+34,240,-514,14,25,P.steel,faceZ,8);
    cyl(cooling,x+34,240,-529,11,10,P.brass,faceZ,8);
    cyl(cooling,x+34,240,-535,6,2,P.black,faceZ,16);
  }
  const pneu=part('utilities','pneumatic-regulator','氣源處理與調壓器','Pneumatic service assembly','鋁、聚合物、黃銅','調節供應隔振器與閥門的氣源，附過濾杯、壓力錶與分配管。',[-155,-72,115]);
  for(const x of [-471,-424]){
    box(pneu,x,397,233,40,42,42,P.alu);
    cyl(pneu,x,353,233,15,53,P.trim);
    cyl(pneu,x,319,233,9,15,P.brass);
    cyl(pneu,x,430,233,15,23,P.edge);
  }
  cyl(pneu,-443,397,264,21,12,P.edge,faceZ);
  cyl(pneu,-443,397,272,17,3,P.white,faceZ);
  bar(pneu,[-443,397,274],[-435,404,274],2,2,P.red);
  line(pneu,[[-405,396,228],[-384,398,207],[-368,367,198],[-344,335,203]],4,P.blue);
  line(pneu,[[-482,397,223],[-500,368,198],[-498,293,138],[-473,258,60],[-404,245,-101],[-335,307,-207]],4,P.blue);
  const cableTray=part('utilities','rear-cable-tray','後側配線槽與夾具','Rear wiring duct','烤漆鋼、聚醯胺','後側線槽提供分流與應變消除，將電源及訊號線固定在服務空間。',[110,-35,-230]);
  box(cableTray,538,901,-422,34,1173,26,P.base);
  for(let i=0;i<15;i++) box(cableTray,538,390+i*70,-407,41,8,15,P.trim);
  for(let i=0;i<3;i++) line(cableTray,[[727+i*13,262,-372],[617+i*7,300,-398],[544+i*4,364,-400],[539+i*4,779,-401],[539+i*4,1013,-398],[571+i*3,1120,-391],[634,1153+i*7,-389]],4,[P.black,P.blue,P.edge][i]);
  const navIO=part('electronics','navigation-io','導航光源與影像介面','Navigation light source and camera interface','鋁合金、LED、光纖、屏蔽銅線','光纖從輔助光源連到觀察窗的照明耦合器，獨立資料線把相機輸出送往機櫃。',[240,60,-155]);
  plate(navIO,692,1111,-344,75,57,114,5,P.alu);
  for(const x of [669,682,695,708]) box(navIO,x,1143,-346,4,9,95,P.trim);
  cyl(navIO,678,1111,-404,9,13,P.brass,faceZ);
  line(navIO,[[336,1159,-369],[383,1133,-399],[467,1123,-414],[574,1139,-423],[643,1133,-425],[678,1111,-408]],4.4,P.black);
  line(navIO,[[183,1001,-416],[209,974,-429],[368,962,-419],[493,997,-410],[560,1098,-418],[617,1171,-426],[708,1190,-411]],3.5,P.edge);
  cyl(navIO,708,1190,-409,9,12,P.alu,faceZ);
}
