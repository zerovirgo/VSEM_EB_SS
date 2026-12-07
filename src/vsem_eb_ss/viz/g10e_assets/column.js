/* Parametric, cutaway SEM column. All dimensions and placements are representative, in mm. */
var SEM_MODE_PARTS = {};

function buildColumn(m) {
  const T = m.T;
  const pi = Math.PI;
  const tau = pi * 2;
  const steel = m.mat(0xb8c4ca, .84, .27);
  const satin = m.mat(0x98a6ab, .73, .35);
  const alloy = m.mat(0x65727c, .78, .29);
  const dark = m.mat(0x333e48, .66, .31);
  const iron = m.mat(0x444950, .75, .35);
  const black = m.mat(0x17242b, .23, .45);
  const bolts = m.mat(0x53606a, .85, .23);
  const bright = m.mat(0xd6e0df, .82, .2);
  const copper = m.mat(0xb96e42, .73, .33);
  const gold = m.mat(0xd6a557, .8, .24);
  const ceramic = m.mat(0xe8dfc7, .11, .3);
  const flex = m.mat(0xc29554, .39, .35);
  const pcb = m.mat(0x1d665e, .25, .39);
  const solder = m.mat(0xd2d1c6, .77, .29);
  const coax = m.mat(0x384b51, .23, .47);
  const blue = m.mat(0x456e90, .29, .4);
  const red = m.mat(0xa04f43, .24, .45);
  const silicon = m.mat(0x3a435e, .62, .21);
  const quartz = m.mat(0x8ab4b3, .37, .2);

  function leaf(cat, id, zh, en, material, purpose, shift) {
    return m.part(cat, id, zh, en, material, purpose, shift);
  }
  function box(g, p, size, mat, rot) { m.box(g, p, size, mat, rot); }
  function cyl(g, p, rt, rb, h, mat, n = 32) { m.cyl(g, p, rt, rb, h, mat, undefined, n); }
  function plus(p, dir, k) { return p.map((x, i) => x + dir[i] * k); }
  function unit(a) { const l = Math.hypot(...a); return a.map(x => x / l); }
  function angleFromY(a) {
    const quaternion = new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), new T.Vector3(...unit(a)));
    const e = new T.Euler().setFromQuaternion(quaternion);
    return [e.x, e.y, e.z];
  }
  function rod(g, a, b, r, mat, n = 12, endRadius = r) {
    const d = b.map((x, i) => x - a[i]);
    m.cyl(g, plus(a, d, .5), endRadius, r, Math.hypot(...d), mat, angleFromY(d), n);
  }
  // A closed machined profile, with flat cut faces at each side of its viewing window.
  // Profiles run up the outer wall, then down the inner wall.
  function surface(points, begin = 0, sweep = tau, steps = 52) {
    const pos = [], norm = [], idx = [];
    const point = (r, y, a) => [r * Math.cos(a), y, r * Math.sin(a)];
    for (let j = 0; j < points.length; j++) {
      const [r0, y0] = points[j], [r1, y1] = points[(j + 1) % points.length];
      const dr = r1 - r0, dy = y1 - y0, dl = Math.hypot(dr, dy);
      if (!dl) continue;
      const start = pos.length / 3;
      for (let s = 0; s <= steps; s++) {
        const a = begin + sweep * s / steps;
        pos.push(...point(r0, y0, a), ...point(r1, y1, a));
        const n = [Math.cos(a) * dy / dl, -dr / dl, Math.sin(a) * dy / dl];
        norm.push(...n, ...n);
        if (s < steps) { const i = start + 2 * s; idx.push(i, i + 1, i + 3, i, i + 3, i + 2); }
      }
    }
    if (sweep < tau - .00001) {
      const tri = T.ShapeUtils.triangulateShape(points.map(p => new T.Vector2(...p)), []);
      for (const side of [0, 1]) {
        const a = begin + side * sweep, sign = side ? 1 : -1;
        const start = pos.length / 3;
        for (const [r, y] of points) {
          pos.push(...point(r, y, a));
          norm.push(-Math.sin(a) * sign, 0, Math.cos(a) * sign);
        }
        for (const [i, j, k] of tri) {
          const ab = [points[j][0] - points[i][0], points[j][1] - points[i][1]];
          const ac = [points[k][0] - points[i][0], points[k][1] - points[i][1]];
          const winding = ab[0] * ac[1] - ab[1] * ac[0];
          idx.push(start + i, start + (winding * sign > 0 ? j : k), start + (winding * sign > 0 ? k : j));
        }
      }
    }
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    g.setAttribute('normal', new T.Float32BufferAttribute(norm, 3));
    g.setIndex(idx);
    return g;
  }
  const openingStart = 1.65, openingArc = 4.32;
  const closureStart = openingStart + openingArc, closureArc = tau - openingArc;
  function profile(g, center, points, mat, begin = 0, sweep = tau, steps = 52, rot) {
    m.mesh(g, surface(points, begin, sweep, steps), mat, center, rot);
  }
  function annulus(g, p, ri, ro, h, mat, begin = 0, sweep = tau, n = 48, rot) {
    profile(g, p, [[ro, -h / 2], [ro, h / 2], [ri, h / 2], [ri, -h / 2]], mat, begin, sweep, n, rot);
  }
  function stud(g, x, y, z, r = 3.4) {
    cyl(g, [x,y,z], r * 1.27, r * 1.27, r * .35, bright, 12);
    cyl(g, [x,y + r * .58,z], r, r, r, bolts, 6);
    cyl(g, [x,y + r * 1.1,z], r * .44, r * .44, r * .07, black, 6);
  }
  function boltRing(g, p, radius, n, size, offset = .1) {
    for (let i = 0; i < n; i++) {
      const theta = offset + i * tau / n;
      stud(g, p[0] + Math.cos(theta) * radius, p[1], p[2] + Math.sin(theta) * radius, size);
    }
  }
  function flange(g, y, ro, ri, h, cuts = false) {
    const start = cuts === 'cover' ? closureStart : cuts ? openingStart : 0;
    const arc = cuts === 'cover' ? closureArc : cuts ? openingArc : tau;
    profile(g, [0,y,0], [[ro-3,-h/2],[ro,-h/2+2],[ro,h/2-2],[ro-3,h/2],[ri,h/2],[ri,-h/2]], steel, start, arc);
    annulus(g,[0,y-h/2-1.2,0],ri,ro-6,2.4,black,start,arc);
  }
  function wire(g, points, radius, material) { m.tube(g, points, radius, material); }

  // Wafer, chuck and nested positioning stack.
  const stageBase = leaf('stage','stage-base','載台基座','Stage casting','陽極處理鋁合金','承載疊層運動機構，將定位基準連接至隔振平台。',[0,-170,0]);
  box(stageBase,[0,731,0],[446,42,381],dark);
  box(stageBase,[0,756,0],[418,11,355],satin);
  for (const x of [-188,188]) for (const z of [-151,151]) stud(stageBase,x,763,z,6);
  const xGuide = leaf('stage','x-rails','X 軸直線導軌','X linear guides','淬硬鋼、滾動軸承','成對滑軌約束橫向平移。',[-210,-37,0]);
  for (const z of [-114,114]) {
    box(xGuide,[0,772,z],[437,14,26],alloy);
    box(xGuide,[0,784,z],[432,11,15],bright);
    for (const x of [-137,137]) {
      box(xGuide,[x,791,z],[69,17,40],dark);
      for (const s of [-1,1]) box(xGuide,[x+s*34,791,z],[5,18,38],blue);
    }
  }
  const xDrive = leaf('stage','x-motor','X 軸驅動與讀頭','X drive and readhead','鋁、銅、玻璃尺','線性致動器與光學尺讀頭定位晶圓。',[-240,0,30]);
  rod(xDrive,[-205,775,0],[168,775,0],8,steel);
  rod(xDrive,[-245,775,0],[-201,775,0],23,dark,20);
  box(xDrive,[0,778,161],[399,8,8],gold);
  box(xDrive,[64,783,158],[32,19,20],black);
  const yGuide = leaf('stage','y-rails','Y 軸滑台與編碼器','Y stage and encoder','陽極處理鋁、工具鋼','與 X 軸正交的晶圓面內運動，檢視器的垂直方向為高度。',[0,-38,182]);
  box(yGuide,[0,807,0],[372,19,321],alloy);
  for (const x of [-119,119]) {
    box(yGuide,[x,823,0],[22,13,310],steel);
    for (const z of [-95,95]) box(yGuide,[x,837,z],[38,20,58],dark);
  }
  rod(yGuide,[0,829,-165],[0,829,131],7,steel);
  box(yGuide,[0,829,-161],[45,37,48],black);
  const zLift = leaf('stage','z-lift','Z 軸升降台','Z focus stage','鋁合金、鋼、氧化鋁','升降平台設定試片與物鏡的工作距離。',[0,-90,52]);
  box(zLift,[0,852,0],[321,17,287],satin);
  for (const x of [-100,100]) for (const z of [-85,85]) {
    cyl(zLift,[x,875,z],16,20,35,alloy);
    cyl(zLift,[x,900,z],10,10,25,bright);
    cyl(zLift,[x,907,z],16,16,8,dark);
  }
  const turn = leaf('stage','theta-bearing','θ 軸與旋轉軸承','Theta rotation bearing','不鏽鋼、鋁合金','支承旋轉台以調整晶粒方向。',[54,-45,70]);
  profile(turn,[0,925,0],[[150,-14],[159,-7],[159,4],[147,9],[147,16],[77,16],[77,-14]],dark);
  annulus(turn,[0,935,0],131,154,5,bright);
  boltRing(turn,[0,935,0],141,12,3.6);
  const chuck = leaf('stage','chuck','晶圓靜電吸盤','Electrostatic chuck','氮化鋁陶瓷、金屬基座','絕緣吸盤托住晶圓，內埋電極用於夾持。',[0,-20,-120]);
  profile(chuck,[0,965,0],[[122,-24],[142,-18],[142,-8],[154,-5],[154,1],[145,4],[145,21],[145,25],[4,25],[4,-24]],satin);
  cyl(chuck,[0,994.55625,0],148,148,10.1125,ceramic,72);
  for (const z of [-75,75]) box(chuck,[0,947,z],[20,7,22],ceramic);
  const chuckPins = leaf('stage','lift-pins','晶圓升降頂針','Wafer lift pins','藍寶石、氧化鋁','三支頂針在晶圓交接時同步升降。',[0,38,87]);
  for (let i = 0; i < 3; i++) {
    const a = i * tau / 3 + .35, x = Math.cos(a)*83, z = Math.sin(a)*83;
    cyl(chuckPins,[x,973,z],2.4,2.4,51.8,ceramic,12);
    cyl(chuckPins,[x,945,z],6,6,8,alloy,12);
  }
  const sample = leaf('stage','coupon-holder','校正試片座','Calibration coupon carrier','鋁合金、銅、矽','側置基準試片用於重訪定位及訊號對準。',[-170,34,65]);
  box(sample,[-151,943,46],[102,12,55],alloy);
  cyl(sample,[-173,953,46],24,24,11,steel);
  box(sample,[-173,960,46],[21,2.5,19],silicon);
  for (const x of [-187,-159]) stud(sample,x,960,46,2.4);
  const wafer = leaf('stage','wafer','300 mm 矽晶圓','Silicon wafer','單晶矽、圖案化薄膜','直徑 300 mm、厚 0.775 mm 的示例晶圓，含名義深 1 mm 的 V 形定位缺口。表面色彩示意薄膜反射，晶粒與切割道為可視化圖樣。',[0,95,165]);
  function waferTexture() {
    if (typeof document === 'undefined' || !document.createElement) return null;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1024;
    const c = canvas.getContext('2d');
    if (!c) return null;
    const grad = c.createLinearGradient(80,900,900,135);
    for (const [f,color] of [[0,'#245267'],[.18,'#368f99'],[.38,'#406781'],[.55,'#665b86'],[.71,'#917793'],[.86,'#859e9d'],[1,'#477280']]) grad.addColorStop(f,color);
    c.fillStyle=grad; c.fillRect(0,0,1024,1024);
    const dx=56,dy=43;
    for(let j=0;j<25;j++) for(let i=0;i<20;i++){
      const x=i*dx-20,y=j*dy-16;
      c.fillStyle='rgba(20,26,47,'+(((i*3+j*7)%8)/72)+')'; c.fillRect(x,y,dx,dy);
      c.strokeStyle='rgba(174,208,211,.65)'; c.lineWidth=1.6; c.strokeRect(x+.8,y+.8,dx-1.6,dy-1.6);
      c.strokeStyle='rgba(21,46,59,.72)'; c.lineWidth=.9; c.strokeRect(x+2.7,y+2.7,dx-5.4,dy-5.4);
      c.fillStyle='rgba(197,197,176,.19)'; c.fillRect(x+6,y+5,15,25); c.fillRect(x+25,y+29,23,7);
      c.fillStyle='rgba(36,54,82,.36)'; for(let k=0;k<4;k++) c.fillRect(x+26+k*5,y+6,2,19);
      c.strokeStyle='rgba(196,194,167,.47)'; c.lineWidth=.7;
      c.beginPath(); c.moveTo(x+4,y+35);c.lineTo(x+20,y+35);c.lineTo(x+24,y+24); c.lineTo(x+49,y+24); c.stroke();
    }
    const tex=new T.CanvasTexture(canvas);
    if ('colorSpace' in tex && T.SRGBColorSpace) tex.colorSpace=T.SRGBColorSpace;
    else if ('encoding' in tex && T.sRGBEncoding) tex.encoding=T.sRGBEncoding;
    tex.anisotropy=4;
    return tex;
  }
  const waferMat = new T.MeshStandardMaterial({color:0xffffff, metalness:.46, roughness:.29});
  const texture=waferTexture();
  if (texture) waferMat.map=texture; else waferMat.color.setHex(0x647b9c);
  const perimeter=[];
  for(let i=0;i<180;i++) {
    const a=i*tau/180;
    if (i===45) {
      const lip=Math.sqrt(150*150-1);
      perimeter.push([1,lip],[0,149],[-1,lip]);
    } else perimeter.push([150*Math.cos(a),150*Math.sin(a)]);
  }
  const diePos=[0,0,0], dieNorm=[0,1,0], uvs=[.5,.5], dieIndex=[];
  perimeter.forEach(([x,z],i)=>{
    diePos.push(x,0,z); dieNorm.push(0,1,0); uvs.push((x+150)/300,(z+150)/300);
    dieIndex.push(0,(i+1)%perimeter.length+1,i+1);
  });
  const face = new T.BufferGeometry();
  face.setAttribute('position',new T.Float32BufferAttribute(diePos,3));
  face.setAttribute('normal',new T.Float32BufferAttribute(dieNorm,3));
  face.setAttribute('uv',new T.Float32BufferAttribute(uvs,2)); face.setIndex(dieIndex);
  m.mesh(wafer,face,waferMat,[0,1000.3875,0]);
  const rim=[];
  for(let i=0;i<perimeter.length;i++){
    const [x,z]=perimeter[i], [nx,nz]=perimeter[(i+1)%perimeter.length];
    rim.push(0,0,0, x,0,z, nx,0,nz);
    rim.push(x,0,z, x,.775,z, nx,.775,nz, x,0,z, nx,.775,nz, nx,0,nz);
  }
  const substrate=new T.BufferGeometry();
  substrate.setAttribute('position',new T.Float32BufferAttribute(rim,3));
  substrate.computeVertexNormals();
  m.mesh(wafer,substrate,silicon,[0,999.6125,0]);

  // Column top, insulator stack, cold cathode, electrodes and extraction supply.
  const gunShell = leaf('gun','gun-shell','電子槍真空殼體','Gun vacuum housing','不鏽鋼、無氧銅墊片','剖開的槍室外殼顯示冷陰極及抽取電極的位置。',[0,155,-105]);
  const gunFront=leaf('covers','gun-shell-section','槍室剖切區段','Gun housing cutaway sector','不鏽鋼','補回為展示槍室內部而剖去的殼體與法蘭區段。',[137,90,160]);
  const gunProfile=[[69,-77],[77,-68],[77,-49],[86,-43],[86,53],[80,60],[80,74],[70,79],[62,79],[62,-77]];
  profile(gunShell,[0,1910,0],gunProfile,satin,openingStart,openingArc);
  profile(gunFront,[0,1910,0],gunProfile,satin,closureStart,closureArc,26);
  flange(gunShell,1840,94,48,12,true); flange(gunShell,1989,99,51,15,true);
  flange(gunFront,1840,94,48,12,'cover'); flange(gunFront,1989,99,51,15,'cover');
  const gunCap = leaf('gun','gun-cap','槍頂高壓饋通','Gun HV feedthrough','氧化鋁、不鏽鋼、銅','陶瓷壓封隔離槍頂導體與真空法蘭。',[0,233,0]);
  flange(gunCap,2002,94,28,11); boltRing(gunCap,[0,2007.5,0],79,10,4.3);
  cyl(gunCap,[0,2018,0],48,53,21,ceramic);
  cyl(gunCap,[0,2035,0],29,35,16,dark);
  cyl(gunCap,[0,2045,0],22,22,7,gold);
  const gunHV = leaf('gun','gun-hv','電子槍高壓引線','Gun high-voltage lead','屏蔽銅纜、絕緣護套','槍頂線束通往屏蔽電源端。',[80,155,-126]);
  wire(gunHV,[[0,2049,0],[0,2071,-8],[23,2083,-44],[58,2080,-129],[85,2022,-173],[87,1895,-196]],9.5,coax);
  for(let i=0;i<4;i++) cyl(gunHV,[0,2049+i*3.6,0],14-i*.7,14-i*.7,2.3,black);
  const ins = leaf('gun','gun-insulator','高壓陶瓷絕緣柱','Gun ceramic insulator','金屬化氧化鋁陶瓷','疊紋增長絕緣表面的爬電距離。',[0,111,92]);
  annulus(ins,[0,1948,0],13,29,60,ceramic);
  for(let i=0;i<6;i++) profile(ins,[0,1923+i*10,0],[[28,-3],[39,-1],[41,1],[38,3],[28,4],[21,4],[21,-3]],ceramic);
  const tip = leaf('gun','cfe-tip','冷場發射鎢尖端','Cold field emitter','單晶鎢、鉬','以高局部電場從鎢尖端抽取電子。尖端剖面為了辨識已放大。',[0,115,150]);
  cyl(tip,[0,1928,0],8,7,30,alloy);
  for(const x of [-6,6]) rod(tip,[x,1947,0],[x*.65,1916,0],1.5,bright,10);
  cyl(tip,[0,1907,0],4.8,.28,18,bright,20);
  const extractor = leaf('gun','extractor','抽取電極','Extraction electrode','拋光鉬','帶中心孔的電極建立尖端發射所需電場。',[0,44,122]);
  profile(extractor,[0,1888,0],[[35,-6],[35,-2],[15,7],[4.5,7],[4.5,3],[29,-6]],gold,openingStart,openingArc);
  const anode = leaf('gun','gun-anode','加速陽極','Acceleration anode','鉬、不鏽鋼','中心孔引導初始電子束進入鏡筒。',[0,23,135]);
  profile(anode,[0,1862,0],[[35,-10],[36,-3],[21,8],[8,9],[5,7],[5,-10]],bright,openingStart,openingArc);
  const port = leaf('gun','gun-pump-port','槍室真空支管','Gun pumping port','不鏽鋼、銅密封件','獨立的抽氣支路連接電子槍室與高真空泵。',[-125,54,-35]);
  rod(port,[-57,1948,-24],[-137,1948,-54],21,steel,28);
  rod(port,[-113,1948,-44],[-123,1948,-48],32,bright,30);
  wire(port,[[-138,1948,-54],[-162,1943,-75],[-174,1913,-108],[-174,1840,-124]],15,alloy);

  // Magnetic lenses and beam steering. Front-right quadrant of yokes is removed.
  const backbone=leaf('optics','column-barrel','分段鏡筒與法蘭','Column barrel and flanges','不鏽鋼、鋁合金、真空密封件','連接槍室、聚光鏡及物鏡的分段筒體，窗口保留內部觀察面。',[0,44,-142]);
  const barrelFront=leaf('covers','barrel-shell-section','鏡筒剖切區段','Column barrel cutaway sector','不鏽鋼、鋁合金、真空密封件','補回分段鏡筒外壁及法蘭的前側剖切區段。',[145,38,181]);
  for(const [y,h,r] of [[1812,42,67],[1629,46,65],[1485,47,59],[1383,54,62],[1261,49,70]]) {
    const section=[[r,-h/2],[r+3,-h/2+4],[r+3,h/2-4],[r,h/2],[r-8,h/2],[r-8,-h/2]];
    profile(backbone,[0,y,0],section,alloy,openingStart,openingArc);
    profile(barrelFront,[0,y,0],section,alloy,closureStart,closureArc,26);
  }
  for(const [y,r] of [[1830,89],[1780,97],[1655,99],[1599,89],[1513,91],[1447,88],[1345,91],[1290,94],[1229,101]]) {
    flange(backbone,y,r,28,10,true);
    flange(barrelFront,y,r,28,10,'cover');
    const n=8;
    for(let i=0;i<n;i++){const a=openingStart+.13+i*(openingArc-.26)/(n-1); stud(backbone,Math.cos(a)*(r-9),y+5,Math.sin(a)*(r-9),3.4);}
    for(let i=0;i<3;i++){const a=closureStart+.24+i*(closureArc-.48)/2; stud(barrelFront,Math.cos(a)*(r-9),y+5,Math.sin(a)*(r-9),3.4);}
  }
  const bore=leaf('optics','beam-tube','鏡筒內襯與束孔','Beam liner','不鏽鋼、鉬','可見剖面的接地內管界定電子束通道。',[37,17,74]);
  profile(bore,[0,1574,0],[[20,-263],[20,263],[13,263],[13,-263]],satin,openingStart,openingArc,32);
  profile(bore,[0,1204,0],[[17,-108],[17,108],[11,108],[11,-108]],satin,openingStart,openingArc,32);
  annulus(barrelFront,[0,1574,0],13,20,526,satin,closureStart,closureArc,20);
  annulus(barrelFront,[0,1204,0],11,17,216,satin,closureStart,closureArc,20);
  const mount=leaf('optics','column-mount','鏡筒定位座與支撐肋','Column mounting saddle','不鏽鋼、鋁合金','背面的定位座將鏡筒固定在試片腔的上緣，前方保留剖視空間。',[0,65,-105]);
  annulus(mount,[0,1284,0],71,116,13,satin,pi-.28,pi+.59,48);
  for(const side of [-1,1]){
    const x=side*72;
    box(mount,[x,1281,-153],[30,10,216],steel);
    box(mount,[x,1269,-268],[62,56,13],alloy);
    rod(mount,[x,1248,-259],[x,1276,-134],6,satin,12);
    for(const z of [-236,-212]) stud(mount,x,1287,z,4.5);
  }
  function lens(id,zh,en,y,h,r) {
    const yoke=leaf('optics',id+'-yoke',zh+'磁軛',en+' yoke','高導磁軟鐵','閉合磁通並將磁場集中在鏡筒內的極靴間隙。',[-91,22,-60]);
    const lensFront=leaf('covers',id+'-section',zh+'磁軛剖切區段',en+' cutaway sector','高導磁軟鐵、不鏽鋼','補回磁軛前側後，繞組被包覆於磁路內。',[115,38,152]);
    const section=[[r-9,-h/2],[r,-h/2+7],[r,h/2-7],[r-8,h/2],[24,h/2],[24,h/2-9],[r-13,h/2-9],[r-13,-h/2+10],[25,-h/2+10],[25,-h/2]];
    profile(yoke,[0,y,0],section,iron,openingStart,openingArc,52);
    profile(lensFront,[0,y,0],section,iron,closureStart,closureArc,26);
    annulus(yoke,[0,y+h/2-12,0],r-13,r+1,5,satin,openingStart,openingArc);
    annulus(lensFront,[0,y+h/2-12,0],r-13,r+1,5,satin,closureStart,closureArc,26);
    const winding=leaf('optics',id+'-coil',zh+'勵磁線圈',en+' winding','漆包銅線、絕緣骨架','同軸線圈建立可調聚焦磁場，外露繞組為剖切示意。',[87,30,59]);
    annulus(winding,[0,y,0],26,r-15,h-28,copper,0,tau,48);
    const turns=Math.floor((h-23)/5);
    for(let i=0;i<turns;i++) {
      const cy=y-(turns-1)*2.5+i*5;
      profile(winding,[0,cy,0],[[r-15,-2],[r-11,.1],[r-12,1.7],[r-15,2.1]],i%5===0?gold:copper,0,tau,44);
    }
    for(const s of [-1,1]) annulus(winding,[0,y+s*(h/2-12),0],24,r-10,4,ceramic);
    const pole=leaf('optics',id+'-pole',zh+'極靴',en+' pole pieces','軟磁合金','兩端極靴之間的狹窄磁隙產生軸向透鏡場。',[12,9,112]);
    for(const sign of [-1,1]) {
      const a=sign===1?[[37,7],[37,h/2],[13,h/2],[13,4],[25,4]]:[[25,-4],[13,-4],[13,-h/2],[37,-h/2],[37,-7]];
      profile(pole,[0,y,0],a,bright,openingStart,openingArc,38);
    }
    const leads=leaf('optics',id+'-leads',zh+'勵磁導線',en+' leads','銅導體、聚合物護套','成對線束將勵磁繞組連接至穩流驅動端。',[84,3,-52]);
    for(const [i,s] of [[0,-1],[1,1]]) {
      wire(leads,[[r-14,y+s*8,-9],[r+12,y+s*7,-27],[r+25,y-13+i*9,-78],[r+23,y-53+i*7,-123],[r+20,y-112+i*5,-158]],3.6,i?coax:red);
    }
  }
  lens('condenser-1','第一聚光鏡','Condenser 1',1715,118,86);
  lens('condenser-2','第二聚光鏡','Condenser 2',1552,74,79);
  const aperture=leaf('optics','aperture-wheel','可交換限束孔盤','Selectable aperture strip','鉬、鈹銅、鋁','具有不同孔徑的鉬片沿橫桿移入束軸。',[152,65,21]);
  box(aperture,[50,1478,-3],[124,4,19],gold);
  for(const x of [0,19,41]) { cyl(aperture,[x,1480.2,-3],5,5,.5,alloy,20);cyl(aperture,[x,1480.6,-3],1.3+x/39,1.3+x/39,.5,black,14); }
  rod(aperture,[84,1478,-3],[155,1478,-3],6.5,steel);
  rod(aperture,[112,1478,-3],[124,1478,-3],18,bright,24);
  rod(aperture,[148,1478,-3],[171,1478,-3],13,dark,16);
  const scanIds=[];
  for(const [i,name,a] of [[0,'X',0],[1,'Y',pi/2]]) {
    const id='scan-'+name.toLowerCase();
    scanIds.push(id);
    const g=leaf('optics',id,name+' 掃描偏轉線圈',name+' scan deflector','漆包銅線、陶瓷骨架','對向鞍形繞組讓電子束沿'+name+' 方向掃描。',i?[0,20,123]:[121,20,0]);
    const y=1403+i*6, r=40+i*7;
    for(const ss of [0,pi]) for(let k=0;k<4;k++) {
      const arc=.48+k*.035, rr=r+k*.95, half=24+k*1.3, b=ss+a;
      const points=[];
      for(let j=0;j<=6;j++){const f=b-arc+2*arc*j/6;points.push([rr*Math.cos(f),y-half,rr*Math.sin(f)]);}
      for(let j=6;j>=0;j--){const f=b-arc+2*arc*j/6;points.push([rr*Math.cos(f),y+half,rr*Math.sin(f)]);}
      points.push(points[0]);
      for(let j=1;j<points.length;j++) rod(g,points[j-1],points[j],1.8,copper,6);
    }
  }
  const stig=leaf('optics','stigmator','八極像散校正器','Octopole stigmator','軟磁合金、漆包銅線','八極元件調整束斑的橢圓像散。',[-84,20,104]);
  annulus(stig,[0,1320,0],42,63,33,dark,openingStart,openingArc);
  for(let i=0;i<8;i++){
    const a=i*pi/4; const dir=[Math.cos(a),0,Math.sin(a)];
    const center=[0,1320,0];
    rod(stig,plus(center,dir,19),plus(center,dir,46),4.5,bright,10);
    rod(stig,plus(center,dir,32),plus(center,dir,51),8,copper,12);
  }
  lens('objective','物鏡','Objective',1173,107,99);
  const nose=leaf('optics','objective-nose','物鏡下極靴','Objective pole nose','軟磁合金、不鏽鋼','錐形極靴朝向試片，留下二次及背向散射電子的收集空間。',[0,-24,-91]);
  const noseShape=[[29,-32],[35,-23],[43,-18],[69,13],[77,19],[77,28],[26,28],[10,-32]];
  profile(nose,[0,1095,0],noseShape,steel,openingStart,openingArc);
  profile(barrelFront,[0,1095,0],noseShape,steel,closureStart,closureArc,26);
  annulus(nose,[0,1109,0],42,71,4,alloy,openingStart,openingArc);
  annulus(barrelFront,[0,1109,0],42,71,4,alloy,closureStart,closureArc,26);

  // Through-the-lens (In-Lens / TTL) axial SE1 detector and electrostatic immersion booster (G10e).
  const inlensBooster=leaf('optics','inlens-booster','鏡筒浸沒加速內管','Electrostatic immersion booster','拋光鈦合金、金屬化氧化鋁','同軸高壓加速與減速內管，將試片逸出的軸向低能二次電子牽引回物鏡上方。',[48,26,95]);
  annulus(inlensBooster,[0,1252,0],17.6,22.2,40,gold,openingStart,openingArc,36);
  for(const s of [-1,1]) annulus(inlensBooster,[0,1252+s*21.5,0],17.4,25.5,3.2,ceramic,openingStart,openingArc,32);
  const inlensDet=leaf('detectors','inlens-detector','鏡筒內環形二次電子探測器','In-lens annular Top-SE detector','YAG 閃爍體、微通道板、鍍金環','位於物鏡上方軸向束道外圍，高效率收集經磁場與浸沒場導引向上的高解析 SE1 訊號。',[92,42,88]);
  annulus(inlensDet,[0,1258,0],24,47,9,quartz,openingStart,openingArc,40);
  annulus(inlensDet,[0,1252.5,0],23.5,45,1.8,gold,openingStart,openingArc,40);
  annulus(inlensDet,[0,1264,0],25,50,3.5,alloy,openingStart,openingArc,40);
  const inlensLead=leaf('detectors','inlens-lead','鏡筒內探測同軸訊號線','In-lens readout coax','鍍銀銅同軸線、低放氣絕緣層','將鏡筒內環形探測器訊號引出鏡筒法蘭並接往同步數位化鏈。',[136,48,-46]);
  wire(inlensLead,[[0,1259,-49],[48,1256,-76],[118,1235,-106],[215,1196,-94],[318,1156,-56],[362,1148,-44],[418,1166,-56]],1.85,blue);

  // Representative segmented BSE head. Junctions face down towards the sample.
  const carrier=leaf('detectors','bse-carrier','背向散射探頭陶瓷座','BSE ceramic carrier','金屬化氧化鋁','環形基板中央通孔讓入射束穿過，下表面支承四個獨立的偵測區。',[0,39,-59]);
  annulus(carrier,[0,1072,0],31,69,5,ceramic);
  annulus(carrier,[0,1074.8,0],62,72,3.4,alloy);
  for(const x of [-71,71]) {
    box(carrier,[x,1074,0],[15,5,20],alloy);
    stud(carrier,x,1077,0,2.4);
  }
  const bseIds=['bse-carrier'];
  const readoutIds=[];
  for(let i=0;i<4;i++){
    const tag=['A','B','C','D'][i], theta=i*pi/2+pi/4, start=i*pi/2+.026;
    const x=Math.cos(theta), z=Math.sin(theta);
    const id='bse-si-'+tag.toLowerCase();
    const diode=leaf('detectors',id,'矽 PIN 扇區 '+tag,'Silicon PIN sector '+tag,'高電阻矽、表面鈍化層','扇形接面迎向晶圓，將此方位入射的背向散射電子轉成電荷。',[x*105,-36,z*105]);
    annulus(diode,[0,1067.4,0],33,64,3.3,silicon,start,pi/2-.052,20);
    const contactId='bse-contact-'+tag.toLowerCase();
    const contacts=leaf('detectors',contactId,'扇區 '+tag+' 接點與護環','Sector '+tag+' guard and contact','金屬化矽、金、氧化矽','窄護環與外側金屬焊墊形成該分段的獨立讀出端。',[x*89,-17,z*89]);
    annulus(contacts,[0,1065.52,0],33.2,34.1,.25,gold,start+.004,pi/2-.06,18);
    annulus(contacts,[0,1065.52,0],62,63.75,.25,gold,start+.004,pi/2-.06,18);
    annulus(contacts,[0,1065.3,0],56,62,.35,gold,theta-.067,.134,5);
    const wireId='bse-bond-'+tag.toLowerCase();
    const bond=leaf('detectors',wireId,'扇區 '+tag+' 鍵合線','Sector '+tag+' bond wire','金線、鍍金銅','從感測器周邊焊墊跨接至陶瓷座上的導體。線徑已放大以供檢視。',[x*102,-12,z*102]);
    wire(bond,[[x*59,1065,z*59],[x*65,1062,z*65],[x*68,1065,z*68],[x*69,1070,z*69]],.48,gold);
    cyl(bond,[x*69,1070,z*69],2.25,2.25,1,gold,12);
    bseIds.push(id,contactId,wireId);
    const leadId='bse-lead-'+tag.toLowerCase();
    const signal=leaf('detectors',leadId,'扇區 '+tag+' 屏蔽訊號線','Sector '+tag+' signal lead','銅、聚醯亞胺、低放氣絕緣層','各分段保持獨立通道，經真空饋通後接入對應的跨阻放大器。',[73,13,-40-i*9]);
    wire(signal,[[x*69,1071,z*69],[x*80,1077,z*79],[x*82+17,1081,-88+i*3],[122,1091+i*4,-100+i*2],[230,1100+i*5,-92+i*5],[324,1094+i*13,-69],[368,1094+i*13,-62]],1.65,i%2?coax:blue);
    bseIds.push(leadId);
  }
  const satelliteIds=[];
  for(const [i,s] of [[0,-1],[1,1]]) {
    const suffix=s===1?'front':'rear', title=s===1?'前':'後', faceName=s===1?'Front':'Rear';
    const sideId='bse-'+suffix;
    const side=leaf('detectors',sideId,title+'向低角 BSE 晶片',faceName+' low-angle BSE diode','高電阻矽、陶瓷、鈦','側向偵測晶片提供另一個收集角度，晶片面法線指向照射區。',[0,12,s*135]);
    const pos=[0,1034,s*103], d=unit([0,.3,s]), rot=angleFromY(d);
    profile(side,pos,[[16,0],[16,2],[3,2],[3,0]],silicon,0,tau,32,rot);
    profile(side,plus(pos,d,5),[[21,-2],[21,2],[15,2],[15,-2]],ceramic,0,tau,32,rot);
    rod(side,plus(pos,d,8),plus(pos,d,16),20,alloy,28);
    box(side,[0,1046,s*137],[46,8,51],alloy,[s*-.28,0,0]);
    const sideWireId=sideId+'-coax';
    const sideWire=leaf('detectors',sideWireId,title+'向晶片同軸線',faceName+' diode coax','鍍銀銅、氟聚合物','屏蔽導線保留對側晶片的獨立角度訊號。',[28,14,s*98]);
    wire(sideWire,[[0,1040,s*123],[11,1048,s*143],[75,1069,s*148],[193,1086,s*112],[316,1111+i*15,-12],[366,1112+i*15,-23]],2.1,coax);
    satelliteIds.push(sideId,sideWireId);
  }

  const feed=leaf('detectors','det-feedthrough','探測器多路真空饋通','Detector signal feedthrough','不鏽鋼、氧化鋁、鍍金導體','陶瓷對金屬密封接頭將探測訊號引出試片腔。',[159,66,-55]);
  box(feed,[376,1120,-52],[32,94,83],alloy);
  for(const y of [1081,1159]) for(const z of [-84,-20]) {
    rod(feed,[392,y,z],[398,y,z],4.4,bright,6);
  }
  for(let i=0;i<6;i++){
    const y=i<4?1094+i*13:1112+(i-4)*15, z=i<4?-62:-23;
    rod(feed,[358,y,z],[402,y,z],5.6,ceramic,16);
    rod(feed,[353,y,z],[408,y,z],2,gold,12);
  }
  rod(feed,[357,1139,-37],[402,1139,-37],5.6,ceramic,16);
  rod(feed,[352,1139,-37],[408,1139,-37],2,gold,12);
  const board=leaf('detectors','bse-preamp-pcb','BSE 前置放大板','BSE preamplifier PCB','多層 FR-4、銅、阻焊層','四個主通道與兩個側收集通道位於真空邊界外側。各通道先將微弱電流轉成電壓。',[181,36,-15]);
  box(board,[421,1121,-65],[3.2,106,115],pcb);
  for(const y of [1074,1168]) for(const z of [-115,-15]) {
    rod(board,[390,y,z],[419,y,z],3.3,gold,6);
    rod(board,[423,y,z],[425.2,y,z],3.5,bright,8);
  }
  const channelTags=['A','B','C','D','前','後'];
  for(let i=0;i<6;i++){
    const name=channelTags[i], short=['a','b','c','d','front','rear'][i];
    const band=i<3?0:1, row=i%3, y=1092+row*28,z=-90+band*51;
    const ampId='bse-tia-'+short;
    const amp=leaf('detectors',ampId,'BSE '+name+' 通道跨阻放大器','BSE '+short.toUpperCase()+' transimpedance amplifier','矽積體電路、環氧封裝、鍍錫引腳','本通道運算放大器將感測器電流轉換成電壓，輸出送往量測鏈。',[187+band*20,20+row*10,13+band*15]);
    box(amp,[425.6,y,z],[4.6,10,7],black);
    for(let j=0;j<4;j++) for(const s of [-1,1]) box(amp,[424.6,y-3.4+j*2.25,z+s*4.7],[1.4,1,3.8],solder);
    box(amp,[428,y-3,z-1.7],[.25,1.8,1.5],alloy);
    function smd(id,zh,en,yy,zz,color,material,purpose) {
      const g=leaf('detectors',id,'BSE '+name+' '+zh,'BSE '+short.toUpperCase()+' '+en,material,purpose+'元件外形已放大，以利檢視。',[183,22+row*13,42+band*19]);
      box(g,[424.1,yy,zz],[2.05,3.9,2.5],color);
      for(const k of [-1,1]) box(g,[424,yy+k*2,zz],[2.2,1.1,2.6],solder);
      readoutIds.push(id);
    }
    smd('bse-rf-'+short,'回授電阻','feedback resistor',y+6.2,z+8.2,black,'金屬電阻薄膜、氧化鋁基板、鍍錫端電極','回授電阻決定低頻跨阻增益，也就是探測器輸入電流與輸出電壓之間的轉換比例。');
    smd('bse-cf-'+short,'回授電容','feedback capacitor',y-1.5,z+8.2,ceramic,'多層陶瓷介電層、內部金屬電極、鍍錫端電極','回授電容與回授電阻並聯，用來限制高頻增益並改善放大器的穩定性。');
    const trace=leaf('detectors','bse-trace-'+short,'BSE '+name+' 布線','BSE '+short.toUpperCase()+' PCB traces','銅箔、表面處理層','輸入線、輸出線與回授路徑示意。',[182,18+row*13,14]);
    for(const s of [-1,1]){
      box(trace,[422.8,y+s*2,z+s*9],[.35,.9,10],gold);
      box(trace,[422.8,y+s*4.7,z+s*13.4],[.35,6.2,1],gold);
    }
    for(const dy of [-1.5,6.2]) {
      box(trace,[422.8,y+dy-2,z+6.4],[.35,.75,4.3],gold);
      box(trace,[422.8,y+dy+2,z+10.5],[.35,.75,4.7],gold);
    }
    const viaZ=z+13.5, adcZ=-73+i*2.1, traceX=420.15+(i%3)*.34;
    rod(trace,[traceX,y+7.6,viaZ],[423.1,y+7.6,viaZ],.85,gold,8);
    const routeY=1157+i*.6;
    box(trace,[traceX,(y+7.6+routeY)/2,viaZ],[.12,routeY-y-7.6,.8],gold);
    box(trace,[traceX,routeY,(viaZ+adcZ)/2],[.12,.8,Math.abs(adcZ-viaZ)],gold);
    rod(trace,[traceX,routeY,adcZ],[423.1,routeY,adcZ],.85,gold,8);
    box(trace,[422.8,(routeY+1158.6)/2,adcZ],[.35,Math.abs(routeY-1158.6)+.5,.8],gold);
    const feedY=i<4?1094+i*13:1112+(i-4)*15,feedZ=i<4?-62:-23;
    wire(trace,[[407,feedY,feedZ],[410,feedY+.5,feedZ],[413,y,z-11],[419.3,y,z-12]],1.15,coax);
    readoutIds.push(ampId,'bse-trace-'+short);
  }
  const digitizer=leaf('detectors','det-adc','同步取樣與 ADC','Synchronous digitizer','混合訊號積體電路、FR-4','依掃描時序取樣並數位化各通道電壓，供加總或方向差分。',[199,51,-59]);
  box(digitizer,[427,1164,-65],[5.5,10,18],black);
  for(let i=0;i<10;i++) for(const s of [-1,1]) box(digitizer,[424,1164+s*5.7,-73+i*1.68],[1.3,3.5,.8],solder);
  const bus=leaf('detectors','det-harness','探測訊號至機櫃線束','Detector readout harness','銅屏蔽層、多芯絕緣導線','數位化後的訊號與電源線沿腔體外側佈至機櫃。',[150,-6,-97]);
  box(bus,[425,1142,-118],[11,25,8],ceramic);
  for(let i=0;i<4;i++){
    const y=1168.8+i*1.25, edgeZ=-103-i*3;
    box(bus,[422.8,y,(-64+edgeZ)/2],[.35,.75,-64-edgeZ],gold);
    box(bus,[422.8,(y+1142+i*2)/2,edgeZ],[.35,y-1142-i*2,.75],gold);
    box(bus,[422.8,1142+i*2,(edgeZ-118)/2],[.35,.75,edgeZ+118],gold);
    wire(bus,[[425+i,1135+i*4,-123],[444+i*3,1120,-147],[452+i*3,1070,-224],[451+i*3,967,-310],[438+i*3,879,-320],[420+i*4,850,-320]],2.9,i===1?blue:coax);
  }
  readoutIds.push('det-feedthrough','bse-preamp-pcb','det-adc','det-harness');

  // A side-mounted Everhart–Thornley chain is one illustrative SE implementation.
  const seStart=[117,1081,0], seDir=unit([.87,.48,.025]), seRot=angleFromY(seDir);
  const at=d=>plus(seStart,seDir,d);
  const collector=leaf('detectors','se-grid','SE 集極網','SE collector grid','鎳網、不鏽鋼','側向集極網建立吸引低能二次電子的收集場。',[84,-12,75]);
  annulus(collector,at(0),18,22,3,bright,0,tau,34,seRot);
  for(const s of [-1,1]) {
    const across=new T.Vector3(1,0,0).applyEuler(new T.Euler(...seRot));
    const other=new T.Vector3(0,0,1).applyEuler(new T.Euler(...seRot));
    const u=s===1?across.toArray():other.toArray(),v=s===1?other.toArray():across.toArray();
    for(let k=-3;k<=3;k++){
      const t=k*4.3, h=Math.sqrt(18*18-t*t), mid=plus(seStart,u,t);
      rod(collector,plus(mid,v,-h),plus(mid,v,h),.36,bright,5);
    }
  }
  const scint=leaf('detectors','se-scintillator','SE 閃爍體與導電膜','SE scintillator','閃爍材料、薄鋁膜','入射電子在閃爍材料產生光，前面薄導電膜用於表面偏壓。',[94,7,67]);
  rod(scint,at(9),at(13),15.5,quartz,34);
  annulus(scint,at(9),13.5,16,1,bright,0,tau,32,seRot);
  const guide=leaf('detectors','se-lightguide','SE 光導','SE light guide','熔融石英','將閃爍體的光引向光電倍增管。',[111,18,48]);
  rod(guide,at(13),at(74),14,quartz,40,10.5);
  for(const n of [17,66]) annulus(guide,at(n),10.5,17,4,alloy,0,tau,32,seRot);
  const pmtShell=leaf('detectors','se-pmt-shell','光電倍增管剖面筒','Photomultiplier housing','屏蔽金屬、玻璃','局部剖開管壁，露出光陰極、倍增電極與陽極。',[112,76,-55]);
  profile(pmtShell,at(127),[[17,-56],[22,-51],[23,43],[19,54],[16,54],[16,-56]],alloy,1.26,3.52,34,seRot);
  for(const d of [74,174]) annulus(pmtShell,at(d),14,24,4.5,steel,0,tau,32,seRot);
  const photo=leaf('detectors','se-photocathode','PMT 光陰極','PMT photocathode','多鹼光陰極、玻璃','光陰極接收閃爍光後發射光電子。',[125,22,70]);
  rod(photo,at(77),at(78),14.8,gold,30);
  const seIds=['se-grid','se-scintillator','se-lightguide','se-pmt-shell','se-photocathode'];
  for(let i=0;i<8;i++) {
    const id='se-dynode-'+(i+1);
    const plate=leaf('detectors',id,'PMT 第 '+(i+1)+' 級倍增電極','PMT dynode '+(i+1),'具二次發射塗層的金屬','光電子經逐級倍增抵達陽極，每一級可獨立選取。',[120+i*9,25+i*4,(i%2?1:-1)*70]);
    const p=at(86+i*9.6); p[2]+=(i%2?1:-1)*4;
    annulus(plate,p,6,12,2.8,gold,i%2?.4:pi+.4,pi*1.15,18,seRot);
    seIds.push(id);
  }
  const pmtAnode=leaf('detectors','se-anode','PMT 陽極與管座','PMT anode and base','鎳、鍍金導體、氧化鋁','最末級陽極收集電流，分壓網路提供倍增級偏壓。',[159,56,23]);
  rod(pmtAnode,at(168),at(171),12,bright,26);
  rod(pmtAnode,at(179),at(186),19,ceramic,28);
  const pmtBoard=leaf('detectors','se-divider','PMT 高壓分壓板','PMT voltage divider','陶瓷電阻、FR-4','分壓鏈接至各級倍增電極。',[175,64,20]);
  rod(pmtBoard,at(189),at(192),18,pcb,24);
  for(let i=0;i<8;i++){
    const id='se-divider-r'+(i+1);
    const resistor=leaf('detectors',id,'PMT 第 '+(i+1)+' 級分壓電阻','PMT divider resistor '+(i+1),'薄膜電阻、鍍錫電極、鎳導線','分壓節點經管座引線接到相應倍增電極。',[158+i*3,61+i,47]);
    const v=new T.Vector3(12*Math.cos(i*pi/4),0,12*Math.sin(i*pi/4)).applyEuler(new T.Euler(...seRot)).toArray();
    const offset=(d,k)=>plus(at(d),v,k);
    const pos=offset(193,1);
    box(resistor,pos,[3.7,2.1,4.4],ceramic,seRot);
    for(const s of [-1,1]) {
      const off=new T.Vector3(0,0,s*2).applyEuler(new T.Euler(...seRot)).toArray();
      box(resistor,plus(pos,off,1),[3.8,2.2,.9],solder,seRot);
    }
    const contact=at(86+i*9.6); contact[2]+=(i%2?1:-1)*7;
    const wireRail=offset(86+i*9.6,1.2);
    rod(resistor,contact,wireRail,.45,alloy,7);
    rod(resistor,wireRail,offset(187,1.2),.45,alloy,7);
    rod(resistor,offset(187,1.2),pos,.45,gold,7);
    seIds.push(id);
  }
  const seOut=leaf('detectors','se-output','SE 訊號放大與電纜','SE output amplifier and cable','屏蔽同軸線、矽積體電路','光電倍增管輸出電流經前放與取樣鏈讀出。',[179,50,-24]);
  const p=at(194);
  wire(seOut,[p,[320,1187,18],[345,1166,-9],[352,1142,-20],[352,1139,-37]],2.6,coax);
  wire(seOut,[[408,1139,-37],[413,1146,-37],[413,1162,-43],[420,1171,-49]],1.8,coax);
  box(seOut,[423,1175,-55],[3.2,15,29],pcb);
  box(seOut,[426,1175,-55],[3.4,7,9],black);
  for(const s of [-1,1]) for(let i=0;i<4;i++) box(seOut,[424.4,1172+i*1.8,-55+s*5.6],[1,1,3],solder);
  wire(seOut,[[425,1173,-49],[430,1172,-46],[432,1169,-50],[427,1166,-55]],.75,gold);
  seIds.push('se-anode','se-divider','se-output','det-feedthrough','det-adc','det-harness');

  // Representative charge control arrangement based on a flood source, an electrode
  // near the wafer and a controlled chuck bias. Proprietary G10 topology is undisclosed.
  const floodPos=[-108,1065,0], floodDir=unit([-.855,.515,.04]), floodRot=angleFromY(floodDir);
  const floodAt=d=>plus(floodPos,floodDir,d);
  const flood=leaf('charge','acc-gun','ACC 概念電荷調節槍','Charge-control flood source','不鏽鋼、陶瓷、發射材料','示意低能電子泛照模組，可調節表面帶電；實際 G10 ACC 構造未經公開證實。',[-115,35,32]);
  profile(flood,floodAt(37),[[13,-37],[17,-26],[19,-22],[19,26],[22,28],[22,35],[13,35],[7,-37]],satin,openingStart,openingArc,36,floodRot);
  for(const d of [17,68]) annulus(flood,floodAt(d),7,22,4,bright,0,tau,28,floodRot);
  const floodCath=leaf('charge','acc-emitter','電荷調節發射體','Flood-source emitter','鎢、氧化鋁','泛照源提供可控制的補償電子，實際能量由工作條件決定。',[-121,47,48]);
  rod(floodCath,floodAt(42),floodAt(55),2.5,bright,12,6.5);
  rod(floodCath,floodAt(56),floodAt(73),10,ceramic,20);
  const floodGrid=leaf('charge','acc-electrode','電荷調節控制電極','Charge control electrode','鉬、不鏽鋼','靠近試片的控制電極調整表面附近的電場及電子收集條件。',[-107,14,67]);
  annulus(floodGrid,floodAt(0),6.5,15,2,gold,0,tau,28,floodRot);
  for(const d of [6,13]) annulus(floodGrid,floodAt(d),6.5,11,1.3,bright,0,tau,24,floodRot);
  const electrode=leaf('charge','surface-electrode','表面場控制環','Surface field control ring','拋光金屬、氧化鋁','試片上方電極與載台偏壓共同控制局部電場，環形形狀為工程示意。',[-58,24,99]);
  annulus(electrode,[0,1056,0],69,75,2.5,alloy,0,tau,52);
  for(const x of [-75,75]) {
    box(electrode,[x,1057,-9],[8,4,22],gold);
    cyl(electrode,[x,1064,-15],4.3,4.3,11,ceramic,12);
  }
  const bias=leaf('charge','chuck-bias','試片偏壓端子','Specimen bias terminal','鉬、氧化鋁、屏蔽導線','隔離式端子將可控偏壓接至樣品電極，用於示意 VC／電荷調節操作。',[74,-12,-102]);
  rod(bias,[114,975,-74],[135,975,-93],6,ceramic,16);
  const pinX=115,pinZ=-76;
  annulus(bias,[pinX,983,pinZ],2.3,5.2,28,ceramic,0,tau,16);
  cyl(bias,[pinX,986.80625,pinZ],1.6,1.6,25.6125,gold,12);
  rod(bias,[pinX,975,pinZ],[130,975,-87],1.9,gold,12);
  wire(bias,[[127,975,-86],[157,966,-112],[177,956,-152],[211,938,-200],[263,940,-261],[263,940,-303]],2.6,blue);
  const biasBox=leaf('charge','acc-controller','偏壓控制與回授板','Bias and charge feedback board','FR-4、隔離放大器、精密電阻','示意試片偏壓與電荷調節驅動電路。VC 圖像由電子訊號的電位對比形成。',[104,0,-156]);
  box(biasBox,[258,945,-312],[97,62,3.2],pcb);
  for(const x of [231,253,276]) {
    box(biasBox,[x,950,-316],[9,12,4.8],black);
    for(let j=0;j<4;j++) for(const s of [-1,1]) box(biasBox,[x+s*5.6,946+j*2.6,-315],[3,1.1,1.5],solder);
    for(const y of [932,940]) box(biasBox,[x,y,-315],[5.2,2.3,2.1],ceramic);
  }
  for (const [x,y] of [[263,940],[-86,1056],[226,976]]) {
    rod(biasBox,[x,y,-277],[x,y,-314],2.3,gold,12);
  }
  wire(biasBox,[[263,940,-314],[263,948,-318],[256,950,-318]],.9,gold);
  const accWire=leaf('charge','acc-wiring','電荷控制線束','Charge control harness','銅、陶瓷饋通、屏蔽絕緣線','偏壓與泛照源線路越過後壁真空饋通接往控制端。',[77,8,-130]);
  wire(accWire,[floodAt(73),[-208,1140,-25],[-226,1139,-132],[-161,1103,-233],[-86,1056,-277]],3.5,coax);
  wire(accWire,[[-86,1056,-314],[-52,1051,-331],[148,991,-325],[223,959,-316]],3.5,coax);
  wire(accWire,[[75,1058,-16],[92,1062,-22],[116,1065,-122],[184,1015,-239],[226,976,-277]],2.3,red);
  wire(accWire,[[226,976,-314],[231,972,-321],[244,962,-320],[250,956,-316]],2.3,red);
  wire(accWire,[[302,937,-315],[330,917,-325],[368,882,-329],[402,850,-330]],3.5,coax);

  const nav=leaf('optics','navigation-optics','光學定位鏡組','Optical navigation objective','多層鍍膜玻璃、陽極處理鋁','輔助光學通道對準試片腔後方觀察窗，用於晶圓區域定位。',[85,28,-150]);
  const navStart=[236,1090,-272], navDir=[0,0,-1],navRot=angleFromY(navDir);
  profile(nav,navStart,[[25,0],[28,7],[28,23],[37,31],[37,77],[31,84],[20,84],[20,0]],dark,0,tau,40,navRot);
  for(const d of [4,27,65]) annulus(nav,plus(navStart,navDir,d),22,32,4,steel,0,tau,32,navRot);
  rod(nav,[236,1090,-275],[236,1090,-279],21,quartz,32);
  const mirror=leaf('optics','navigation-mirror','腔內光學折轉鏡','Optical fold mirror','鍍鋁玻璃、鋁合金','將後方觀察窗口的視線折向晶圓中央，並以真空相容支架固定鏡片。',[109,16,-138]);
  const mirrorAt=[236,1090,-210], out=unit([-236,-89.6125,210]);
  const mirrorNormal=unit([-out[0],-out[1],1-out[2]]);
  rod(mirror,plus(mirrorAt,mirrorNormal,-3),mirrorAt,25,quartz,42);
  rod(mirror,mirrorAt,plus(mirrorAt,mirrorNormal,.2),24.5,bright,42);
  annulus(mirror,plus(mirrorAt,mirrorNormal,-.5),24.6,29,6,alloy,0,tau,40,angleFromY(mirrorNormal));
  box(mirror,[236,1060,-235],[56,7,58],dark);
  for(const x of [216,256]) rod(mirror,[x,1063,-232],[x,1078,-212],4.3,steel,12);
  const cam=leaf('optics','navigation-camera','光學定位相機與照明','Navigation camera and illumination','CMOS 感測器、玻璃、鋁、光纖','以光學導航影像定位待複查區域。光源與窗口配置為示意。',[94,26,-180]);
  box(cam,[236,1090,-373],[69,61,41],alloy);
  for(let i=0;i<7;i++) box(cam,[210+i*8.7,1090,-396],[3.7,54,7],dark);
  rod(cam,[221,1090,-388],[221,1090,-412],7,gold,16);
  wire(cam,[[221,1090,-407],[215,1074,-419],[191,1035,-420],[183,1001,-416]],3.5,coax);
  const opticalLight=leaf('optics','navigation-light','光學照明耦合器','Illumination coupler','石英光纖束、鋁合金','耦合器將輔助光源引入定位光路。',[49,58,-143]);
  rod(opticalLight,[236,1114,-311],[236,1133,-311],9,steel,20);
  wire(opticalLight,[[236,1133,-311],[239,1165,-313],[262,1181,-330],[310,1179,-351],[336,1159,-369]],4.4,black);

  const basic=['cfe-tip','extractor','gun-anode',...scanIds,'objective-coil','objective-pole','objective-nose','wafer'];
  const rackReadout=['coax-harness','digitizer-pcb','fpga-package','digitizer-buffer'];
  for(let i=1;i<=4;i++) rackReadout.push('receiver-coax-'+i,'receiver-channel-'+i);
  const commonBSE=[...basic,...bseIds,...satelliteIds,...readoutIds,...rackReadout];
  const allCharge=['acc-gun','acc-emitter','acc-electrode','surface-electrode','chuck-bias','acc-controller','acc-wiring','chamber-bias-feedthrough','charge-bias-cable','charge-bias-module'];
  SEM_MODE_PARTS.SE=[...basic,...seIds,...rackReadout];
  SEM_MODE_PARTS.TTL=[...basic,'inlens-booster','inlens-detector','inlens-lead','det-feedthrough','det-adc','det-harness',...rackReadout];
  SEM_MODE_PARTS.BSE=commonBSE;
  SEM_MODE_PARTS.ST=[...commonBSE];
  SEM_MODE_PARTS.VC=[...basic,'inlens-booster','inlens-detector','inlens-lead',...seIds,...rackReadout,'chuck','chuck-bias','surface-electrode','acc-controller'];
  SEM_MODE_PARTS.ACC=[...allCharge,'chuck','wafer','inlens-detector','se-grid','se-output'];
}
