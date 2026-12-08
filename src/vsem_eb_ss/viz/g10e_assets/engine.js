/* Three.js coordinates and model dimensions are in millimetres, Y up.
   Includes nanoscale specimen stage overlay + VSEM_EB_SS 3D Monte Carlo trajectories & field slice. */
(() => {
  'use strict';
  const T = THREE;
  T.ColorManagement.legacyMode = false;
  const forward = new T.Vector3(0.92, 0.53, 1.55).normalize();
  const WAFER_TOP_Y = 1000.3875;
  const categoryNames = {
    frame: 'Frame', covers: 'Enclosure panels', handling: 'Wafer handling',
    vacuum: 'Vacuum system', electronics: 'Electronics', utilities: 'Utilities',
    gun: 'Electron source', optics: 'Electron optics', detectors: 'Detectors',
    stage: 'Stage and wafer', charge: 'Charge control'
  };

  function annulus(inner, outer, height, segments = 64) {
    const points = [], normals = [], indices = [];
    const h = height / 2;
    function face(r1, y1, r2, y2, radial, vertical, flip) {
      const start = points.length / 3;
      for (let i = 0; i <= segments; i++) {
        const a = i / segments * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
        points.push(r1 * c, y1, r1 * s, r2 * c, y2, r2 * s);
        normals.push(c * radial, vertical, s * radial, c * radial, vertical, s * radial);
        if (i < segments) {
          const j = start + i * 2;
          if (flip) indices.push(j, j + 2, j + 1, j + 1, j + 2, j + 3);
          else indices.push(j, j + 1, j + 2, j + 1, j + 3, j + 2);
        }
      }
    }
    face(outer, -h, outer, h, 1, 0, false);
    face(inner, -h, inner, h, -1, 0, true);
    face(inner, h, outer, h, 0, 1, true);
    face(inner, -h, outer, -h, 0, -1, false);
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(points, 3));
    geometry.setAttribute('normal', new T.Float32BufferAttribute(normals, 3));
    geometry.setIndex(indices);
    return geometry;
  }

  function batchPart(group) {
    const batches = new Map();
    group.updateWorldMatrix(true, true);
    const toGroup = group.matrixWorld.clone().invert();
    group.traverse(mesh => {
      if (!mesh.isMesh || Array.isArray(mesh.material)) return;
      const g = mesh.geometry;
      const key = [mesh.material.uuid, Boolean(g.index), ...Object.keys(g.attributes).sort()].join('/');
      if (!batches.has(key)) batches.set(key, []);
      batches.get(key).push(mesh);
    });
    for (const objects of batches.values()) {
      if (objects.length < 2) continue;
      const pieces = objects.map(mesh => {
        const g = mesh.geometry.clone();
        g.applyMatrix4(new T.Matrix4().multiplyMatrices(toGroup, mesh.matrixWorld));
        return g;
      });
      const geometry = T.BufferGeometryUtils.mergeBufferGeometries(pieces, false);
      pieces.forEach(g => g.dispose());
      if (!geometry) continue;
      const combined = new T.Mesh(geometry, objects[0].material);
      objects.forEach(mesh => mesh.removeFromParent());
      group.add(combined);
    }
    group.traverse(mesh => {
      if (!mesh.isMesh) return;
      mesh.geometry.computeBoundingBox();
      mesh.geometry.computeBoundingSphere();
      mesh.userData.partId = group.userData.partId;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    });
  }

  function buildModel() {
    const root = new T.Group();
    root.name = 'Wafer defect review SEM';
    root.userData = {unit: 'mm', reference: 'Applied Materials SEMVision G10e', representation: 'Independent engineering reconstruction + VSEM_EB_SS physics overlay.'};
    const parts = [], categories = new Map(), ids = new Set();
    const materials = new Map(), geometries = new Map();
    function cached(key, make) {
      if (!geometries.has(key)) geometries.set(key, make());
      return geometries.get(key);
    }
    function mat(color, metalness = 0.5, roughness = 0.4) {
      if (color && color.isMaterial) return color;
      const key = [color, metalness, roughness].join('/');
      if (!materials.has(key)) materials.set(key, new T.MeshStandardMaterial({color, metalness, roughness, envMapIntensity: 0.85}));
      return materials.get(key);
    }
    function mesh(group, geometry, material, pos, rot) {
      const result = new T.Mesh(geometry, material && material.isMaterial ? material : mat(material));
      if (pos) result.position.fromArray(pos);
      if (rot) result.rotation.set(rot[0], rot[1], rot[2]);
      group.add(result);
      return result;
    }
    function part(category, id, label, en, material, description, explosionVector = [0, 0, 0]) {
      if (ids.has(id)) throw new Error('Duplicate SEM part ID: ' + id);
      ids.add(id);
      if (!categories.has(category)) {
        const family = new T.Group();
        family.name = categoryNames[category] || category;
        family.userData.category = category;
        categories.set(category, family);
        root.add(family);
      }
      const group = new T.Group();
      group.name = id;
      group.userData = {partId: id, category, label, en, material, description, explosionVector};
      categories.get(category).add(group);
      parts.push({id, category, label, en, material, description, group, explosionVector});
      return group;
    }
    const helpers = {T, mat, mesh, part,
      box(group, pos, dim, material, rot) {
        const obj = mesh(group, cached('box', () => new T.BoxGeometry()), material, pos, rot);
        obj.scale.fromArray(dim);
        return obj;
      },
      cyl(group, pos, rt, rb, height, material, rot, segments = 40) {
        const geo = cached(['c', rt, rb, height, segments].join('/'), () => new T.CylinderGeometry(rt, rb, height, segments));
        return mesh(group, geo, material, pos, rot);
      },
      ring(group, pos, inner, outer, height, material, rot) {
        const geo = cached(['r', inner, outer, height].join('/'), () => annulus(inner, outer, height));
        return mesh(group, geo, material, pos, rot);
      },
      tube(group, coords, radius, material) {
        const vertices = coords.map(p => p.isVector3 ? p.clone() : new T.Vector3(...p));
        const straight = vertices.length === 2;
        const path = straight ? new T.LineCurve3(...vertices) : new T.CatmullRomCurve3(vertices);
        const segments = straight ? 1 : Math.min(240, (vertices.length - 1) * 5);
        return mesh(group, new T.TubeGeometry(path, segments, radius, radius > 6 ? 12 : 8, false), material);
      }
    };
    buildChassis(helpers);
    buildColumn(helpers);
    for (const p of parts) batchPart(p.group);
    root.updateMatrixWorld(true);
    return {root, parts};
  }

  function beamLines(mode, channel) {
    const group = new T.Group();
    const palette = {SE: 0x44e6bc, TTL: 0x5eead4, BSE: 0xffc16d, ST: 0xffa24b, VC: 0x74baff, ACC: 0xb59bff};
    const primary = new T.MeshBasicMaterial({color: 0x98ffdf, transparent: true, opacity: .9, depthWrite: false});
    const signal = new T.MeshBasicMaterial({color: palette[mode] || palette.SE, transparent: true, opacity: .94, depthWrite: false});
    function line(points, radius, material) {
      const path = new T.CatmullRomCurve3(points.map(p => new T.Vector3(...p)));
      group.add(new T.Mesh(new T.TubeGeometry(path, 32, radius, 6, false), material));
    }
    line([[0, 1898, 0], [0, 1260, 0], [0, 1000.39, 0]], 1.65, primary);
    if (mode === 'SE' || mode === 'VC') {
      [-1, 0, 1].forEach(i => line([[0,1000.39,0],[16,1015,5*i],[75,1045,15*i],[117,1081,8*i]], 1.25, signal));
    } else if (mode === 'TTL') {
      // Through-the-Lens (In-Lens) axial helical SE1 trajectories pulled up into the objective bore.
      for (let k = 0; k < 3; k++) {
        const phi0 = k * (Math.PI * 2 / 3);
        const pts = [];
        for (let s = 0; s <= 12; s++) {
          const f = s / 12;
          const y = 1000.39 + f * 257.6;
          const r = f < 0.25 ? f * 32 : (f < 0.78 ? 8.0 : 8.0 + (f - 0.78) * 105);
          const ang = phi0 + f * Math.PI * 2.2;
          pts.push([r * Math.cos(ang), y, r * Math.sin(ang)]);
        }
        line(pts, 1.15, signal);
      }
    } else if (mode === 'ACC') {
      [-1, 0, 1].forEach(i => line([[-108,1065,4*i],[-65,1044,12*i],[-20,1012,8*i],[0,1000.39,3*i]], 1.25, signal));
    } else {
      for (let i = 0; i < 4; i++) {
        if (channel !== 'all' && channel !== 'abcd'[i]) continue;
        const a = i * Math.PI / 2 + Math.PI / 4, c = Math.cos(a), s = Math.sin(a);
        line([[0,1000.39,0],[13*c,1019,13*s],[32*c,1044,32*s],[51*c,1065.75,51*s]], 1.3, signal);
      }
      for (const [name, s] of [['front', 1], ['rear', -1]]) {
        if (channel !== 'all' && channel !== name) continue;
        line([[0,1000.39,0],[1,1010,32*s],[3,1021,68*s],[6,1034,103*s]], 1.15, signal);
      }
    }
    return group;
  }

  function addFloor(scene) {
    const grid = new T.GridHelper(9500, 76, 0x61778a, 0x405362);
    grid.position.y = -3;
    grid.material.transparent = true;
    grid.material.opacity = .33;
    grid.material.depthWrite = false;
    grid.material.onBeforeCompile = shader => {
      shader.vertexShader = 'varying vec2 floorXZ;\n' + shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\n floorXZ = position.xz;');
      shader.fragmentShader = 'varying vec2 floorXZ;\n' + shader.fragmentShader.replace('#include <color_fragment>',
        '#include <color_fragment>\n diffuseColor.a *= 1.0 - smoothstep(1350.0, 4400.0, length(floorXZ));');
    };
    scene.add(grid);
    const contactCanvas = document.createElement('canvas');
    contactCanvas.width = contactCanvas.height = 256;
    const ctx = contactCanvas.getContext('2d');
    const fade = ctx.createRadialGradient(128,128,12,128,128,128);
    fade.addColorStop(0,'rgba(0,0,0,.61)');
    fade.addColorStop(.55,'rgba(0,0,0,.34)');
    fade.addColorStop(1,'rgba(0,0,0,0)');
    ctx.fillStyle = fade;
    ctx.fillRect(0,0,256,256);
    const contact = new T.Mesh(new T.PlaneGeometry(2730, 2250), new T.MeshBasicMaterial({
      map: new T.CanvasTexture(contactCanvas), transparent: true, depthWrite: false,
      toneMapped: false, polygonOffset: true, polygonOffsetFactor: 1
    }));
    contact.rotation.x = -Math.PI / 2;
    contact.position.y = -1.5;
    scene.add(contact);
    const floor = new T.Mesh(new T.PlaneGeometry(8600,8600), new T.ShadowMaterial({opacity:.19, depthWrite:false}));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -.9;
    floor.receiveShadow = true;
    scene.add(floor);
    return {grid, floor, contact};
  }

  function addLights(scene, renderer) {
    const pmrem = new T.PMREMGenerator(renderer);
    const room = new T.RoomEnvironment();
    const envTarget = pmrem.fromScene(room, .023);
    scene.environment = envTarget.texture;
    const used = new Set();
    room.traverse(mesh => {
      if (mesh.geometry) used.add(mesh.geometry);
      if (mesh.material) used.add(mesh.material);
    });
    used.forEach(asset => asset.dispose());
    pmrem.dispose();
    const key = new T.DirectionalLight(0xf1f6ff, 1.76);
    key.position.set(-1800, 4200, 2900);
    key.target.position.set(0, 800, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(1536, 1536);
    Object.assign(key.shadow.camera, {left: -2400, right: 2400, top: 2400, bottom: -2400, near: 100, far: 8000});
    key.shadow.normalBias = 1.3;
    key.shadow.bias = -.00005;
    scene.add(key, key.target);
    const rim = new T.DirectionalLight(0xb8daff, 1.24);
    rim.position.set(2000,3200,-2600);
    scene.add(rim, new T.HemisphereLight(0xf3f8ff, 0x556477, .46));
  }

  function disposeGroup(grp) {
    if (!grp) return;
    const mats = new Set(), texs = new Set();
    grp.traverse(obj => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        const list = Array.isArray(obj.material) ? obj.material : [obj.material];
        list.forEach(m => { if (m.map) texs.add(m.map); mats.add(m); });
      }
    });
    texs.forEach(t => t.dispose());
    mats.forEach(m => m.dispose());
    grp.removeFromParent();
  }

  class SEMViewport {
    static buildModel() {return buildModel();}
    constructor(canvas, callbacks = {}) {
      this.canvas = canvas;
      this.callbacks = callbacks;
      this.scene = new T.Scene();
      const renderer = new T.WebGLRenderer({canvas, antialias: true, alpha: true, powerPreference: 'high-performance'});
      this.renderer = renderer;
      renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
      renderer.setClearColor(0x111921, 0);
      renderer.outputEncoding = T.sRGBEncoding;
      renderer.toneMapping = T.ACESFilmicToneMapping;
      renderer.toneMappingExposure = .97;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = T.PCFSoftShadowMap;
      renderer.shadowMap.autoUpdate = false;
      addLights(this.scene, renderer);
      this.ground = addFloor(this.scene);
      const assembly = buildModel();
      this.root = assembly.root;
      this.parts = assembly.parts;
      this.byId = new Map(this.parts.map(p => [p.id, p]));
      this.scene.add(this.root);
      this.selected = new Set();
      this.originalMaterials = new WeakMap();
      this.selectionMaterials = new Map();
      this.explosion = 0;
      this.partOffsets = new Map();
      this.nanoGroup = null;
      this.nanoMeshesByLayer = new Map();
      this.nanoTracksBySpecies = new Map();
      this.nanoFieldMesh = null;
      this.nanoScaleMMPerNM = 1;
      this.nanoActive = false;
      this.sampleOnly = false;
      this.sampleGroup = null;
      this.sampleMeshesByLayer = new Map();
      this.samplePointsGroup = null;
      this.sampleTracksGroup = null;
      this.sampleCompassGroup = null;
      this.sampleGrid = null;
      this.sampleFieldMesh = null;
      this.sampleDetectorAnchors = [];
      this.sampleSpanNM = 240;
      this.sampleOpacityScale = 0.68;
      this.gridEnabled = true;
      this.parts.forEach(p => {
        p.group.visible = p.category !== 'covers';
        p.group.traverse(mesh => {
          if (mesh.isMesh) this.originalMaterials.set(mesh, mesh.material);
        });
      });
      this.camera = new T.OrthographicCamera(-1600, 1600, 1600, -1600, .1, 50000);
      this.camera.position.copy(forward).multiplyScalar(7500);
      this.controls = new T.OrbitControls(this.camera, canvas);
      this.controls.screenSpacePanning = true;
      this.controls.zoomSpeed = .95;
      this.controls.rotateSpeed = .75;
      this.controls.minZoom = .005;
      this.controls.maxZoom = 800000;
      this.controls.addEventListener('change', () => this.requestRender());
      this.raycaster = new T.Raycaster();
      this.focusIds = [];
      this.resize();
      this.focus([]);
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(canvas);
      this.installPicking();
    }
    requestRender(shadows = false) {
      if (shadows) this.renderer.shadowMap.needsUpdate = true;
      if (this.pending) return;
      this.pending = requestAnimationFrame(() => {
        this.pending = null;
        this.renderer.render(this.scene, this.camera);
        this.callbacks.onChange?.();
      });
    }
    resize() {
      const width = Math.max(1, this.canvas.clientWidth), height = Math.max(1, this.canvas.clientHeight);
      if (this.width === width && this.height === height) return;
      const previousAspect = this.width && this.width / this.height;
      this.width = width;
      this.height = height;
      const aspect = width / height, half = 1500;
      this.renderer.setSize(width, height, false);
      Object.assign(this.camera, {left: -half * aspect, right: half * aspect, top: half, bottom: -half});
      if (previousAspect && previousAspect > aspect) this.camera.zoom *= Math.min(1, aspect / previousAspect);
      this.camera.updateProjectionMatrix();
      this.requestRender(true);
    }
    installPicking() {
      const pointers = new Set();
      let down, dragged = false;
      this.canvas.addEventListener('pointerdown', e => {
        pointers.add(e.pointerId);
        if (pointers.size > 1) {dragged = true; return;}
        down = e.button === 0 ? {x:e.clientX, y:e.clientY, id:e.pointerId} : null;
        dragged = false;
      });
      this.canvas.addEventListener('pointermove', e => {
        if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) dragged = true;
      });
      this.canvas.addEventListener('pointercancel', e => {pointers.delete(e.pointerId); down = null;});
      this.canvas.addEventListener('pointerup', e => {
        pointers.delete(e.pointerId);
        if (!down || dragged || e.pointerId !== down.id || this.tool === 'pan') {down = null; return;}
        down = null;
        const rect = this.canvas.getBoundingClientRect();
        const point = new T.Vector2((e.clientX-rect.left) / rect.width * 2 - 1, 1 - (e.clientY-rect.top) / rect.height * 2);
        this.raycaster.setFromCamera(point, this.camera);
        if (this.sampleOnly && this.sampleGroup && this.sampleGroup.visible) {
          this.raycaster.params.Line.threshold = Math.max(1.8, (this.sampleSpanNM || 240) * 0.015);
          if (this.samplePointsGroup) {
            const ptHit = this.raycaster.intersectObject(this.samplePointsGroup, true).find(item => item.object.visible && item.object.userData?.scanPointId != null);
            if (ptHit) {
              this.callbacks.onSamplePointPick?.(ptHit.object.userData.scanPointId);
              return;
            }
          }
          if (this.sampleTracksGroup) {
            const trkHit = this.raycaster.intersectObject(this.sampleTracksGroup, true).find(item => item.object.visible && item.object.userData?.trackId != null);
            if (trkHit) {
              this.callbacks.onSampleTrackPick?.(trkHit.object.userData.trackId);
              return;
            }
          }
          const meshHit = this.raycaster.intersectObject(this.sampleGroup, true).find(item => item.object.isMesh && item.object.visible && item.object.userData?.nanoLabel);
          if (meshHit) {
            this.callbacks.onNanoPick?.(meshHit.object.userData);
          }
          return;
        }
        if (this.nanoGroup && this.nanoGroup.visible) {
          const nanoHit = this.raycaster.intersectObject(this.nanoGroup, true).find(item => item.object.isMesh && item.object.visible && item.object.userData.nanoLabel);
          if (nanoHit) {
            this.callbacks.onNanoPick?.(nanoHit.object.userData);
            return;
          }
        }
        const groups = this.parts.filter(p => p.group.visible).map(p => p.group);
        const hit = this.raycaster.intersectObjects(groups, true).find(item => item.object.isMesh);
        const id = hit?.object.userData.partId || null;
        this.callbacks.onPick?.(id, e.shiftKey || e.ctrlKey || e.metaKey);
      });
    }
    setTool(name) {
      this.tool = name;
      this.controls.mouseButtons.LEFT = name === 'pan' ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      this.controls.touches.ONE = name === 'pan' ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    }
    setVisibility(ids) {
      const set = new Set(ids);
      for (const p of this.parts) p.group.visible = set.has(p.id);
      const floorContact = this.parts.some(p => p.group.visible && p.category === 'frame');
      this.root.visible = !this.sampleOnly;
      this.ground.floor.visible = !this.sampleOnly;
      this.ground.grid.visible = !this.sampleOnly && this.gridEnabled;
      this.ground.contact.visible = !this.sampleOnly && floorContact;
      if (this.sampleGrid) this.sampleGrid.visible = this.sampleOnly && this.gridEnabled;
      this.requestRender(true);
    }
    setSelection(ids) {
      const next = new Set(ids);
      const changes = new Set([...this.selected, ...next]);
      for (const id of changes) {
        if (this.selected.has(id) === next.has(id)) continue;
        this.byId.get(id)?.group.traverse(mesh => {
          if (!mesh.isMesh) return;
          const base = this.originalMaterials.get(mesh);
          if (!next.has(id) || Array.isArray(base)) {mesh.material = base; return;}
          if (!this.selectionMaterials.has(base)) {
            const material = base.clone();
            if (material.emissive) {
              material.emissive.set(0x1fbcae);
              material.emissiveIntensity = .36;
            } else material.color?.lerp(new T.Color(0x4ed3be), .40);
            this.selectionMaterials.set(base, material);
          }
          mesh.material = this.selectionMaterials.get(base);
        });
      }
      this.selected = next;
      this.requestRender();
    }
    setExplosion(value) {
      this.setPartExplosion(this.byId.keys(), value);
    }
    setPartExplosion(ids, value) {
      const factor = Math.max(0, Math.min(Number(value) || 0, 1));
      for (const id of ids) {
        const p = this.byId.get(id);
        if (!p) continue;
        p.group.position.fromArray(p.explosionVector).multiplyScalar(factor);
        if (factor) this.partOffsets.set(id, factor);
        else this.partOffsets.delete(id);
      }
      this.explosion = Math.max(0, ...this.partOffsets.values());
      this.root.updateMatrixWorld(true);
      if (this.beam) this.beam.visible = this.explosion === 0 && !this.nanoActive && !this.sampleOnly;
      this.requestRender(true);
    }
    getPartExplosion(id) {return this.partOffsets.get(id) || 0;}
    setGrid(on) {
      this.gridEnabled = Boolean(on);
      this.ground.grid.visible = this.gridEnabled && !this.sampleOnly;
      if (this.sampleGrid) this.sampleGrid.visible = this.gridEnabled && this.sampleOnly;
      this.requestRender();
    }
    setBeam(mode, channel = 'all') {
      if (this.beam) {
        disposeGroup(this.beam);
        this.beam = null;
      }
      if (mode) {
        this.beam = beamLines(mode, channel);
        this.beam.visible = this.explosion === 0 && !this.nanoActive && !this.sampleOnly;
        this.scene.add(this.beam);
      }
      this.requestRender();
    }
    setNanoCase(caseData, visible = false) {
      disposeGroup(this.nanoGroup);
      this.nanoGroup = null;
      this.nanoMeshesByLayer = new Map();
      this.nanoTracksBySpecies = new Map();
      this.nanoFieldMesh = null;
      if (!caseData) {
        this.nanoActive = false;
        this.requestRender(true);
        return;
      }
      const grp = new T.Group();
      grp.name = 'VSEM_NanoSpecimen_Stage';
      const spanNM = Math.max(40, Number(caseData.span_nm) || 240);
      // Scale nanoscale specimen cleanly onto the wafer inspection stage beneath the objective nose (Y=1000.39..1062 mm)
      const s = Math.min(0.42, 84.0 / spanNM);
      this.nanoScaleMMPerNM = s;

      // Map VSEM (x_nm, y_nm, z_nm) -> Three.js (x*s, WAFER_TOP_Y + z*s, -y*s) preserving right-handed orientation!
      const mapPt = (x, y, z) => [x * s, WAFER_TOP_Y + z * s, -y * s];

      for (const mSpec of (caseData.meshes || [])) {
        const pos = [];
        for (let i = 0; i < mSpec.vertices.length; i += 3) {
          const [tx, ty, tz] = mapPt(mSpec.vertices[i], mSpec.vertices[i + 1], mSpec.vertices[i + 2]);
          pos.push(tx, ty, tz);
        }
        const geo = new T.BufferGeometry();
        geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
        geo.setIndex(mSpec.faces);
        geo.computeVertexNormals();
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        const baseOp = mSpec.opacity != null ? Number(mSpec.opacity) : 0.9;
        const isVac = mSpec.role === 'VACUUM' || /vac/i.test(mSpec.name || '');
        const isShell = mSpec.role === 'ILD_SHELL' || baseOp <= 0.16;
        const opacity = isVac ? Math.min(baseOp, 0.08) : (isShell ? Math.min(0.14, baseOp) : baseOp);
        const isTrans = opacity < 0.96;
        const mat = new T.MeshStandardMaterial({
          color: mSpec.color || '#7aa2c4',
          metalness: mSpec.metalness != null ? mSpec.metalness : (isShell ? 0.10 : 0.45),
          roughness: mSpec.roughness != null ? mSpec.roughness : (isShell ? 0.25 : 0.34),
          transparent: isTrans,
          opacity,
          depthWrite: !isVac && !isShell && opacity > 0.36,
          side: T.DoubleSide
        });
        const mesh = new T.Mesh(geo, mat);
        mesh.renderOrder = isShell ? -1 : 0;
        mesh.castShadow = !isTrans && !isShell;
        mesh.receiveShadow = !isShell;
        const layerKey = mSpec.layer || 'Specimen';
        mesh.userData = {
          nanoLabel: mSpec.name,
          nanoLayer: layerKey,
          nanoMaterial: mSpec.material || 'Si',
          nanoRole: mSpec.role || 'SPECIMEN',
          baseOpacity: baseOp,
          isVac,
          isShell
        };
        grp.add(mesh);
        if (!this.nanoMeshesByLayer.has(layerKey)) this.nanoMeshesByLayer.set(layerKey, []);
        this.nanoMeshesByLayer.get(layerKey).push(mesh);
      }

      for (const trkGroup of (caseData.tracks_by_species || [])) {
        const sp = trkGroup.species;
        const linePositions = [];
        for (const poly of (trkGroup.polylines || [])) {
          for (let i = 0; i + 5 < poly.length; i += 3) {
            const a = mapPt(poly[i], poly[i + 1], poly[i + 2]);
            const b = mapPt(poly[i + 3], poly[i + 4], poly[i + 5]);
            linePositions.push(a[0], a[1], a[2], b[0], b[1], b[2]);
          }
        }
        if (!linePositions.length) continue;
        const lGeo = new T.BufferGeometry();
        lGeo.setAttribute('position', new T.Float32BufferAttribute(linePositions, 3));
        lGeo.computeBoundingBox();
        lGeo.computeBoundingSphere();
        const lMat = new T.LineBasicMaterial({
          color: trkGroup.color || '#44e6bc',
          transparent: true,
          opacity: sp === 'PE' ? 0.92 : 0.85
        });
        const lines = new T.LineSegments(lGeo, lMat);
        lines.name = 'Tracks_' + sp;
        grp.add(lines);
        this.nanoTracksBySpecies.set(sp, lines);
      }

      if (caseData.field_slice && caseData.field_slice.image_b64) {
        const fs = caseData.field_slice;
        const img = new Image();
        const tex = new T.Texture(img);
        img.onload = () => {
          tex.needsUpdate = true;
          this.requestRender();
        };
        img.src = fs.image_b64;
        const [x0, x1] = fs.x_range_nm || [-spanNM / 2, spanNM / 2];
        const [z0, z1] = fs.z_range_nm || [-spanNM / 2, spanNM / 3];
        const ySlice = fs.y_pos_nm || 0;
        const wMM = Math.max(1, (x1 - x0) * s);
        const hMM = Math.max(1, (z1 - z0) * s);
        const planeGeo = new T.PlaneGeometry(wMM, hMM);
        planeGeo.computeBoundingBox();
        const planeMat = new T.MeshBasicMaterial({
          map: tex, transparent: true, opacity: 0.72, side: T.DoubleSide, depthWrite: false
        });
        const fMesh = new T.Mesh(planeGeo, planeMat);
        const center = mapPt(0.5 * (x0 + x1), ySlice, 0.5 * (z0 + z1));
        fMesh.position.set(center[0], center[1], center[2]);
        grp.add(fMesh);
        this.nanoFieldMesh = fMesh;
      }

      const showNano = Boolean(visible) && !this.sampleOnly;
      grp.visible = showNano;
      this.nanoGroup = grp;
      this.nanoActive = showNano;
      const waferPart = this.byId.get('wafer');
      if (waferPart && showNano) waferPart.group.visible = false;
      if (this.beam) this.beam.visible = this.explosion === 0 && !this.nanoActive && !this.sampleOnly;
      this.scene.add(grp);
      this.requestRender(true);
    }
    setNanoActive(on, focusStage = false) {
      if (on && this.sampleOnly) this.setSampleOnlyMode(false, null, null);
      this.nanoActive = Boolean(on && this.nanoGroup) && !this.sampleOnly;
      if (this.nanoGroup) this.nanoGroup.visible = this.nanoActive;
      if (this.beam) this.beam.visible = this.explosion === 0 && !this.nanoActive && !this.sampleOnly;
      if (focusStage && this.nanoActive) this.focusNano();
      this.requestRender(true);
    }
    setNanoLayerVisible(layerKey, on) {
      const list = this.nanoMeshesByLayer.get(layerKey) || [];
      list.forEach(m => { m.visible = Boolean(on); });
      this.requestRender(true);
    }
    setNanoSpeciesVisible(species, on) {
      const obj = this.nanoTracksBySpecies.get(species);
      if (obj) { obj.visible = Boolean(on); this.requestRender(); }
    }
    setNanoFieldVisible(on) {
      if (this.nanoFieldMesh) { this.nanoFieldMesh.visible = Boolean(on); this.requestRender(); }
    }
    focusNano() {
      if (!this.nanoGroup) return;
      if (this.sampleOnly) this.setSampleOnlyMode(false, null, null);
      this.nanoActive = true;
      this.nanoGroup.visible = true;
      if (this.beam) this.beam.visible = false;
      this.nanoGroup.updateMatrixWorld(true);
      this.camera.updateMatrixWorld(true);
      const bounds = new T.Box3();
      this.nanoGroup.traverse(obj => {
        if ((obj.isMesh || obj.isLineSegments) && obj.visible && obj.geometry?.boundingBox) {
          const b = obj.geometry.boundingBox.clone().applyMatrix4(obj.matrixWorld);
          bounds.union(b);
        }
      });
      if (bounds.isEmpty()) return;
      const center = bounds.getCenter(new T.Vector3());
      const size = bounds.getSize(new T.Vector3());
      const viewDir = new T.Vector3(0.82, 0.58, 1.15).normalize();
      this.controls.target.copy(center);
      this.camera.position.copy(center).addScaledVector(viewDir, 7500);
      this.camera.lookAt(center);
      const maxSpan = Math.max(size.x, size.y, size.z, 5);
      const fit = Math.min((this.camera.right - this.camera.left) / maxSpan, (this.camera.top - this.camera.bottom) / maxSpan);
      this.camera.zoom = T.MathUtils.clamp(fit / 1.35, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.requestRender(true);
    }
    setSampleOnlyMode(on, caseData = null, state = {}) {
      if (!on) {
        this.sampleOnly = false;
        if (this.sampleGroup) this.sampleGroup.visible = false;
        if (this.sampleGrid) this.sampleGrid.visible = false;
        this.root.visible = true;
        const floorContact = this.parts.some(p => p.group.visible && p.category === 'frame');
        this.ground.floor.visible = true;
        this.ground.contact.visible = floorContact;
        this.ground.grid.visible = this.gridEnabled;
        if (this.nanoGroup) this.nanoGroup.visible = this.nanoActive;
        if (this.beam) this.beam.visible = this.explosion === 0 && !this.nanoActive;
        this.requestRender(true);
        return;
      }

      this.sampleOnly = true;
      this.nanoActive = false;
      if (this.nanoGroup) this.nanoGroup.visible = false;
      this.root.visible = false;
      this.ground.floor.visible = false;
      this.ground.contact.visible = false;
      this.ground.grid.visible = false;
      if (this.beam) this.beam.visible = false;

      if (caseData && (!this.sampleGroup || this._sampleCaseId !== caseData.id)) {
        disposeGroup(this.sampleGroup);
        this.sampleGroup = null;
        this.sampleMeshesByLayer = new Map();
        this.samplePointsGroup = null;
        this.sampleTracksGroup = null;
        this.sampleCompassGroup = null;
        this.sampleGrid = null;
        this.sampleFieldMesh = null;
        this.sampleDetectorAnchors = [];
        this._sampleCaseId = caseData.id;

        const grp = new T.Group();
        grp.name = 'VSEM_SampleOnly_1nm';
        const inter = caseData.interaction || {};
        const spanNM = Math.max(40, Number(caseData.span_nm) || 240);
        this.sampleSpanNM = spanNM;
        const [specZMin, specZMax] = inter.spec_z_range_nm || [-spanNM * 0.25, spanNM * 0.22];
        const [envXY, envZMin, envZMax] = inter.envelope_nm || [spanNM * 0.85, specZMin - 25, specZMax + Math.max(spanNM * 0.45, 75)];
        this._sampleMeta = {specZMin, specZMax, envXY, envZMin, envZMax, spanNM};
        const mapPt = (x, y, z) => [x, z, -y];
        const opacityScale = state?.opacityScale != null ? Number(state.opacityScale) : (this.sampleOpacityScale || 0.78);
        this.sampleOpacityScale = opacityScale;

        for (const mSpec of (caseData.meshes || [])) {
          const pos = [];
          for (let i = 0; i < mSpec.vertices.length; i += 3) {
            const [tx, ty, tz] = mapPt(mSpec.vertices[i], mSpec.vertices[i + 1], mSpec.vertices[i + 2]);
            pos.push(tx, ty, tz);
          }
          const geo = new T.BufferGeometry();
          geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
          geo.setIndex(mSpec.faces);
          geo.computeVertexNormals();
          geo.computeBoundingBox();
          geo.computeBoundingSphere();

          const baseOp = mSpec.opacity != null ? Number(mSpec.opacity) : 0.88;
          const isVac = mSpec.role === 'VACUUM' || /vac/i.test(mSpec.name || '');
          const isShell = mSpec.role === 'ILD_SHELL' || baseOp <= 0.16;
          const effOp = isVac
            ? Math.min(baseOp, 0.08)
            : (isShell
                ? Math.min(0.14, Math.max(0.03, baseOp * opacityScale))
                : Math.max(0.10, Math.min(0.97, baseOp * opacityScale)));
          const mat = new T.MeshStandardMaterial({
            color: mSpec.color || '#7aa2c4',
            metalness: mSpec.metalness != null ? mSpec.metalness : (isShell ? 0.10 : 0.46),
            roughness: mSpec.roughness != null ? mSpec.roughness : (isShell ? 0.25 : 0.34),
            transparent: effOp < 0.96,
            opacity: effOp,
            depthWrite: !isVac && !isShell && effOp > 0.36,
            side: T.DoubleSide
          });
          const mesh = new T.Mesh(geo, mat);
          mesh.castShadow = false;
          mesh.receiveShadow = true;
          const layerKey = mSpec.layer || 'Specimen';
          mesh.userData = {
            nanoLabel: mSpec.name,
            nanoLayer: layerKey,
            nanoMaterial: mSpec.material || 'Si',
            nanoRole: mSpec.role || 'SPECIMEN',
            baseOpacity: baseOp,
            isVac,
            isShell
          };
          grp.add(mesh);
          if (!isVac && !isShell && (mSpec.faces?.length || 0) <= 320) {
            const edges = new T.LineSegments(
              new T.EdgesGeometry(geo, 32),
              new T.LineBasicMaterial({color: 0xd0e6ee, transparent: true, opacity: 0.13})
            );
            edges.raycast = () => {};
            mesh.add(edges);
          }
          if (!this.sampleMeshesByLayer.has(layerKey)) this.sampleMeshesByLayer.set(layerKey, []);
          this.sampleMeshesByLayer.get(layerKey).push(mesh);
        }

        const gridSize = Math.ceil((Math.max(spanNM, envXY * 2) * 1.15) / 20) * 20;
        const divs = Math.max(8, Math.min(24, Math.round(gridSize / 20)));
        const sg = new T.GridHelper(gridSize, divs, 0x3b6e66, 0x1a2831);
        sg.position.y = specZMin - 4;
        sg.visible = this.gridEnabled;
        grp.add(sg);
        this.sampleGrid = sg;

        const envH = Math.max(10, envZMax - envZMin);
        const envGeo = new T.EdgesGeometry(new T.BoxGeometry(envXY * 2, envH, envXY * 2));
        const envBox = new T.LineSegments(envGeo, new T.LineBasicMaterial({color: 0x3c6b82, transparent: true, opacity: 0.28}));
        envBox.position.set(0, 0.5 * (envZMin + envZMax), 0);
        envBox.raycast = () => {};
        grp.add(envBox);

        if (caseData.field_slice && caseData.field_slice.image_b64) {
          const fs = caseData.field_slice;
          const img = new Image();
          const tex = new T.Texture(img);
          img.onload = () => { tex.needsUpdate = true; this.requestRender(); };
          img.src = fs.image_b64;
          const [x0, x1] = fs.x_range_nm || [-spanNM / 2, spanNM / 2];
          const [z0, z1] = fs.z_range_nm || [specZMin, specZMax];
          const ySlice = fs.y_pos_nm || 0;
          const pGeo = new T.PlaneGeometry(Math.max(1, x1 - x0), Math.max(1, z1 - z0));
          pGeo.computeBoundingBox();
          const fMesh = new T.Mesh(pGeo, new T.MeshBasicMaterial({
            map: tex, transparent: true, opacity: 0.65, side: T.DoubleSide, depthWrite: false
          }));
          const cPos = mapPt(0.5 * (x0 + x1), ySlice, 0.5 * (z0 + z1));
          fMesh.position.set(cPos[0], cPos[1], cPos[2]);
          fMesh.visible = state?.fieldVis !== false;
          grp.add(fMesh);
          this.sampleFieldMesh = fMesh;
        }

        const compass = new T.Group();
        const topY = envZMax + Math.max(16, spanNM * 0.12);
        const inlensRing = new T.Mesh(
          new T.TorusGeometry(Math.max(12, spanNM * 0.08), Math.max(1.0, spanNM * 0.0055), 8, 32),
          new T.MeshBasicMaterial({color: 0x39e5b6, transparent: true, opacity: 0.72})
        );
        inlensRing.rotation.x = Math.PI / 2;
        inlensRing.position.set(0, topY + 12, 0);
        compass.add(inlensRing);

        const bseRing = new T.Mesh(
          new T.TorusGeometry(Math.max(24, envXY * 0.36), Math.max(0.9, spanNM * 0.0045), 8, 40),
          new T.MeshBasicMaterial({color: 0x68b5ff, transparent: true, opacity: 0.46})
        );
        bseRing.rotation.x = Math.PI / 2;
        bseRing.position.set(0, topY + 4, 0);
        compass.add(bseRing);

        const etdCage = new T.Mesh(
          new T.BoxGeometry(Math.max(10, spanNM * 0.06), Math.max(7, spanNM * 0.04), Math.max(10, spanNM * 0.06)),
          new T.MeshBasicMaterial({color: 0xffbf47, wireframe: true, transparent: true, opacity: 0.72})
        );
        etdCage.position.set(envXY * 0.68, topY - 6, -envXY * 0.32);
        compass.add(etdCage);

        const lowPaddle = new T.Mesh(
          new T.BoxGeometry(Math.max(16, spanNM * 0.11), Math.max(2.5, spanNM * 0.015), Math.max(7, spanNM * 0.045)),
          new T.MeshBasicMaterial({color: 0xc87eff, transparent: true, opacity: 0.65})
        );
        lowPaddle.position.set(0, specZMax + Math.max(16, spanNM * 0.10), envXY * 0.72);
        compass.add(lowPaddle);

        compass.traverse(o => { o.raycast = () => {}; });
        grp.add(compass);
        this.sampleCompassGroup = compass;

        this.sampleDetectorAnchors = [
          {id: 'det-inlens', fg: 'det_inlens', text: 'In-Lens / TTL 鏡筒內探頭', pos: [0, topY + 14, 0]},
          {id: 'det-bse-annular', fg: 'det_bse_annular', text: '環形 BSE (A–D 四象限)', pos: [-envXY * 0.36, topY + 5, 0]},
          {id: 'det-etd', fg: 'det_etd', text: 'ETD (+300V 側向探頭)', pos: [envXY * 0.68, topY - 4, -envXY * 0.32]},
          {id: 'det-bse-low', fg: 'det_bse_low', text: '低角度 BSE (Front/Rear)', pos: [0, specZMax + Math.max(17, spanNM * 0.11), envXY * 0.72]}
        ];

        this.samplePointsGroup = new T.Group();
        this.sampleTracksGroup = new T.Group();
        this.sampleTeardropGroup = new T.Group();
        grp.add(this.samplePointsGroup, this.sampleTracksGroup, this.sampleTeardropGroup);
        this.sampleGroup = grp;
        this.scene.add(grp);
      } else if (this.sampleGroup) {
        this.sampleGroup.visible = true;
        if (this.sampleGrid) this.sampleGrid.visible = this.gridEnabled;
      }

      if (state) {
        if (state.opacityScale != null) this.setSampleOpacity(state.opacityScale);
        if (state.layerVis) {
          for (const [lk, v] of Object.entries(state.layerVis)) this.setSampleLayerVisible(lk, v);
        }
        if (state.fieldVis != null) this.setSampleFieldVisible(state.fieldVis);
        if (state.scanPoints) this.updateSampleScanPoints(state.scanPoints, state.selectedPointId);
        if (state.tracks) this.updateSampleTracks(state.tracks, state.selectedTrackId, state.ancestorIds, state.descendantIds, state.highlightVertex);
        this.updateSampleInteractionEnvelope(state.ivProfile || null, state.ivAnchorPoint || null, Boolean(state.showTeardrop3D));
      }
      if (state?.focusPointObj) this.focusSamplePoint(state.focusPointObj, state.ivProfile);
      else if (state?.focusCamera !== false) this.focusSample();
      this.requestRender(true);
    }
    updateSampleInteractionEnvelope(ivProfile, ptObj, show = false) {
      if (!this.sampleTeardropGroup) return;
      [...this.sampleTeardropGroup.children].forEach(c => disposeGroup(c));
      if (!show || !ivProfile || !ptObj) {
        this.sampleTeardropGroup.visible = false;
        this.requestRender();
        return;
      }
      this.sampleTeardropGroup.visible = true;
      const px = Number(ptObj.x_nm) || 0;
      const pz = -(Number(ptObj.y_nm) || 0);
      const surfY = Number(ptObj.z_surf_nm ?? ivProfile.z_surf_nm ?? 0);
      const dFull = Math.max(14, Number(ivProfile.max_depth_p95_nm || ivProfile.r_ko_nm || 60));
      const rLat = Math.max(8, Number(ivProfile.lateral_p90_nm || dFull * 0.48));
      const isDome = Number(ivProfile.Z_eff || 14) >= 24;
      const dSE = Math.max(3.0, Math.min(dFull * 0.25, Number(ivProfile.zones?.se?.p90_nm || 7.5)));
      const dBSE = Math.max(dSE + 3.0, Math.min(dFull * 0.72, Number(ivProfile.zones?.bse?.p90_nm || dFull * 0.42)));

      const makePearLathe = (depth, maxR, neckFrac, bellyFrac, colHex, opFill, opWire) => {
        const pts2d = [];
        const N = 22;
        for (let i = 0; i <= N; i++) {
          const t = i / N; // 0 at top surface (y=0), 1 at bottom tip (y=-depth)
          let rNorm;
          if (isDome) {
            rNorm = Math.sin(Math.pow(t, 0.72) * Math.PI) * 0.98 + (1 - t) * neckFrac * 0.35;
          } else {
            // Classic Thermo Fisher pear / teardrop profile: narrow entry neck widening to belly at t ~ bellyFrac
            const neck = neckFrac * (1 - t) * Math.exp(-3.2 * t);
            const bulb = Math.pow(Math.sin(Math.PI * Math.pow(t, 0.78)), 1.05);
            rNorm = neck + (1 - neckFrac * 0.35) * bulb * (0.68 + 0.42 * Math.exp(-Math.pow((t - bellyFrac) / 0.36, 2)));
          }
          const r = i === N ? 0 : Math.max(0.2, maxR * rNorm);
          pts2d.push(new T.Vector2(r, -t * depth));
        }
        const geo = new T.LatheGeometry(pts2d, 28);
        const shellGrp = new T.Group();
        const mesh = new T.Mesh(geo, new T.MeshBasicMaterial({
          color: colHex, transparent: true, opacity: opFill, side: T.DoubleSide, depthWrite: false
        }));
        const wire = new T.LineSegments(
          new T.WireframeGeometry(geo),
          new T.LineBasicMaterial({color: colHex, transparent: true, opacity: opWire})
        );
        shellGrp.add(mesh, wire);
        shellGrp.position.set(px, surfY, pz);
        shellGrp.traverse(o => { o.raycast = () => {}; });
        return shellGrp;
      };

      // 1. Shallow SE Escape Zone (#ffbf47)
      this.sampleTeardropGroup.add(makePearLathe(dSE, Math.min(rLat * 0.38, Math.max(4, dSE * 1.15)), 0.45, 0.45, 0xffbf47, 0.14, 0.36));
      // 2. Intermediate BSE Bulb (#68b5ff)
      this.sampleTeardropGroup.add(makePearLathe(dBSE, rLat * 0.66, 0.18, 0.52, 0x68b5ff, 0.09, 0.28));
      // 3. Full Primary / X-ray Kanaya-Okayama Teardrop (#38bdf8)
      this.sampleTeardropGroup.add(makePearLathe(dFull, rLat, 0.10, 0.58, 0x38bdf8, 0.06, 0.24));
      this.requestRender();
    }
    focusSamplePoint(ptObj, ivProfile = null) {
      if (!this.sampleGroup || !ptObj) return;
      this.sampleGroup.visible = true;
      const px = Number(ptObj.x_nm) || 0;
      const pz = -(Number(ptObj.y_nm) || 0);
      const surfY = Number(ptObj.z_surf_nm ?? ivProfile?.z_surf_nm ?? 0);
      const depth = Math.max(36, Number(ivProfile?.max_depth_p95_nm || ivProfile?.r_ko_nm || 90));
      const span = Math.max(95, depth * 2.15);
      const center = new T.Vector3(px, surfY - depth * 0.32, pz);
      const viewDir = new T.Vector3(0.82, 0.36, 1.08).normalize();
      this.controls.target.copy(center);
      this.camera.position.copy(center).addScaledVector(viewDir, 7500);
      this.camera.lookAt(center);
      const fit = Math.min((this.camera.right - this.camera.left) / span, (this.camera.top - this.camera.bottom) / span);
      this.camera.zoom = T.MathUtils.clamp(fit / 1.25, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.requestRender(true);
    }
    setSampleOpacity(scale) {
      const s = Math.max(0.12, Math.min(1.0, Number(scale) || 0.78));
      this.sampleOpacityScale = s;
      for (const meshes of this.sampleMeshesByLayer.values()) {
        for (const m of meshes) {
          const baseOp = m.userData?.baseOpacity ?? 0.88;
          const isVac = Boolean(m.userData?.isVac);
          const isShell = Boolean(m.userData?.isShell) || baseOp <= 0.16;
          const effOp = isVac
            ? Math.min(baseOp, 0.08)
            : (isShell
                ? Math.min(0.14, Math.max(0.03, baseOp * s))
                : Math.max(0.10, Math.min(0.97, baseOp * s)));
          m.material.opacity = effOp;
          m.material.transparent = effOp < 0.96;
          m.material.depthWrite = !isVac && !isShell && effOp > 0.36;
          m.material.needsUpdate = true;
        }
      }
      this.requestRender(true);
    }
    setSampleLayerVisible(layerKey, on) {
      const list = this.sampleMeshesByLayer.get(layerKey) || [];
      list.forEach(m => { m.visible = Boolean(on); });
      this.requestRender(true);
    }
    setSampleFieldVisible(on) {
      if (this.sampleFieldMesh) { this.sampleFieldMesh.visible = Boolean(on); this.requestRender(); }
    }
    updateSampleScanPoints(scanPoints = [], selectedPointId = null) {
      if (!this.samplePointsGroup) return;
      [...this.samplePointsGroup.children].forEach(c => disposeGroup(c));
      const meta = this._sampleMeta || {specZMax: 40, envZMax: 120, spanNM: 240};
      const surfY = meta.specZMax + 1.2;
      const topY = meta.envZMax + Math.max(20, meta.spanNM * 0.14);
      const baseR = Math.max(2.0, meta.spanNM * 0.015);
      for (const pt of scanPoints) {
        const isSel = selectedPointId != null && Number(pt.id) === Number(selectedPointId);
        const ptGrp = new T.Group();
        const px = Number(pt.x_nm) || 0;
        const pz = -(Number(pt.y_nm) || 0);
        const disc = new T.Mesh(
          new T.CircleGeometry(isSel ? baseR * 1.45 : baseR, 20),
          new T.MeshBasicMaterial({
            color: isSel ? 0xffe066 : (Number(pt.id) === 0 ? 0x39e5b6 : 0x56d8e6),
            transparent: true,
            opacity: isSel ? 0.94 : (Number(pt.id) === 0 ? 0.78 : 0.45),
            side: T.DoubleSide,
            depthWrite: false
          })
        );
        disc.rotation.x = -Math.PI / 2;
        disc.position.set(px, surfY, pz);
        disc.userData = {scanPointId: pt.id};
        ptGrp.add(disc);

        const hitPad = new T.Mesh(
          new T.CylinderGeometry(baseR * 2.1, baseR * 2.1, 4.5, 10),
          new T.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.01, depthWrite: false})
        );
        hitPad.position.set(px, surfY + 1.5, pz);
        hitPad.userData = {scanPointId: pt.id};
        ptGrp.add(hitPad);

        if (isSel) {
          const ring = new T.Mesh(
            new T.RingGeometry(baseR * 1.9, baseR * 2.55, 28),
            new T.MeshBasicMaterial({color: 0x39e5b6, transparent: true, opacity: 0.9, side: T.DoubleSide, depthWrite: false})
          );
          ring.rotation.x = -Math.PI / 2;
          ring.position.set(px, surfY + 0.3, pz);
          ring.userData = {scanPointId: pt.id};
          ptGrp.add(ring);

          const coneH = Math.max(16, topY - surfY);
          const cone = new T.Mesh(
            new T.CylinderGeometry(0.45, baseR * 1.15, coneH, 16, 1, true),
            new T.MeshBasicMaterial({color: 0x44e6bc, transparent: true, opacity: 0.22, side: T.DoubleSide, depthWrite: false})
          );
          cone.position.set(px, surfY + coneH * 0.5, pz);
          cone.raycast = () => {};
          ptGrp.add(cone);

          const axisGeo = new T.BufferGeometry().setFromPoints([
            new T.Vector3(px, topY, pz),
            new T.Vector3(px, surfY, pz)
          ]);
          const axisLine = new T.Line(axisGeo, new T.LineBasicMaterial({color: 0x7effdf, transparent: true, opacity: 0.86}));
          axisLine.raycast = () => {};
          ptGrp.add(axisLine);
        }
        this.samplePointsGroup.add(ptGrp);
      }
      this.requestRender();
    }
    updateSampleTracks(tracks = [], selectedTrackId = null, ancestorIds = null, descendantIds = null, highlightVertex = null) {
      if (!this.sampleTracksGroup) return;
      [...this.sampleTracksGroup.children].forEach(c => disposeGroup(c));
      const speciesColors = {
        PE: '#44e6bc', SE1: '#ffbf47', SE2: '#ff7847', SE3: '#ff4f7b',
        BSE: '#68b5ff', AUGER: '#c87eff', XRAY_CHAR: '#34d399', XRAY_BREM: '#22d3ee', ABSORBED: '#94a3b8'
      };
      const fateColors = {
        det_inlens: 0x39e5b6, det_etd: 0xffbf47, det_bse_annular: 0x68b5ff,
        det_bse_low: 0xc87eff, escaped_out: 0x38bdf8, absorbed_specimen: 0xf87171
      };
      const mechColors = {
        PRIMARY: 0x39e5b6, ELASTIC: 0xfde047, INELASTIC_PLASMON: 0xfb923c,
        INELASTIC_IONIZATION: 0xf472b6, PHONON_ACOUSTIC: 0xfacc15,
        PHONON_LO_EMIT: 0xa78bfa, PHONON_LO_ABSORB: 0xc084fc,
        POLARON_TRAP: 0xf87171, BOUNDARY_CROSS: 0x38bdf8, SURFACE_BARRIER: 0x60a5fa,
        AUGER_EMIT: 0xe879f9, DET_INLENS: 0x2dd4bf, DET_ETD: 0xffbf47,
        DET_BSE_ANN: 0x60a5fa, DET_BSE_LOW: 0xc084fc, TERMINATED: 0xf87171
      };
      const meta = this._sampleMeta || {specZMax: 40, envZMax: 120, spanNM: 240};
      const anc = ancestorIds instanceof Set ? ancestorIds : new Set(ancestorIds || []);
      const desc = descendantIds instanceof Set ? descendantIds : new Set(descendantIds || []);
      const hasSel = selectedTrackId != null;

      const endCoords = [];
      const endColors = [];
      const endC = new T.Color();
      let selectedObj = null;

      for (const trk of tracks) {
        const raw = trk.pts;
        if (!raw || raw.length < 6) continue;
        const isSel = hasSel && Number(trk.id) === Number(selectedTrackId);
        const isRel = isSel || anc.has(trk.id) || desc.has(trk.id);
        if (isSel) selectedObj = trk;

        const worldPts = new Float32Array(raw.length);
        for (let i = 0; i < raw.length; i += 3) {
          worldPts[i] = raw[i];
          worldPts[i + 1] = raw[i + 2];
          worldPts[i + 2] = -raw[i + 1];
        }
        const geo = new T.BufferGeometry();
        geo.setAttribute('position', new T.BufferAttribute(worldPts, 3));
        geo.computeBoundingSphere();

        const hex = speciesColors[trk.sp] || '#44e6bc';
        const opacity = !hasSel ? (trk.sp === 'PE' ? 0.90 : 0.82) : (isSel ? 1.0 : (isRel ? 0.94 : 0.22));
        const line = new T.Line(geo, new T.LineBasicMaterial({
          color: isSel ? '#ffffff' : hex,
          transparent: true,
          opacity
        }));
        line.userData = {trackId: trk.id};
        this.sampleTracksGroup.add(line);

        const nPts = worldPts.length;
        endCoords.push(worldPts[nPts - 3], worldPts[nPts - 2], worldPts[nPts - 1]);
        endC.setHex(fateColors[trk.fg] ?? 0x94a3b8);
        if (hasSel && !isRel) endC.multiplyScalar(0.5);
        endColors.push(endC.r, endC.g, endC.b);
      }

      if (endCoords.length) {
        const ptGeo = new T.BufferGeometry();
        ptGeo.setAttribute('position', new T.Float32BufferAttribute(endCoords, 3));
        ptGeo.setAttribute('color', new T.Float32BufferAttribute(endColors, 3));
        ptGeo.computeBoundingSphere();
        const ptsObj = new T.Points(ptGeo, new T.PointsMaterial({
          size: 5.5,
          sizeAttenuation: false,
          vertexColors: true,
          transparent: true,
          opacity: 0.92
        }));
        ptsObj.raycast = () => {};
        this.sampleTracksGroup.add(ptsObj);
      }

      if (selectedObj && selectedObj.pts && selectedObj.pts.length >= 6) {
        const raw = selectedObj.pts;
        const vecs = [];
        const step = Math.max(1, Math.floor((raw.length / 3) / 30));
        for (let i = 0; i < raw.length; i += 3 * step) {
          vecs.push(new T.Vector3(raw[i], raw[i + 2], -raw[i + 1]));
        }
        const lastIdx = raw.length - 3;
        const lastVec = new T.Vector3(raw[lastIdx], raw[lastIdx + 2], -raw[lastIdx + 1]);
        if (!vecs.length || vecs[vecs.length - 1].distanceTo(lastVec) > 0.05) vecs.push(lastVec);

        if (vecs.length >= 2) {
          const curve = new T.CatmullRomCurve3(vecs);
          const tubeR = Math.max(0.65, meta.spanNM * 0.0038);
          const tubeGeo = new T.TubeGeometry(curve, Math.min(64, Math.max(12, vecs.length * 2)), tubeR, 7, false);
          const tubeMesh = new T.Mesh(tubeGeo, new T.MeshBasicMaterial({
            color: speciesColors[selectedObj.sp] || '#44e6bc',
            transparent: true,
            opacity: 0.95
          }));
          tubeMesh.userData = {trackId: selectedObj.id};
          this.sampleTracksGroup.add(tubeMesh);
        }

        const rNode = Math.max(1.4, meta.spanNM * 0.0085);
        const bp = selectedObj.b_pt || [raw[0], raw[1], raw[2]];
        const birthSphere = new T.Mesh(
          new T.SphereGeometry(rNode * 1.15, 14, 14),
          new T.MeshBasicMaterial({color: 0x39e5b6})
        );
        birthSphere.position.set(bp[0], bp[2], -bp[1]);
        birthSphere.raycast = () => {};
        this.sampleTracksGroup.add(birthSphere);

        const vtxArr = selectedObj.vtx || [];
        vtxArr.forEach((vx, vIdx) => {
          const mCode = vx[5] || '';
          const isHi = highlightVertex != null && Number(highlightVertex) === vIdx;
          const vCol = isHi ? 0xffffff : (mechColors[mCode] ?? 0xfde047);
          const vxDot = new T.Mesh(
            new T.SphereGeometry(isHi ? rNode * 1.45 : rNode * 0.78, 12, 12),
            new T.MeshBasicMaterial({color: vCol})
          );
          vxDot.position.set(vx[0], vx[2], -vx[1]);
          vxDot.raycast = () => {};
          this.sampleTracksGroup.add(vxDot);
          if (isHi) {
            const halo = new T.Mesh(
              new T.TorusGeometry(rNode * 2.4, Math.max(0.35, rNode * 0.24), 8, 24),
              new T.MeshBasicMaterial({color: 0x5eead4, transparent: true, opacity: 0.95})
            );
            halo.rotation.x = Math.PI / 2;
            halo.position.set(vx[0], vx[2], -vx[1]);
            halo.raycast = () => {};
            this.sampleTracksGroup.add(halo);
          }
        });

        const ep = selectedObj.e_pt || [raw[lastIdx], raw[lastIdx + 1], raw[lastIdx + 2]];
        const endPos = new T.Vector3(ep[0], ep[2], -ep[1]);
        if (selectedObj.fg === 'absorbed_specimen') {
          const stopCube = new T.Mesh(
            new T.BoxGeometry(rNode * 2.0, rNode * 2.0, rNode * 2.0),
            new T.MeshBasicMaterial({color: 0xf87171})
          );
          stopCube.position.copy(endPos);
          stopCube.raycast = () => {};
          this.sampleTracksGroup.add(stopCube);
        } else {
          const endOct = new T.Mesh(
            new T.OctahedronGeometry(rNode * 1.4, 0),
            new T.MeshBasicMaterial({color: fateColors[selectedObj.fg] ?? 0x38bdf8})
          );
          endOct.position.copy(endPos);
          endOct.raycast = () => {};
          this.sampleTracksGroup.add(endOct);

          const anchor = (this.sampleDetectorAnchors || []).find(a => a.fg === selectedObj.fg);
          if (anchor) {
            const targetVec = new T.Vector3(anchor.pos[0], anchor.pos[1], anchor.pos[2]);
            const guideGeo = new T.BufferGeometry().setFromPoints([endPos, targetVec]);
            const guideLine = new T.Line(guideGeo, new T.LineDashedMaterial({
              color: fateColors[selectedObj.fg] ?? 0x39e5b6,
              dashSize: Math.max(3, meta.spanNM * 0.025),
              gapSize: Math.max(2, meta.spanNM * 0.018),
              transparent: true,
              opacity: 0.88
            }));
            guideLine.computeLineDistances();
            guideLine.raycast = () => {};
            this.sampleTracksGroup.add(guideLine);
          }
        }
      }
      this.requestRender();
    }
    focusSample(dirVec = null) {
      if (!this.sampleGroup) return;
      this.sampleGroup.visible = true;
      this.sampleGroup.updateMatrixWorld(true);
      this.camera.updateMatrixWorld(true);
      const meta = this._sampleMeta || {specZMin: -50, specZMax: 40, envXY: 160, envZMin: -60, envZMax: 120, spanNM: 240};
      const bounds = new T.Box3(
        new T.Vector3(-meta.envXY * 0.9, meta.specZMin - 8, -meta.envXY * 0.9),
        new T.Vector3(meta.envXY * 0.9, meta.envZMax + Math.max(22, meta.spanNM * 0.14), meta.envXY * 0.9)
      );
      const center = bounds.getCenter(new T.Vector3());
      const size = bounds.getSize(new T.Vector3());
      const viewDir = (dirVec ? dirVec.clone() : new T.Vector3(0.84, 0.52, 1.12)).normalize();
      this.controls.target.copy(center);
      this.camera.position.copy(center).addScaledVector(viewDir, 7500);
      this.camera.lookAt(center);
      const maxSpan = Math.max(size.x, size.y, size.z, 20);
      const fit = Math.min((this.camera.right - this.camera.left) / maxSpan, (this.camera.top - this.camera.bottom) / maxSpan);
      this.camera.zoom = T.MathUtils.clamp(fit / 1.24, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.requestRender(true);
    }
    focusSampleTopDownSEM(fovNM = 540) {
      if (!this.sampleGroup) return;
      this.sampleGroup.visible = true;
      this.sampleGroup.updateMatrixWorld(true);
      this.camera.updateMatrixWorld(true);
      const meta = this._sampleMeta || {specZMin: -50, specZMax: 40, spanNM: 540};
      const center = new T.Vector3(0, 0.5 * (meta.specZMin + meta.specZMax), 0);
      const topDir = new T.Vector3(0, 1, 0.00002).normalize();
      this.controls.target.copy(center);
      this.camera.position.copy(center).addScaledVector(topDir, 7500);
      this.camera.lookAt(center);
      const span = Math.max(40, Number(fovNM) || meta.spanNM || 540);
      const fit = Math.min((this.camera.right - this.camera.left) / span, (this.camera.top - this.camera.bottom) / span);
      this.camera.zoom = T.MathUtils.clamp(fit / 1.08, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.requestRender(true);
    }
    zoom(factor) {
      this.camera.zoom = T.MathUtils.clamp(this.camera.zoom * factor, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
      this.requestRender();
    }
    setView(name) {
      if (name === 'sem_top') {
        this.focusSampleTopDownSEM(this.sampleSpanNM || 540);
        return;
      }
      if (name === 'sample') {
        this.focusSample();
        return;
      }
      if (name === 'nano') {
        this.focusNano();
        return;
      }
      const views = {iso: forward, front: new T.Vector3(0,0,1), right: new T.Vector3(1,0,0),
        left: new T.Vector3(-1,0,0), top: new T.Vector3(0,1,.00003), back: new T.Vector3(0,0,-1)};
      const direction = views[name] || forward;
      if (this.sampleOnly) {
        this.focusSample(direction);
        return;
      }
      if (name === 'chamber') {
        this.camera.position.copy(this.controls.target).addScaledVector(forward, 7500);
        this.camera.lookAt(this.controls.target);
        this.controls.update();
        this.focus(['wafer', 'objective-nose', 'bse-carrier', 'se-grid', 'acc-gun', 'inlens-detector']);
        return;
      }
      this.camera.position.copy(this.controls.target).addScaledVector(direction, 7500);
      this.camera.lookAt(this.controls.target);
      this.controls.update();
      this.focus(this.focusIds);
    }
    focus(ids = []) {
      const requested = new Set(ids);
      const objects = this.parts.filter(p => p.group.visible && (!requested.size || requested.has(p.id)));
      if (!objects.length) return;
      this.focusIds = [...requested];
      this.root.updateMatrixWorld(true);
      this.camera.updateMatrixWorld(true);
      const frame = this.camera.matrixWorldInverse;
      const bounds = new T.Box3();
      const local = new T.Matrix4(), box = new T.Box3();
      for (const p of objects) p.group.traverse(mesh => {
        if (!mesh.isMesh) return;
        local.multiplyMatrices(frame, mesh.matrixWorld);
        box.copy(mesh.geometry.boundingBox).applyMatrix4(local);
        bounds.union(box);
      });
      if (bounds.isEmpty()) return;
      const center = bounds.getCenter(new T.Vector3()).applyMatrix4(this.camera.matrixWorld);
      const size = bounds.getSize(new T.Vector3());
      const dir = this.camera.getWorldDirection(new T.Vector3());
      this.controls.target.copy(center);
      this.camera.position.copy(center).addScaledVector(dir, -7500);
      const fit = Math.min((this.camera.right - this.camera.left) / Math.max(.025, size.x),
                           (this.camera.top - this.camera.bottom) / Math.max(.025, size.y));
      const margin = requested.size ? 1.28 : 1.18;
      this.camera.zoom = T.MathUtils.clamp(fit / margin, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.requestRender(true);
    }
    getAnchor(id) {
      if (this.sampleOnly) {
        const samp = (this.sampleDetectorAnchors || []).find(a => a.id === id);
        if (!samp || !this.sampleGroup?.visible) return null;
        const pos = new T.Vector3(samp.pos[0], samp.pos[1], samp.pos[2]).project(this.camera);
        return {x:(pos.x+1)*this.width/2, y:(1-pos.y)*this.height/2, visible: Math.abs(pos.x)<=1.02 && Math.abs(pos.y)<=1.02 && Math.abs(pos.z)<=1};
      }
      const part = this.byId.get(id);
      if (!part || !part.group.visible) return null;
      const pos = new T.Box3().setFromObject(part.group).getCenter(new T.Vector3()).project(this.camera);
      return {x:(pos.x+1)*this.width/2, y:(1-pos.y)*this.height/2, visible: Math.abs(pos.x)<=1 && Math.abs(pos.y)<=1 && Math.abs(pos.z)<=1};
    }
    getSampleAnchors() {
      if (!this.sampleOnly || !this.sampleGroup?.visible) return [];
      return (this.sampleDetectorAnchors || []).map(a => {
        const pos = new T.Vector3(a.pos[0], a.pos[1], a.pos[2]).project(this.camera);
        return {
          id: a.id,
          fg: a.fg,
          text: a.text,
          x: (pos.x + 1) * this.width / 2,
          y: (1 - pos.y) * this.height / 2,
          visible: Math.abs(pos.x) <= 1.02 && Math.abs(pos.y) <= 1.02 && Math.abs(pos.z) <= 1
        };
      });
    }
    getAxisDirections() {
      const q = this.camera.quaternion.clone().invert();
      const result = {};
      for (const [name, vec] of Object.entries({x:[1,0,0], y:[0,1,0], z:[0,0,1]})) {
        const p = new T.Vector3(...vec).applyQuaternion(q);
        result[name] = [p.x, -p.y, p.z];
      }
      return result;
    }
    scaleMM(pixels) {return pixels * (this.camera.right - this.camera.left) / (this.camera.zoom * this.width);}
    scalePhysical(pixels) {
      const mm = this.scaleMM(pixels);
      if (this.sampleOnly) {
        return {unit: 'nm', value: mm};
      }
      if (this.nanoActive && this.nanoScaleMMPerNM > 0) {
        return {unit: 'nm', value: mm / this.nanoScaleMMPerNM};
      }
      return {unit: 'mm', value: mm};
    }
    async exportModel(customGroups = []) {
      const scene = new T.Scene();
      if (this.sampleOnly && this.sampleGroup && this.sampleGroup.visible) {
        const sampleCopy = this.sampleGroup.clone(true);
        sampleCopy.scale.setScalar(.001);
        scene.add(sampleCopy);
      } else {
        const copy = this.root.clone(true);
        const groups = customGroups.map(group => ({
          name: group.name,
          parts: group.ids.filter(id => this.byId.get(id)?.group.visible)
        })).filter(group => group.parts.length);
        if (groups.length) copy.userData.selectionGroups = groups;
        copy.traverse(mesh => {
          if (!mesh.isMesh) return;
          const flipped = this.selectionMaterials;
          for (const [base, highlight] of flipped) {
            if (mesh.material === highlight) {mesh.material = base; break;}
          }
        });
        copy.scale.setScalar(.001);
        scene.add(copy);
        if (this.nanoGroup && this.nanoGroup.visible) {
          const nanoCopy = this.nanoGroup.clone(true);
          nanoCopy.scale.setScalar(.001);
          scene.add(nanoCopy);
        }
      }
      const data = await new T.GLTFExporter().parseAsync(scene, {binary: true, onlyVisible: true});
      const url = URL.createObjectURL(new Blob([data], {type: 'model/gltf-binary'}));
      const link = document.createElement('a');
      link.href = url;
      link.download = this.sampleOnly ? 'SEMVision-G10e-specimen-only.glb' : 'SEMVision-G10e-assembly-view.glb';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    }
  }
  window.SEMViewport = SEMViewport;
})();
