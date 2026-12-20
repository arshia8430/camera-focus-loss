/* Reconstruct the exact deterministic camera experiment without modifying its rating UI.
   Usage: node scripts/export_human_eye_views.js STUDY_HTML OUTPUT_DIR [--metadata-only|--limit N] [--workers N]
*/
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');

function loadStudy(htmlPath) {
  const html = fs.readFileSync(htmlPath, 'utf8');
  const start = html.indexOf('const CFG=');
  const workerStart = html.indexOf('const {W,H,SS}=CFG;', start);
  const camStart = html.indexOf('const sub=(a,b)=>', workerStart);
  const uiStart = html.indexOf('const $=id=>document.getElementById(id);', camStart);
  if ([start, workerStart, camStart, uiStart].some(i => i < 0)) {
    throw new Error('Unsupported human-eye HTML renderer. Expected the original project study.');
  }
  const renderSource = html.slice(start, workerStart);
  const cameraSource = html.slice(camStart, uiStart);
  const code = `${renderSource}\nconst {W,H,SS}=CFG;\n${cameraSource}\nreturn {CFG,SC,makeRenderer,CAM_T,CAM_R,CAM_F,makeTrials,perturbed,quat};`;
  const study = new Function(code)();
  const hitStart = renderSource.indexOf("  function hit(ox,oy,oz,dx,dy,dz){");
  const hitEnd = renderSource.indexOf("  const h2=", hitStart);
  if (hitStart < 0 || hitEnd < 0) throw new Error("Could not locate the original ray intersection routine.");
  study.makeGeometryRenderer = new Function("S_", geometrySource(renderSource.slice(hitStart, hitEnd)));
  return study;
}


function geometrySource(hitCode) {
  // Use the original ray intersections, taking a center sample at the calibrated
  // benchmark grid. Cylinder sides and caps share a primitive ID; walls are background.
  return `
    const {BLO,BHI,SP,SR,CC,CR,CY,NB,NS,NC,RLO,RHI}=S_;
    const INF=1e9; let T=0,K=0;
    const inv=d=>1/(Math.abs(d)<1e-8?1e-8:d);
    ${hitCode}
    return function(R,t,f,W,H,size) {
      const depth=new Float32Array(size*size), masks=new Int32Array(size*size);
      let q=0;
      for(let y=0;y<size;y++) for(let x=0;x<size;x++) {
        const cx=((x+.5)*W/size-W/2)/f, cy=((y+.5)*H/size-H/2)/f;
        let dx=R[0]*cx+R[1]*cy+R[2],dy=R[3]*cx+R[4]*cy+R[5],dz=R[6]*cx+R[7]*cy+R[8];
        const n=Math.hypot(dx,dy,dz); dx/=n;dy/=n;dz/=n;
        hit(t[0],t[1],t[2],dx,dy,dz);
        const direction=[dx,dy,dz];let roomDistance=Infinity;
        for(let a=0;a<3;a++) {
          const iv=inv(direction[a]), far=Math.max((RLO[a]-t[a])*iv,(RHI[a]-t[a])*iv);
          roomDistance=Math.min(roomDistance,far);
        }
        const room=roomDistance<T, dist=room?roomDistance:T;
        depth[q]=Number.isFinite(dist)&&dist>0&&dist<INF?dist/n:-1;
        masks[q++]=room||K<0?0:1+(K>=NB+NS+NC?K-NC:K);
      }
      return {depth,masks};
    };
  `;
}

function hash(s) {
  let h = 5381;
  for (const ch of s) h = ((h * 33) ^ ch.charCodeAt(0)) >>> 0;
  return h.toString(16).padStart(8, '0');
}

function writeImage(filename, rgba, width, height) {
  const rgb = Buffer.alloc(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2];
  }
  fs.writeFileSync(filename, Buffer.concat([Buffer.from(`P6\n${width} ${height}\n255\n`), rgb]));
}

function cameraRecord(R, t, f, cfg) {
  return { R: Array.isArray(R[0]) ? R : [R.slice(0, 3), R.slice(3, 6), R.slice(6, 9)], t,
    K: [[f, 0, cfg.W / 2 - 0.5], [0, f, cfg.H / 2 - 0.5], [0, 0, 1]] };
}

function exportMetadata(study, out) {
  const trials = study.makeTrials().map(trial => {
    const c = study.perturbed(trial.delta);
    return { ...trial, camera: cameraRecord(c.R, c.t, c.f, study.CFG), dq: study.quat(c.dR) };
  });
  const metadata = { config: study.CFG, signatures: Object.fromEntries(['side', 'toggle'].map(mode => [mode, hash(JSON.stringify([study.CFG, mode]))])),
    image_size: [study.CFG.W, study.CFG.H], geometry_size: 224, mask_policy: "primitive IDs; room walls background", reference: cameraRecord(study.CAM_R, study.CAM_T, study.CAM_F, study.CFG), trials };
  fs.mkdirSync(out, { recursive: true });
  const metadataPath = path.join(out, 'stimuli.json');
  if (fs.existsSync(metadataPath) && JSON.stringify(JSON.parse(fs.readFileSync(metadataPath, 'utf8'))) !== JSON.stringify(metadata)) {
    throw new Error('Existing stimulus directory belongs to a different study. Choose a fresh directory.');
  }
  fs.writeFileSync(metadataPath, JSON.stringify(metadata, null, 2));
  return metadata;
}

function renderTrial(study, renderer, geometry, out, item) {
  const name = item.trial === null ? 'reference' : `trial_${String(item.trial).padStart(3, '0')}`;
  const filename = path.join(out, `${name}.ppm`);
  const c = item.camera;
  const expectedSize = Buffer.byteLength(`P6\n${study.CFG.W} ${study.CFG.H}\n255\n`) + study.CFG.W * study.CFG.H * 3;
  if (!fs.existsSync(filename) || fs.statSync(filename).size !== expectedSize) {
    const rgba = renderer(c.R.flat(), c.t, c.K[0][0], 0, study.CFG.H);
    writeImage(filename, rgba, study.CFG.W, study.CFG.H);
  }
  const depthPath = path.join(out, `${name}.depth.f32`), maskPath = path.join(out, `${name}.mask.i32`);
  const geometryBytes = 224 * 224 * 4;
  if (![depthPath, maskPath].every(p => fs.existsSync(p) && fs.statSync(p).size === geometryBytes)) {
    const views = geometry(c.R.flat(), c.t, c.K[0][0], study.CFG.W, study.CFG.H, 224);
    fs.writeFileSync(depthPath, Buffer.from(views.depth.buffer));
    fs.writeFileSync(maskPath, Buffer.from(views.masks.buffer));
  }
}

if (!isMainThread) {
  const study = loadStudy(workerData.html);
  const renderer = study.makeRenderer(study.SC, study.CFG.W, study.CFG.H, study.CFG.SS);
  const geometry = study.makeGeometryRenderer(study.SC);
  for (const item of workerData.items) renderTrial(study, renderer, geometry, workerData.out, item);
  parentPort.postMessage(workerData.items.length);
} else {
  const [html, out, ...args] = process.argv.slice(2);
  if (!html || !out) throw new Error('Provide the study HTML and output directory.');
  const option = (name, fallback) => args.includes(name) ? Number(args[args.indexOf(name) + 1]) : fallback;
  const study = loadStudy(html);
  const meta = exportMetadata(study, out);
  if (!args.includes('--metadata-only')) {
    const limit = option('--limit', meta.trials.length);
    const requestedWorkers = option('--workers', 4);
    if (!Number.isInteger(limit) || limit < 0 || limit > meta.trials.length || !Number.isInteger(requestedWorkers) || requestedWorkers < 1) {
      throw new Error('Invalid --limit or --workers value.');
    }
    const workers = Math.min(8, requestedWorkers);
    const items = [{ trial: null, camera: meta.reference }, ...meta.trials.slice(0, limit)];
    const jobs = Array.from({ length: Math.min(workers, items.length) }, () => []);
    items.forEach((item, i) => jobs[i % jobs.length].push(item));
    Promise.all(jobs.map(items => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, { workerData: { html, out, items } });
      worker.on('message', n => { console.log(`Rendered/verified ${n} views`); resolve(n); });
      worker.on('error', reject);
      worker.on('exit', code => { if (code !== 0) reject(new Error(`Renderer worker exited with ${code}`)); });
    }))).then(() => console.log(`Exact study RGB views available: ${out}`)).catch(error => { console.error(error); process.exitCode = 1; });
  }
}
