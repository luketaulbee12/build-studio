// Build Studio: pick a build, look at it layer by layer, see its materials, send it to the game.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { buildMeshes } from './mesher.js';

const $ = id => document.getElementById(id);
const status = msg => { $('status').textContent = msg; };
const busy = msg => { $('busy').textContent = msg || ''; $('busy').style.display = msg ? 'block' : 'none'; };
const fmt = n => n.toLocaleString('en-US');

// ------------------------------------------------------------------------------- three.js
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.outputColorSpace = THREE.SRGBColorSpace;
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x9ec8ff);
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 4000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

// flat ground under builds that come without terrain
const ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0x6f9e4a }));
ground.rotation.x = -Math.PI / 2;
ground.visible = false;
scene.add(ground);
// outline of the current layer
const layerBox = new THREE.Box3Helper(new THREE.Box3(), 0xffd34d);
layerBox.visible = false;
scene.add(layerBox);

function resize() {
  const r = view.getBoundingClientRect();
  renderer.setSize(r.width, r.height);
  camera.aspect = r.width / Math.max(1, r.height);
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();
(function loop() {
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
})();

// ------------------------------------------------------------------------------- state
const S = {
  builds: [], gameDirs: [], entry: null,
  grid: null,      // { w, h, d, palette, bIdx, tIdx } - building and terrain parts in one frame
  meshes: null,
};

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json();
  if (j && j.error) throw new Error(j.error);
  return j;
}

// ------------------------------------------------------------------------------- library
const ago = t => {
  const s = Date.now() / 1000 - t;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
};

async function loadLibrary(selectPath) {
  const j = await getJSON('/api/builds');
  S.builds = j.builds;
  S.gameDirs = j.gameDirs;
  $('gameDir').innerHTML = S.gameDirs.map((g, i) =>
    `<option value="${i}">${g.label}${g.exists ? '' : ' (not found)'}</option>`).join('');
  const firstReal = S.gameDirs.findIndex(g => g.exists);
  if (firstReal >= 0) $('gameDir').value = firstReal;
  renderList();
  const e = S.builds.find(b => b.path === selectPath) || (!S.entry && S.builds[0]);
  if (e) await open(e);
}

function renderList() {
  $('count').textContent = S.builds.length ? `${S.builds.length}` : '';
  $('list').innerHTML = S.builds.map(b => `<div class="entry">
      <button class="item${S.entry && S.entry.path === b.path ? ' sel' : ''}" data-path="${encodeURIComponent(b.path)}" title="${b.file}">
        <b>${b.name}</b><small>.${b.format} · added ${ago(b.mtime)}</small></button>
      <button class="x" data-remove="${encodeURIComponent(b.path)}" title="Remove from active schematics">×</button>
    </div>`).join('') || '<div class="muted">None yet.</div>';
  for (const el of $('list').querySelectorAll('.item')) {
    el.onclick = guard(() => open(S.builds.find(b => b.path === decodeURIComponent(el.dataset.path))));
  }
  for (const el of $('list').querySelectorAll('.x')) {
    el.onclick = guard(() => remove(decodeURIComponent(el.dataset.remove)));
  }
}

async function remove(path) {
  await getJSON('/api/remove', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }) });
  if (S.entry && S.entry.path === path) clearView();
  await loadLibrary();
}

function clearView() {
  S.entry = null;
  S.grid = null;
  if (S.meshes) for (const m of [S.meshes.solid, S.meshes.translucent]) { scene.remove(m); m.geometry.dispose(); }
  S.meshes = null;
  ground.visible = layerBox.visible = false;
  for (const id of ['viewSec', 'matSec', 'sendSec']) $(id).hidden = true;
  $('empty').hidden = false;
  status('Add a schematic to start.');
}

// ------------------------------------------------------------------------------- loading a build
function decode(part) {
  const bin = atob(part.blocksB64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint16Array(bytes.buffer);
}

async function open(entry) {
  if (!entry) return;
  S.entry = entry;
  renderList();
  busy(`Loading ${entry.name}…`);
  const t0 = performance.now();
  const paths = entry.building ? [entry.building, entry.terrain] : [entry.path];
  const parts = await Promise.all(paths.map(p => getJSON('/api/build?path=' + encodeURIComponent(p))));
  // one frame for both parts
  const lo = [0, 1, 2].map(k => Math.min(...parts.filter(p => p.count).map(p => p.origin[k])));
  const hi = [0, 1, 2].map(k => Math.max(...parts.filter(p => p.count).map(p => p.origin[k] + p.size[k])));
  if (!isFinite(lo[0])) { busy(); status(`"${entry.name}" is empty (a blueprint shrinks as it gets built).`); return; }
  const [w, h, d] = [0, 1, 2].map(k => hi[k] - lo[k]);
  const palette = [], lookup = new Map();
  const arrays = parts.map(() => new Int32Array(w * h * d).fill(-1));
  parts.forEach((p, pi) => {
    const ids = p.palette.map(s => { if (!lookup.has(s)) { lookup.set(s, palette.length); palette.push(s); } return lookup.get(s); });
    const flat = decode(p), [ox, oy, oz] = [0, 1, 2].map(k => p.origin[k] - lo[k]), a = arrays[pi];
    for (let i = 0; i < flat.length; i += 4) {
      a[((flat[i] + ox) * d + (flat[i + 2] + oz)) * h + flat[i + 1] + oy] = ids[flat[i + 3]];
    }
  });
  S.grid = { w, h, d, palette, bIdx: arrays[0], tIdx: arrays[1] || null, counts: parts.map(p => p.count) };

  // the building part's own vertical range drives the layer slider
  let yMin = h, yMax = 0;
  const b = S.grid.bIdx;
  for (let x = 0; x < w; x++) for (let z = 0; z < d; z++) {
    const base = (x * d + z) * h;
    for (let y = 0; y < h; y++) if (b[base + y] >= 0) { if (y < yMin) yMin = y; if (y > yMax) yMax = y; }
  }
  S.grid.yMin = yMin; S.grid.yMax = yMax;
  $('layer').min = yMin; $('layer').max = yMax; $('layer').value = yMax;
  $('onlyLayer').checked = false;
  $('dims').textContent = `${w} × ${d} × ${yMax - yMin + 1} tall`;

  for (const id of ['viewSec', 'matSec', 'sendSec']) $(id).hidden = false;
  $('empty').hidden = true;
  $('sent').hidden = true;
  $('sendName').value = entry.file.replace(/\.[^.]+$/, '');
  $('part').innerHTML = entry.building
    ? '<option value="building">Building only (the auto-builder places this on your ground)</option><option value="all">Building + its terrain</option>'
    : `<option value="all">${entry.file}</option>`;
  $('part').disabled = !entry.building;

  showMaterials();
  await rebuild(true);
  const n = S.grid.counts[0];
  status(`${entry.name}: ${fmt(n)} blocks to build${S.grid.tIdx ? `, on ${fmt(S.grid.counts[1])} blocks of terrain` : ''}.`
    + `\nLoaded in ${Math.round(performance.now() - t0)} ms.`);
  busy();
}

// ------------------------------------------------------------------------------- meshing
function viewGrid() {
  const g = S.grid, cut = +$('layer').value, only = $('onlyLayer').checked, terrain = !!g.tIdx;
  return {
    w: g.w, h: g.h, d: g.d, palette: g.palette,
    get(x, y, z) {
      if (x < 0 || y < 0 || z < 0 || x >= g.w || y >= g.h || z >= g.d || y > cut) return -1;
      const i = (x * g.d + z) * g.h + y;
      const b = g.bIdx[i];
      if (b >= 0) return only && y !== cut ? -1 : b;
      return terrain && !only ? g.tIdx[i] : -1;
    },
    isDesign() { return false; },
  };
}

let building = false, again = false;
async function rebuild(reframe) {
  if (!S.grid) return;
  if (building) { again = true; return; }
  building = true;
  try {
    const meshes = await buildMeshes(viewGrid(), {});
    if (S.meshes) for (const m of [S.meshes.solid, S.meshes.translucent]) { scene.remove(m); m.geometry.dispose(); }
    S.meshes = meshes;
    scene.add(meshes.solid, meshes.translucent);
    const g = S.grid, showGround = !g.tIdx || $('onlyLayer').checked;
    const span = Math.max(g.w, g.d) * 3 + 64;
    ground.scale.set(span, span, 1);
    ground.position.set(g.w / 2, (showGround && !g.tIdx ? g.yMin : 0) - 0.01, g.d / 2);
    ground.visible = showGround && !$('onlyLayer').checked;
    const cut = +$('layer').value, partial = cut < g.yMax || $('onlyLayer').checked;
    layerBox.box.set(new THREE.Vector3(0, cut, 0), new THREE.Vector3(g.w, cut + 1, g.d));
    layerBox.visible = partial;
    $('layerVal').textContent = cut >= g.yMax && !$('onlyLayer').checked
      ? `all ${g.yMax - g.yMin + 1}` : `layer ${cut - g.yMin + 1} of ${g.yMax - g.yMin + 1}`;
    if (reframe) frame();
  } finally {
    building = false;
    if (again) { again = false; rebuild(); }
  }
}

// ------------------------------------------------------------------------------- camera
function frame() {
  const g = S.grid;
  if (!g) return;
  const c = new THREE.Vector3(g.w / 2, (g.yMin + g.yMax) / 2, g.d / 2);
  const r = Math.max(g.w, g.d, g.yMax - g.yMin) * 0.9 + 10;
  controls.target.copy(c);
  const off = [0.9, 0.75, 1.1];
  camera.position.copy(c).add(new THREE.Vector3(off[0] * r, off[1] * r, off[2] * r));
  controls.update();
}

// ------------------------------------------------------------------------------- materials
// What you need in your inventory to place a block state (null: nothing - air, the top half of a door...).
function itemFor(state) {
  const name = state.split('[')[0].replace('minecraft:', '');
  const props = Object.fromEntries((state.match(/\[(.*)\]/)?.[1] || '').split(',').filter(Boolean).map(kv => kv.split('=')));
  if (/^(air|cave_air|void_air|structure_void|piston_head|moving_piston|fire|soul_fire|bubble_column)$/.test(name)) return [];
  if (props.half === 'upper' || props.part === 'head') return [];          // doors, tall plants, beds: one item
  if (name === 'water') return props.level === '0' || !props.level ? [['water_bucket', 1]] : [];
  if (name === 'lava') return props.level === '0' || !props.level ? [['lava_bucket', 1]] : [];
  if (name.startsWith('potted_')) return [['flower_pot', 1], [name.slice(7), 1]];
  let item = name
    .replace(/^(soul_|redstone_)?wall_torch$/, (m, p) => (p || '') + 'torch')
    .replace(/_wall_hanging_sign$/, '_hanging_sign').replace(/_wall_sign$/, '_sign').replace(/_wall_banner$/, '_banner')
    .replace(/_wall_head$/, '_head').replace(/_wall_skull$/, '_skull').replace(/_wall_fan$/, '_fan')
    .replace(/^dirt_path$|^farmland$/, 'dirt').replace(/^tall_seagrass$/, 'seagrass');
  let n = 1;
  if (name.endsWith('_slab') && props.type === 'double') n = 2;
  if (props.candles) n = +props.candles;
  if (props.pickles) n = +props.pickles;
  if (name === 'snow' && props.layers) n = +props.layers;
  return [[item, n]];
}

const stackSize = item => /(_sign|_banner|ender_pearl|snowball|egg)$/.test(item) ? 16 : /_bucket$/.test(item) ? 1 : 64;
const pretty = item => item.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());

function materials() {
  const g = S.grid, counts = new Map(), perState = new Map();
  for (const id of g.bIdx) if (id >= 0) perState.set(id, (perState.get(id) || 0) + 1);
  for (const [id, n] of perState) for (const [item, k] of itemFor(g.palette[id])) counts.set(item, (counts.get(item) || 0) + n * k);
  return [...counts].sort((a, b) => b[1] - a[1]);
}

function stacksText(item, n) {
  const s = stackSize(item);
  if (s === 1 || n < s) return '';
  const full = Math.floor(n / s), rest = n % s;
  return `${full} st${rest ? ' + ' + rest : ''}`;
}

function showMaterials() {
  const list = materials();
  S.mats = list;
  const total = list.reduce((a, [, n]) => a + n, 0);
  const slots = list.reduce((a, [item, n]) => a + Math.ceil(n / stackSize(item)), 0);
  $('matTotal').textContent = `${list.length} kinds · ${Math.ceil(slots / 27)} shulker${Math.ceil(slots / 27) === 1 ? '' : 's'}`;
  $('mats').innerHTML = list.map(([item, n]) =>
    `<tr><td>${pretty(item)}</td><td class="n">${fmt(n)}</td><td class="st">${stacksText(item, n)}</td></tr>`).join('')
    + `<tr><td><b>Total</b></td><td class="n"><b>${fmt(total)}</b></td><td class="st">${fmt(slots)} stacks</td></tr>`;
}

async function copyMats() {
  const text = `${S.entry.name} - materials\n` + S.mats.map(([item, n]) => {
    const st = stacksText(item, n);
    return `${pretty(item)}: ${fmt(n)}${st ? ` (${st})` : ''}`;
  }).join('\n');
  await navigator.clipboard.writeText(text);
  status('Materials list copied.');
}

// ------------------------------------------------------------------------------- send to game
async function sendToGame() {
  const e = S.entry, gd = S.gameDirs[$('gameDir').value];
  if (!e || !gd) return;
  const path = e.building && $('part').value === 'building' ? e.building : e.path;
  const res = await getJSON('/api/send', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path, gameDir: gd.path, name: $('sendName').value }),
  });
  $('cmd').textContent = res.command;
  $('sent').hidden = false;
  status(`Copied to ${gd.label}:\n${res.saved}\nThe build goes in with its corner at the block you look at; add 90/180/270 to rotate.`);
}

// ------------------------------------------------------------------------------- adding files
async function addFiles(files) {
  let last = null;
  try {
    for (const file of files) {
      busy(`Adding ${file.name}…`);
      last = (await getJSON('/api/upload?name=' + encodeURIComponent(file.name), { method: 'POST', body: file })).path;
    }
  } finally { busy(); }
  await loadLibrary(last);
}

async function picture() {
  renderer.render(scene, camera);
  const blob = await new Promise(r => renderer.domElement.toBlob(r, 'image/png'));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (S.entry?.name || 'build').replace(/\W+/g, '_') + '.png';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

// ------------------------------------------------------------------------------- wiring
const guard = fn => () => Promise.resolve().then(fn).catch(e => { console.error(e); busy(); status('Error: ' + e.message); });
let layerTimer = null;
$('layer').oninput = () => { clearTimeout(layerTimer); layerTimer = setTimeout(() => rebuild(), 60); };
$('onlyLayer').onchange = () => rebuild();
$('addFile').onclick = () => $('file').click();
$('file').onchange = e => { const f = [...e.target.files]; e.target.value = ''; if (f.length) guard(() => addFiles(f))(); };
$('shot').onclick = guard(picture);
$('copyMats').onclick = guard(copyMats);
$('send').onclick = guard(sendToGame);
$('copyCmd').onclick = guard(async () => { await navigator.clipboard.writeText($('cmd').textContent); status('Command copied.'); });
view.addEventListener('dragover', e => { e.preventDefault(); view.classList.add('dragging'); });
view.addEventListener('dragleave', () => view.classList.remove('dragging'));
view.addEventListener('drop', e => {
  e.preventDefault();
  view.classList.remove('dragging');
  const f = [...e.dataTransfer.files];
  if (f.length) guard(() => addFiles(f))();
});
// keyboard: up/down arrows step through layers
window.addEventListener('keydown', e => {
  if (!S.grid || e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
  if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    e.preventDefault();
    const l = $('layer');
    l.value = Math.max(+l.min, Math.min(+l.max, +l.value + (e.key === 'ArrowUp' ? 1 : -1)));
    l.oninput();
  }
});
guard(() => loadLibrary())();

window.studio = { S, open, rebuild, frame };  // for poking at from the console
