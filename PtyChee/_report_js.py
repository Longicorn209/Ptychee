"""
Author: Zeyu Wang
Date: December 2026
Description: "style sheet and JavaScript of the interactive HTML reports (plain HTML5 / ES6, no external resources)"
"""

REPORT_CSS = r'''
:root{--fg:#1d2330;--mut:#667085;--bd:#d8dde6;--bg:#f5f7fa;--card:#fff;--acc:#2f6fdb}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,"Microsoft YaHei",sans-serif;color:var(--fg);background:var(--bg)}
header{padding:18px 28px 10px;background:#1f2a44;color:#fff}
header h1{margin:0 0 6px;font-size:22px;font-weight:600}
header .meta{color:#c9d3e6;font-size:13px}
header .ok{color:#7ee2a8;font-weight:600}header .bad{color:#ff9b9b;font-weight:600}
nav#toc{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--bd);padding:6px 28px;font-size:13px;white-space:nowrap;overflow-x:auto}
nav#toc a{color:var(--acc);text-decoration:none;margin-right:14px}
nav#toc a.sec{font-weight:700;color:var(--fg)}
main{padding:0}
.card{background:var(--card);margin:16px 28px;padding:14px 18px;border:1px solid var(--bd);border-radius:8px}
.card h2{font-size:17px;margin:0 0 10px}
.card h3{font-size:15px;margin:0 0 8px}
.secthead{margin:26px 28px 0;font-size:19px;border-bottom:2px solid var(--fg);padding-bottom:4px}
table.kv{border-collapse:collapse;font-size:13px}
table.kv td,table.kv th{border-bottom:1px solid #eef0f4;padding:3px 14px 3px 0;vertical-align:top;text-align:left}
table.kv td:first-child{color:var(--mut);white-space:nowrap}
table.params tr.nondef td{font-weight:700;color:var(--fg)}
table.cmp tr.diff td{background:#fff3cd;font-weight:600}
.small{font-size:12px;color:var(--mut)}
.note{font-size:12px;color:var(--mut);margin:4px 0}
pre.log{max-height:520px;overflow:auto;background:#0f1522;color:#d6deeb;padding:10px;border-radius:6px;font-size:12px}
.row{display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start}
.pv{display:inline-block;vertical-align:top}
.pv .cap{font-weight:600;font-size:13px;margin:2px 0 4px}
.pv .bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;margin:3px 0;color:var(--mut)}
.pv .bar input[type=range]{width:140px}
.pv .bar input.num{width:76px;font-size:12px}
.pv .bar select,.pv .bar button,.pl .bar button{font-size:12px;padding:1px 6px}
.pv button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.pv canvas.main{display:block;background:#111;cursor:grab;border-radius:2px;touch-action:none}
.pv canvas.main.tool{cursor:crosshair}
.pv canvas.main.armed{outline:2px solid #4a90d9;outline-offset:1px}
.pv canvas.cbar{display:block;margin-top:3px}
.pv .ro{font:12px/1.3 Consolas,Menlo,monospace;color:var(--fg);min-height:16px;margin-top:2px;white-space:pre}
.pv .slab{font-size:12px;min-width:90px;display:inline-block;color:var(--fg)}
.pl{display:block}
.pl canvas{display:block;cursor:crosshair}
.pl .bar{font-size:12px;color:var(--mut);margin:2px 0;display:flex;gap:10px;align-items:center}
figure.fig{margin:0}
figure.fig img{max-width:100%;cursor:zoom-in;border:1px solid #eef0f4}
#lightbox{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:100;overflow:auto;cursor:zoom-out}
#lightbox img{display:block;margin:auto;max-width:96vw;max-height:96vh;margin-top:2vh}
#lightbox.natural img{max-width:none;max-height:none}
.secs{margin-top:6px}
.secs canvas{display:block;margin-top:2px;background:#111}
.picklab{font-size:13px;margin:4px 0;font-weight:600}
.cmpmode{font-size:12px;color:var(--mut)}
'''

REPORT_JS = r'''
(function(){
'use strict';
const P = JSON.parse(document.getElementById('ptychee-data').textContent);
const LUTS = JSON.parse(document.getElementById('ptychee-luts').textContent);
const COLORS = ['#1f77b4','#d62728','#2ca02c','#ff7f0e','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf'];
const DPR = window.devicePixelRatio || 1;
let ACTIVE = null;

function el(tag, attrs, ...kids){
  const e = document.createElement(tag);
  if (attrs) for (const k in attrs){
    if (k === 'class') e.className = attrs[k];
    else if (k === 'text') e.textContent = attrs[k];
    else if (k === 'html') e.innerHTML = attrs[k];
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]);
    else e.setAttribute(k, attrs[k]);
  }
  for (const c of kids) if (c !== null && c !== undefined) e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
  return e;
}
function fmt(v){
  if (v === null || v === undefined || !isFinite(v)) return 'NaN';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(3);
  return String(+v.toPrecision(5));
}
function b64bytes(s){
  const bin = atob(s), n = bin.length, u = new Uint8Array(n);
  for (let i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
  return u;
}
function decode(d, n, len){
  const q = new Uint16Array(b64bytes(d.b64).buffer), out = [];
  for (let k = 0; k < n; k++){
    const f = new Float32Array(len), lo = d.lo[k], sc = d.sc[k], o = k*len;
    for (let i = 0; i < len; i++){ const v = q[o+i]; f[i] = v === 65535 ? NaN : lo + v*sc; }
    out.push(f);
  }
  return out;
}
const lazyObs = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting){ lazyObs.unobserve(e.target); const f = e.target._init; e.target._init = null; if (f) f(); } }, {rootMargin:'800px'});
function lazy(div, f){ div._init = f; lazyObs.observe(div); }

// ------------------------------------------------------------------ links between viewers
const LINKS = {};
function linkAdd(g, v){ if (!g) return; (LINKS[g] = LINKS[g] || []).push(v); }
function linkPeers(v){ return v.o.link && LINKS[v.o.link] ? LINKS[v.o.link].filter(u => u !== v) : []; }

// ------------------------------------------------------------------ image viewer
// ------------------------------------------------------------------ PNG export (canvas only)
function itemTitle(node){ const s = node && node.closest('section'); const h = s && s.querySelector('h3, h2'); return h ? h.textContent.trim() : document.title; }
function safeName(s){ return (s || 'image').replace(/[\\/:*?"<>|\s]+/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '').slice(0, 90) || 'image'; }
function savePNG(canvases, title, name){
  canvases = canvases.filter(c => c && c.width > 0 && c.height > 0 && c.offsetParent !== null);
  if (!canvases.length) return;
  const pad = Math.round(8*DPR), th = title ? Math.round(22*DPR) : 0, W = Math.max(...canvases.map(c => c.width));
  const out = document.createElement('canvas'); out.width = W + 2*pad; out.height = canvases.reduce((a, c) => a + c.height + pad, pad + th);
  const g = out.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, out.width, out.height);
  if (title){ g.fillStyle = '#222'; g.font = Math.round(13*DPR) + 'px sans-serif'; g.textBaseline = 'top'; g.fillText(title, pad, pad); }
  let y = pad + th; for (const c of canvases){ g.drawImage(c, pad, y); y += c.height + pad; }
  try {
    out.toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = safeName(name || title) + '.png'; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000); }, 'image/png');
  } catch (e){ alert('The browser does not allow saving this view (images of a light report opened from disk). The slice images are in the report_files folder next to the report.'); }
}
function saveBtn(onclick){ return el('button', {text:'save PNG', title:'save the current view as a PNG image', onclick}); }

class Viewer {
  constructor(box, o){
    this.o = o; this.n = o.n; this.w = o.w; this.h = o.h; this.k = 0;
    this.data = o.slices || null; this.srcs = o.srcs || null;
    this.second = o.second || null; this.secondSrcs = o.secondSrcs || null;
    this.cmap = o.cmap || 'gray'; this.tf = o.transform || 'linear';
    this.win = o.win ? o.win.slice() : null;
    this.wins = o.wins ? o.wins.map(w => w.slice()) : null;
    this.view = {cx: this.w/2, cy: this.h/2, z: 1};
    this.line = null; this.secPt = null; this.tool = null;
    this.cmpMode = this.second || this.secondSrcs ? 'swipe' : null; this.swipe = 0.5; this.blinkB = false;
    this.imgs = []; this.imgsB = [];
    const root = this.root = el('div', {class:'pv'});
    box.appendChild(root);
    if (o.title) root.appendChild(el('div', {class:'cap', text:o.title}));
    // sizing
    const maxW = o.maxW || 520, maxH = o.maxH || 560;
    const avail = box.clientWidth >= 300 ? box.clientWidth - 4 : Math.min(maxW, window.innerWidth - 80);   // flex items are still empty (narrow) when the viewer is built
    let dw = Math.min(maxW, Math.max(160, avail));
    let base = dw / this.w, dh = Math.round(this.h*base);
    if (dh > maxH){ dh = maxH; base = dh/this.h; dw = Math.round(this.w*base); }
    this.dw = dw; this.dh = dh; this.base = base;
    root.style.maxWidth = Math.max(dw, 340) + 'px';          // the control bars wrap instead of widening the viewer (side-by-side layouts)
    // slice bar
    if (this.n > 1 && !o.hideSlider){
      const bar = el('div', {class:'bar'});
      this.slider = el('input', {type:'range', min:0, max:this.n-1, value:0, step:1});
      this.slider.addEventListener('input', () => this.setSlice(+this.slider.value));
      this.slab = el('span', {class:'slab'});
      this.playBtn = el('button', {text:'▶', title:'play / pause'});
      this.playBtn.addEventListener('click', () => this.togglePlay());
      bar.append(el('button', {text:'◀', onclick:() => this.setSlice(this.k-1)}), this.slider, el('button', {text:'▶', onclick:() => this.setSlice(this.k+1)}), this.playBtn, this.slab);
      root.appendChild(bar);
    }
    // display bar
    const bar2 = el('div', {class:'bar'});
    if (this.data){
      this.cmSel = el('select');
      for (const name of Object.keys(LUTS)) this.cmSel.appendChild(el('option', {value:name, text:name}));
      this.cmSel.value = this.cmap;
      this.cmSel.addEventListener('change', () => { this.cmap = this.cmSel.value; this.redraw(); this.pushDisplay(); });
      this.tfSel = el('select');
      for (const t of ['linear','sqrt','log']) this.tfSel.appendChild(el('option', {value:t, text:t}));
      this.tfSel.value = this.tf;
      this.tfSel.addEventListener('change', () => { this.tf = this.tfSel.value; this._eps = null; this.autoWin(); this.redraw(); this.pushDisplay(); });
      this.loIn = el('input', {class:'num', type:'number', step:'any', title:'display minimum'});
      this.hiIn = el('input', {class:'num', type:'number', step:'any', title:'display maximum'});
      const onWin = () => { const a = parseFloat(this.loIn.value), b = parseFloat(this.hiIn.value); if (isFinite(a) && isFinite(b) && b > a){ this.win = [a, b]; if (this.wins) this.wins[this.k] = [a, b]; this.redraw(); this.pushDisplay(); } };
      this.loIn.addEventListener('change', onWin); this.hiIn.addEventListener('change', onWin);
      bar2.append(this.cmSel, this.tfSel, 'min', this.loIn, 'max', this.hiIn,
        el('button', {text:'auto', title:'0.1 - 99.9 % of all values', onclick:() => { this.autoWin(); this.redraw(); this.pushDisplay(); }}),
        el('button', {text:'full', title:'full value range', onclick:() => { this.autoWin(0, 100); this.redraw(); this.pushDisplay(); }}));
      this.profBtn = el('button', {text:'profile', title:'drag a line on the image to plot its profile'});
      this.profBtn.addEventListener('click', () => this.setTool(this.tool === 'profile' ? null : 'profile'));
      bar2.appendChild(this.profBtn);
      if (o.sections){
        this.secBtn = el('button', {text:'XZ/YZ', title:'click on the image to show the depth sections through that point'});
        this.secBtn.addEventListener('click', () => this.setTool(this.tool === 'sections' ? null : 'sections'));
        bar2.appendChild(this.secBtn);
      }
    }
    if (this.cmpMode){
      this.cmpSel = el('select');
      for (const m of ['swipe','blink']) this.cmpSel.appendChild(el('option', {value:m, text:m}));
      this.cmpSel.addEventListener('change', () => { this.cmpMode = this.cmpSel.value; this.setBlink(); this.redraw(); });
      this.swipeIn = el('input', {type:'range', min:0, max:1000, value:500});
      this.swipeIn.addEventListener('input', () => { this.swipe = this.swipeIn.value/1000; this.redraw(); });
      bar2.append(el('span', {class:'cmpmode', text:'compare'}), this.cmpSel, this.swipeIn);
    }
    bar2.appendChild(el('button', {text:'reset view', onclick:() => { this.view = {cx:this.w/2, cy:this.h/2, z:1}; this.redraw(); this.pushView(); }}));
    bar2.appendChild(saveBtn(() => this.savePNG()));
    root.appendChild(bar2);
    // canvas
    const c = this.canvas = el('canvas', {class:'main'});
    c.style.width = dw + 'px'; c.style.height = dh + 'px';
    c.width = Math.round(dw*DPR); c.height = Math.round(dh*DPR);
    root.appendChild(c);
    this.ctx = c.getContext('2d');
    if (this.data){
      this.cbar = el('canvas', {class:'cbar'});
      this.cbar.style.width = dw + 'px'; this.cbar.style.height = '26px';
      this.cbar.width = Math.round(dw*DPR); this.cbar.height = Math.round(26*DPR);
      root.appendChild(this.cbar);
    }
    this.ro = el('div', {class:'ro', text:' '});
    root.appendChild(this.ro);
    if (o.note) root.appendChild(el('div', {class:'note', text:o.note}));
    this.profBox = el('div'); root.appendChild(this.profBox);
    this.secBox = el('div', {class:'secs'}); root.appendChild(this.secBox);
    // offscreen buffers
    this.off = document.createElement('canvas'); this.off.width = this.w; this.off.height = this.h;
    this.offCtx = this.off.getContext('2d'); this.imgData = this.offCtx.createImageData(this.w, this.h);
    if (this.second){ this.offB = document.createElement('canvas'); this.offB.width = this.w; this.offB.height = this.h; this.offBCtx = this.offB.getContext('2d'); this.imgDataB = this.offBCtx.createImageData(this.w, this.h); }
    if (this.srcs) this.imgs = this.srcs.map(s => { const im = new Image(); im.onload = () => { if (im === this.imgs[this.k]) this.redraw(); }; im.src = s; return im; });
    if (this.secondSrcs) this.imgsB = this.secondSrcs.map(s => { const im = new Image(); im.onload = () => this.redraw(); im.src = s; return im; });
    if (this.data && !this.win) this.autoWin();
    this.bindEvents();
    linkAdd(o.link, this);
    this.updateInputs();
    this.redraw();
    if (this.cmpMode) this.setBlink();
  }
  tfv(v){
    if (this.tf === 'log'){ if (this._eps === null || this._eps === undefined) this._eps = this.posEps(); return Math.log10(Math.max(v, this._eps)); }
    if (this.tf === 'sqrt') return Math.sqrt(Math.max(v, 0));
    return v;
  }
  posEps(){ let m = 0; for (const d of this.data){ for (let i = 0; i < d.length; i += 7) if (d[i] > m) m = d[i]; } return m > 0 ? m*1e-6 : 1e-12; }
  autoWin(p0, p1){
    if (!this.data) return;
    p0 = p0 === undefined ? 0.1 : p0; p1 = p1 === undefined ? 99.9 : p1;
    const all = this.wins ? [this.data[this.k]].concat(this.second ? [this.second[this.k]] : []) : (this.second ? this.data.concat(this.second) : this.data);
    let total = 0; for (const d of all) total += d.length;
    const step = Math.max(1, Math.floor(total / 400000)), vals = [];
    for (const d of all) for (let i = 0; i < d.length; i += step){ const v = d[i]; if (v === v) vals.push(this.tfv(v)); }
    if (!vals.length){ this.win = [0, 1]; return; }
    vals.sort((a, b) => a - b);
    let lo = vals[Math.min(vals.length-1, Math.floor(p0/100*(vals.length-1)))], hi = vals[Math.min(vals.length-1, Math.ceil(p1/100*(vals.length-1)))];
    if (this.o.symmetric && this.tf === 'linear'){ const m = Math.max(Math.abs(lo), Math.abs(hi), 1e-30); lo = -m; hi = m; }
    if (!(hi > lo)) hi = lo + 1e-12;
    this.win = [lo, hi]; if (this.wins) this.wins[this.k] = this.win.slice(); this.updateInputs();
  }
  updateInputs(){ if (this.loIn && this.win){ this.loIn.value = +this.win[0].toPrecision(5); this.hiIn.value = +this.win[1].toPrecision(5); } }
  setData(slices){ this.data = slices; this._eps = null; this.autoWin(); this.redraw(); }
  setSlice(k, silent){
    if (this.n <= 1) return;
    k = (k % this.n + this.n) % this.n;
    if (this.wins){ this.wins[this.k] = this.win.slice(); this.k = k; this.win = this.wins[k].slice(); this.updateInputs(); }
    this.k = k;
    if (this.slider) this.slider.value = k;
    this.redraw();
    if (this.line) this.updateProfile();
    if (this.secPt) this.drawSections();
    if (!silent) for (const u of linkPeers(this)) if (u.n === this.n) u.setSlice(k, true);
    if (this.o.onSlice && !silent) this.o.onSlice(k);
  }
  togglePlay(){
    if (this.timer){ clearInterval(this.timer); this.timer = null; this.playBtn.textContent = '▶'; return; }
    this.playBtn.textContent = '❚❚';
    this.timer = setInterval(() => this.setSlice(this.k + 1), Math.max(60, 3000/this.n));
  }
  setBlink(){
    if (this.blinkTimer){ clearInterval(this.blinkTimer); this.blinkTimer = null; }
    if (this.cmpMode === 'blink') this.blinkTimer = setInterval(() => { this.blinkB = !this.blinkB; this.redraw(); }, 700);
  }
  setTool(t){
    this.tool = t;
    if (this.profBtn) this.profBtn.classList.toggle('on', t === 'profile');
    if (this.secBtn) this.secBtn.classList.toggle('on', t === 'sections');
    this.canvas.classList.toggle('tool', !!t);
  }
  pushView(){ for (const u of linkPeers(this)){ u.view = {cx: this.view.cx/this.w*u.w, cy: this.view.cy/this.h*u.h, z: this.view.z}; u.redraw(); } }
  pushDisplay(){
    if (!this.o.linkDisplay) return;
    for (const u of linkPeers(this)) if (u.data && u.o.linkDisplay){ u.cmap = this.cmap; u.tf = this.tf; u._eps = this._eps; u.win = this.win.slice(); if (u.cmSel){ u.cmSel.value = u.cmap; u.tfSel.value = u.tf; } u.updateInputs(); u.redraw(); }
  }
  scale(){ return this.base*this.view.z; }
  toImg(sx, sy){ const s = this.scale(); return [(sx - this.dw/2)/s + this.view.cx, (sy - this.dh/2)/s + this.view.cy]; }
  toScr(ix, iy){ const s = this.scale(); return [(ix - this.view.cx)*s + this.dw/2, (iy - this.view.cy)*s + this.dh/2]; }
  render(slice, imgData, ctx){
    const lut = LUTS[this.cmap], d = slice, px = imgData.data, lo = this.win[0], span = this.win[1] - this.win[0];
    const tf = this.tf;
    for (let i = 0, j = 0; i < d.length; i++, j += 4){
      let v = d[i];
      if (v !== v){ px[j] = 40; px[j+1] = 40; px[j+2] = 40; px[j+3] = 255; continue; }
      if (tf !== 'linear') v = this.tfv(v);
      let t = Math.round((v - lo)/span*255); t = t < 0 ? 0 : (t > 255 ? 255 : t);
      px[j] = lut[3*t]; px[j+1] = lut[3*t+1]; px[j+2] = lut[3*t+2]; px[j+3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }
  redraw(){
    const ctx = this.ctx, s = this.scale();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#111'; ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    let srcA = null, srcB = null;
    if (this.data){ this.render(this.data[this.k], this.imgData, this.offCtx); srcA = this.off; }
    else if (this.imgs.length && this.imgs[this.k].complete) srcA = this.imgs[this.k];
    if (this.second){ this.render(this.second[this.k], this.imgDataB, this.offBCtx); srcB = this.offB; }
    else if (this.imgsB.length && this.imgsB[this.k] && this.imgsB[this.k].complete) srcB = this.imgsB[this.k];
    const T = [DPR*s, 0, 0, DPR*s, DPR*(this.dw/2 - this.view.cx*s), DPR*(this.dh/2 - this.view.cy*s)];
    ctx.setTransform(...T); ctx.imageSmoothingEnabled = false;
    if (this.cmpMode && srcB){
      if (this.cmpMode === 'blink'){ ctx.drawImage(this.blinkB ? srcB : srcA, 0, 0); }
      else {
        ctx.drawImage(srcA, 0, 0);
        const xs = this.swipe*this.dw;
        ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.beginPath(); ctx.rect(xs*DPR, 0, this.canvas.width, this.canvas.height); ctx.clip();
        ctx.setTransform(...T); ctx.drawImage(srcB, 0, 0); ctx.restore();
      }
    } else if (srcA) ctx.drawImage(srcA, 0, 0);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    if (this.cmpMode && srcB){
      const L = P.labels || ['A', 'B'];
      ctx.font = 'bold 13px sans-serif'; ctx.fillStyle = '#ffeb3b';
      if (this.cmpMode === 'blink') ctx.fillText(this.blinkB ? L[1] : L[0], 8, 18);
      else { const xs = this.swipe*this.dw; ctx.fillText(L[0], 8, 18); ctx.fillText(L[1], Math.min(this.dw - 20, xs + 6), 18); ctx.strokeStyle = '#ffeb3b'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(xs, 0); ctx.lineTo(xs, this.dh); ctx.stroke(); }
    }
    if (this.line){
      const a = this.toScr(this.line[0], this.line[1]), b = this.toScr(this.line[2], this.line[3]);
      ctx.strokeStyle = '#ffeb3b'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      ctx.fillStyle = '#ffeb3b'; ctx.beginPath(); ctx.arc(a[0], a[1], 3, 0, 7); ctx.fill();
    }
    if (this.secPt){
      const p = this.toScr(this.secPt[0] + 0.5, this.secPt[1] + 0.5);
      ctx.strokeStyle = 'rgba(255,80,80,.9)'; ctx.lineWidth = 1; ctx.beginPath();
      ctx.moveTo(0, p[1]); ctx.lineTo(this.dw, p[1]); ctx.moveTo(p[0], 0); ctx.lineTo(p[0], this.dh); ctx.stroke();
    }
    if (this.o.overlay) this.o.overlay(ctx, (x, y) => this.toScr(x, y), this.scale());
    if (this.slab) this.slab.textContent = (this.o.labels ? this.o.labels[this.k] : (this.k + 1)) + '  (' + (this.k + 1) + '/' + this.n + ')';
    this.drawCbar();
  }
  savePNG(){
    const head = this.o.title || itemTitle(this.root), lab = this.n > 1 ? (this.o.labels ? this.o.labels[this.k] : 'slice ' + (this.k + 1)) : '';
    const title = head + (lab ? ' - ' + lab : '');
    savePNG([this.canvas, this.cbar, ...this.profBox.querySelectorAll('canvas'), ...this.secBox.querySelectorAll('canvas')], title);
  }
  drawCbar(){
    if (!this.cbar) return;
    const c = this.cbar.getContext('2d'), W = this.dw, lut = LUTS[this.cmap];
    c.setTransform(DPR, 0, 0, DPR, 0, 0); c.clearRect(0, 0, W, 26);
    for (let i = 0; i < 256; i++){ c.fillStyle = 'rgb(' + lut[3*i] + ',' + lut[3*i+1] + ',' + lut[3*i+2] + ')'; c.fillRect(i/256*W, 0, W/256 + 1, 10); }
    c.fillStyle = '#333'; c.font = '11px sans-serif';
    const u = (this.o.unit ? ' ' + this.o.unit : '') + (this.tf !== 'linear' ? ' (' + this.tf + ')' : '');
    c.textAlign = 'left'; c.fillText(fmt(this.win[0]), 0, 22);
    c.textAlign = 'right'; c.fillText(fmt(this.win[1]) + u, W, 22);
    c.textAlign = 'center'; c.fillText(fmt((this.win[0] + this.win[1])/2), W/2, 22);
  }
  value(ix, iy){
    if (!this.data || ix < 0 || iy < 0 || ix >= this.w || iy >= this.h) return null;
    return this.data[this.k][Math.floor(iy)*this.w + Math.floor(ix)];
  }
  readout(ix, iy){
    if (ix < 0 || iy < 0 || ix >= this.w || iy >= this.h){ this.ro.textContent = ' '; return; }
    const x = Math.floor(ix), y = Math.floor(iy);
    let t = 'x ' + x + '  y ' + y;
    if (this.o.readoutExtra){ const ex = this.o.readoutExtra(x, y); if (ex) t += ex; }
    if (this.o.pixelSize) t += '  (' + fmt(ix*this.o.pixelSize) + ', ' + fmt(iy*this.o.pixelSize) + ' ' + this.o.pixelUnit + ')';
    const v = this.value(ix, iy);
    if (v !== null) t += '   value ' + fmt(v) + (this.o.unit ? ' ' + this.o.unit : '');
    if (this.second){ const vb = this.second[this.k][y*this.w + x]; t += '   B ' + fmt(vb); }
    this.ro.textContent = t;
  }
  bindEvents(){
    const c = this.canvas;
    let drag = null;
    const pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let armed = false;           // the wheel zooms only after a click into the image (or with Ctrl / Shift), otherwise it scrolls the page
    c.addEventListener('wheel', e => {
      if (!(armed || e.ctrlKey || e.shiftKey)) return;
      e.preventDefault();
      const [sx, sy] = pos(e), [ix, iy] = this.toImg(sx, sy);
      const z = Math.min(64, Math.max(0.5, this.view.z*(e.deltaY < 0 ? 1.25 : 0.8)));
      this.view.z = z; const s = this.scale();
      this.view.cx = ix - (sx - this.dw/2)/s; this.view.cy = iy - (sy - this.dh/2)/s;
      this.redraw(); this.pushView();
    }, {passive:false});
    c.addEventListener('mousedown', e => {
      const [sx, sy] = pos(e), [ix, iy] = this.toImg(sx, sy);
      armed = true; c.classList.add('armed');
      drag = {sx, sy, ix, iy, cx: this.view.cx, cy: this.view.cy, moved: false, tool: this.tool};
      if (this.tool === 'profile'){ this.line = [ix, iy, ix, iy]; }
      if (this.tool === 'sections'){ this.setSecPt(ix, iy); }
      e.preventDefault();
    });
    window.addEventListener('mousemove', e => {
      if (!drag) return;
      const [sx, sy] = pos(e);
      if (Math.abs(sx - drag.sx) + Math.abs(sy - drag.sy) > 3) drag.moved = true;
      if (drag.tool === 'profile'){ const [ix, iy] = this.toImg(sx, sy); this.line[2] = ix; this.line[3] = iy; this.redraw(); this.updateProfile(); for (const u of linkPeers(this)) if (u.data){ u.line = [this.line[0]/this.w*u.w, this.line[1]/this.h*u.h, ix/this.w*u.w, iy/this.h*u.h]; u.redraw(); u.updateProfile(); } }
      else if (drag.tool === 'sections'){ const [ix, iy] = this.toImg(sx, sy); this.setSecPt(ix, iy); }
      else { const s = this.scale(); this.view.cx = drag.cx - (sx - drag.sx)/s; this.view.cy = drag.cy - (sy - drag.sy)/s; this.redraw(); this.pushView(); }
    });
    window.addEventListener('mouseup', e => {
      if (!drag) return;
      const d = drag; drag = null;
      if (!d.moved && !d.tool && this.o.onClick) this.o.onClick(d.ix, d.iy, e);
    });
    c.addEventListener('mousemove', e => { const [sx, sy] = pos(e), [ix, iy] = this.toImg(sx, sy); this.readout(ix, iy); });
    c.addEventListener('mouseenter', () => { ACTIVE = this; });
    c.addEventListener('mouseleave', () => { this.ro.textContent = ' '; armed = false; c.classList.remove('armed'); });
    c.addEventListener('dblclick', () => { this.view = {cx: this.w/2, cy: this.h/2, z: 1}; this.redraw(); this.pushView(); });
  }
  sample(x, y){
    const d = this.data[this.k], w = this.w, h = this.h;
    x -= 0.5; y -= 0.5;
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    const g = (i, j) => d[Math.min(h-1, Math.max(0, j))*w + Math.min(w-1, Math.max(0, i))];
    return (1-fy)*((1-fx)*g(x0, y0) + fx*g(x0+1, y0)) + fy*((1-fx)*g(x0, y0+1) + fx*g(x0+1, y0+1));
  }
  updateProfile(){
    if (!this.data || !this.line) return;
    const [x0, y0, x1, y1] = this.line, L = Math.hypot(x1 - x0, y1 - y0), n = Math.max(2, Math.ceil(L*2) + 1);
    const xs = [], ys = [], ps = this.o.pixelSize || 1;
    for (let i = 0; i < n; i++){ const t = i/(n-1); xs.push(t*L*ps); ys.push(this.sample(x0 + t*(x1 - x0), y0 + t*(y1 - y0))); }
    const ser = [{name: (this.o.labels ? this.o.labels[this.k] : 'profile'), x: xs, y: ys}];
    if (!this.prof){ this.prof = new Plot(this.profBox, {series: ser, xlabel: 'distance (' + (this.o.pixelSize ? this.o.pixelUnit : 'px') + ')', ylabel: this.o.unit || 'value', height: 170, width: this.dw}); }
    else this.prof.setSeries(ser);
  }
  setSecPt(ix, iy){
    if (ix < 0 || iy < 0 || ix >= this.w || iy >= this.h) return;
    this.secPt = [Math.floor(ix), Math.floor(iy)]; this.redraw(); this.drawSections();
  }
  drawSections(){
    if (!this.data || !this.secPt) return;
    const n = this.n, w = this.w, h = this.h, [px, py] = this.secPt;
    let ratio = (this.o.zspacing && this.o.pixelSize) ? this.o.zspacing/this.o.pixelSize : 1;
    let rowH = Math.max(1, Math.min(40, ratio*this.base));
    rowH = Math.max(1, Math.min(rowH, 520/n));
    if (!this.secXZ){
      this.secLabXZ = el('div', {class:'small'}); this.secXZ = el('canvas');
      this.secLabYZ = el('div', {class:'small'}); this.secYZ = el('canvas');
      this.secBox.append(this.secLabXZ, this.secXZ, this.secLabYZ, this.secYZ);
    }
    const draw = (cv, cols, get, dispW) => {
      const off = document.createElement('canvas'); off.width = cols; off.height = n;
      const oc = off.getContext('2d'), id = oc.createImageData(cols, n), lut = LUTS[this.cmap], lo = this.win[0], span = this.win[1] - this.win[0];
      for (let k = 0; k < n; k++) for (let i = 0; i < cols; i++){
        let v = get(k, i), j = 4*(k*cols + i);
        if (v !== v){ id.data[j+3] = 255; continue; }
        v = this.tfv(v); let t = Math.round((v - lo)/span*255); t = t < 0 ? 0 : (t > 255 ? 255 : t);
        id.data[j] = lut[3*t]; id.data[j+1] = lut[3*t+1]; id.data[j+2] = lut[3*t+2]; id.data[j+3] = 255;
      }
      oc.putImageData(id, 0, 0);
      const H = Math.max(1, Math.round(n*rowH));
      cv.style.width = dispW + 'px'; cv.style.height = H + 'px'; cv.width = Math.round(dispW*DPR); cv.height = Math.round(H*DPR);
      const c = cv.getContext('2d'); c.imageSmoothingEnabled = false; c.drawImage(off, 0, 0, cv.width, cv.height);
      c.strokeStyle = 'rgba(255,80,80,.9)'; c.lineWidth = DPR; const yk = (this.k + 0.5)*rowH*DPR;
      c.beginPath(); c.moveTo(0, yk); c.lineTo(cv.width, yk); c.stroke();
    };
    const D = this.data;
    draw(this.secXZ, w, (k, i) => D[k][py*w + i], this.dw);
    draw(this.secYZ, h, (k, i) => D[k][i*w + px], Math.round(h*this.base));
    const zl = this.o.zspacing ? (' · depth step ' + fmt(this.o.zspacing) + ' ' + this.o.pixelUnit) : '';
    this.secLabXZ.textContent = 'XZ section at y = ' + py + ' (depth downwards' + zl + ', red: current slice)';
    this.secLabYZ.textContent = 'YZ section at x = ' + px + ' (horizontal axis = y)';
  }
}
document.addEventListener('keydown', e => {
  if (!ACTIVE || e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown'){ ACTIVE.setSlice(ACTIVE.k + 1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp'){ ACTIVE.setSlice(ACTIVE.k - 1); e.preventDefault(); }
  else if (e.key === 'b' && ACTIVE.cmpMode){ ACTIVE.blinkB = !ACTIVE.blinkB; if (ACTIVE.cmpMode !== 'blink'){ ACTIVE.cmpMode = 'blink'; ACTIVE.cmpSel.value = 'blink'; } ACTIVE.redraw(); }
});

// ------------------------------------------------------------------ line plot
function niceTicks(lo, hi, n){
  const span = hi - lo; if (!(span > 0)) return [lo];
  const step0 = span/n, mag = Math.pow(10, Math.floor(Math.log10(step0))), r = step0/mag;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10)*mag, out = [];
  for (let v = Math.ceil(lo/step)*step; v <= hi + step*1e-9; v += step) out.push(Math.abs(v) < step*1e-9 ? 0 : v);
  return out;
}
class Plot {
  constructor(box, o){
    this.o = o; this.logy = !!o.logy; this.zoom = null;
    const root = this.root = el('div', {class:'pl'});
    box.appendChild(root);
    const bar = el('div', {class:'bar'});
    this.logChk = el('input', {type:'checkbox'}); this.logChk.checked = this.logy;
    this.logChk.addEventListener('change', () => { this.logy = this.logChk.checked; this.zoom = null; this.draw(); });
    bar.append(el('label', {}, this.logChk, ' log y'), el('button', {text:'reset', onclick:() => { this.zoom = null; this.draw(); }}), saveBtn(() => savePNG([this.c], o.title || itemTitle(this.root))), el('span', {text:'drag: zoom · double click: reset'}));
    root.appendChild(bar);
    this.W = o.width || Math.min(900, Math.max(320, (box.clientWidth || 800) - 10)); this.H = o.height || 280;
    const c = this.c = el('canvas'); c.style.width = this.W + 'px'; c.style.height = this.H + 'px';
    c.width = Math.round(this.W*DPR); c.height = Math.round(this.H*DPR);
    root.appendChild(c);
    this.ctx = c.getContext('2d');
    this.setSeries(o.series);
    this.bind();
  }
  setSeries(series){ this.series = series; this.draw(); }
  yv(v){ return this.logy ? (v > 0 ? Math.log10(v) : null) : v; }
  ranges(){
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of this.series) for (let i = 0; i < s.x.length; i++){
      const x = s.x[i], y = this.yv(s.y[i]); if (x === null || y === null || y === undefined || !isFinite(y)) continue;
      if (this.zoom && (x < this.zoom[0] || x > this.zoom[1])) continue;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    if (this.zoom){ x0 = this.zoom[0]; x1 = this.zoom[1]; if (this.zoom.length > 2){ y0 = this.zoom[2]; y1 = this.zoom[3]; } }
    if (!isFinite(x0)){ x0 = 0; x1 = 1; y0 = 0; y1 = 1; }
    if (x1 <= x0) x1 = x0 + 1;
    if (y1 <= y0){ const d = Math.abs(y0)*0.1 || 1; y0 -= d; y1 += d; }
    const pad = (y1 - y0)*0.05; if (!(this.zoom && this.zoom.length > 2)){ y0 -= pad; y1 += pad; }
    return [x0, x1, y0, y1];
  }
  draw(){
    const c = this.ctx, W = this.W, H = this.H, L = 66, R = 14, T = 10, B = 38;
    c.setTransform(DPR, 0, 0, DPR, 0, 0); c.clearRect(0, 0, W, H);
    const [x0, x1, y0, y1] = this.rng = this.ranges();
    this.map = {L, R, T, B, x0, x1, y0, y1};
    const X = x => L + (x - x0)/(x1 - x0)*(W - L - R), Y = y => H - B - (y - y0)/(y1 - y0)*(H - T - B);
    c.strokeStyle = '#e6e9ef'; c.fillStyle = '#555'; c.font = '11px sans-serif'; c.lineWidth = 1;
    c.textAlign = 'center';
    for (const t of niceTicks(x0, x1, 7)){ const x = X(t); c.beginPath(); c.moveTo(x, T); c.lineTo(x, H - B); c.stroke(); c.fillText(fmt(t), x, H - B + 14); }
    c.textAlign = 'right';
    let yt = this.logy ? [] : niceTicks(y0, y1, 6);
    if (this.logy){ for (let d = Math.floor(y0); d <= Math.ceil(y1); d++){ if (d >= y0 && d <= y1) yt.push(d); } if (yt.length < 2) yt = niceTicks(y0, y1, 5); }
    for (const t of yt){ const y = Y(t); c.beginPath(); c.moveTo(L, y); c.lineTo(W - R, y); c.stroke(); c.fillText(this.logy ? fmt(Math.pow(10, t)) : fmt(t), L - 4, y + 4); }
    c.strokeStyle = '#999'; c.strokeRect(L, T, W - L - R, H - T - B);
    c.fillStyle = '#333'; c.textAlign = 'center'; c.fillText(this.o.xlabel || '', L + (W - L - R)/2, H - 6);
    c.save(); c.translate(12, T + (H - T - B)/2); c.rotate(-Math.PI/2); c.fillText(this.o.ylabel || '', 0, 0); c.restore();
    c.save(); c.beginPath(); c.rect(L, T, W - L - R, H - T - B); c.clip();
    for (const v of (this.o.vlines || [])){ const x = X(v.x); c.strokeStyle = '#888'; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x, T); c.lineTo(x, H - B); c.stroke(); c.setLineDash([]); c.fillStyle = '#777'; c.textAlign = 'left'; c.fillText(v.label, x + 3, T + 11); }
    this.series.forEach((s, si) => {
      c.strokeStyle = this.col(s, si); c.fillStyle = c.strokeStyle; c.lineWidth = 1.5;
      c.setLineDash(s.dash ? [6, 4] : []);
      c.beginPath(); let pen = false;
      for (let i = 0; i < s.x.length; i++){
        const y = this.yv(s.y[i]); if (s.x[i] === null || y === null || y === undefined || !isFinite(y)){ pen = false; continue; }
        const px = X(s.x[i]), py = Y(y);
        if (pen) c.lineTo(px, py); else { c.moveTo(px, py); pen = true; }
      }
      c.stroke(); c.setLineDash([]);
      if (this.o.markers) for (let i = 0; i < s.x.length; i++){ const y = this.yv(s.y[i]); if (y === null || !isFinite(y)) continue; c.beginPath(); c.arc(X(s.x[i]), Y(y), 2.2, 0, 7); c.fill(); }
    });
    c.restore();
    if (this.series.length > 10){
      c.font = '11px sans-serif'; c.textAlign = 'right'; c.fillStyle = '#555';
      c.fillText(this.series.length + ' curves, colour ' + this.series[0].name + ' (blue) → ' + this.series[this.series.length - 1].name + ' (red); hover: nearest curve', W - R - 4, T + 12);
    } else if (this.series.length > 1 || (this.series[0] && this.series[0].name && this.series[0].name !== 'profile')){
      c.font = '11px sans-serif'; c.textAlign = 'left'; let yy = T + 14;
      const lw = Math.max(...this.series.map(s => c.measureText(s.name).width)) + 30;
      c.fillStyle = 'rgba(255,255,255,.85)'; c.fillRect(W - R - lw - 4, T + 3, lw, this.series.length*14 + 4);
      this.series.forEach((s, si) => { c.strokeStyle = this.col(s, si); c.setLineDash(s.dash ? [6, 4] : []); c.beginPath(); c.moveTo(W - R - lw, yy - 4); c.lineTo(W - R - lw + 18, yy - 4); c.stroke(); c.setLineDash([]); c.fillStyle = '#333'; c.fillText(s.name, W - R - lw + 22, yy); yy += 14; });
    }
    if (this.hover !== undefined && this.hover !== null) this.drawHover();
    if (this.box){ c.fillStyle = 'rgba(47,111,219,.15)'; c.strokeStyle = '#2f6fdb'; const [a, b, e, f] = this.box; c.fillRect(Math.min(a, e), Math.min(b, f), Math.abs(e - a), Math.abs(f - b)); c.strokeRect(Math.min(a, e), Math.min(b, f), Math.abs(e - a), Math.abs(f - b)); }
  }
  col(s, si){ const n = this.series.length; return s.color || (n > 10 ? 'hsl(' + Math.round(230 - 230*si/(n - 1)) + ',75%,45%)' : COLORS[si % COLORS.length]); }
  drawHover(){
    const c = this.ctx, m = this.map, W = this.W, H = this.H, xv = this.hover;
    const X = x => m.L + (x - m.x0)/(m.x1 - m.x0)*(W - m.L - m.R), Y = y => H - m.B - (y - m.y0)/(m.y1 - m.y0)*(H - m.T - m.B);
    const lines = [];
    let only = -1;
    if (this.series.length > 10 && this.hoverY !== undefined){           // many curves: only the one nearest to the cursor
      let bd = Infinity;
      this.series.forEach((s, si) => { let b = -1, d0 = Infinity; for (let i = 0; i < s.x.length; i++){ if (s.x[i] === null || s.y[i] === null) continue; const d = Math.abs(s.x[i] - xv); if (d < d0){ d0 = d; b = i; } } if (b < 0) return; const y = this.yv(s.y[b]); if (y === null || !isFinite(y)) return; const d = Math.abs(Y(y) - this.hoverY); if (d < bd){ bd = d; only = si; } });
    }
    this.series.forEach((s, si) => {
      if (only >= 0 && si !== only) return;
      let best = -1, bd = Infinity;
      for (let i = 0; i < s.x.length; i++){ if (s.x[i] === null || s.y[i] === null) continue; const d = Math.abs(s.x[i] - xv); if (d < bd){ bd = d; best = i; } }
      if (best < 0) return;
      const y = this.yv(s.y[best]);
      if (y !== null && isFinite(y)){ c.fillStyle = this.col(s, si); c.beginPath(); c.arc(X(s.x[best]), Y(y), 3.5, 0, 7); c.fill(); }
      lines.push(s.name + ': x ' + fmt(s.x[best]) + '  y ' + fmt(s.y[best]));
    });
    c.strokeStyle = 'rgba(0,0,0,.35)'; c.beginPath(); c.moveTo(X(xv), m.T); c.lineTo(X(xv), H - m.B); c.stroke();
    c.font = '11px Consolas,monospace'; const w = Math.max(...lines.map(t => c.measureText(t).width)) + 10;
    let bx = X(xv) + 8; if (bx + w > W - m.R) bx = X(xv) - 8 - w;
    const top = m.T + 4 + (this.series.length > 10 ? 16 : 0);
    c.fillStyle = 'rgba(255,255,255,.93)'; c.strokeStyle = '#bbb'; c.fillRect(bx, top, w, lines.length*14 + 6); c.strokeRect(bx, top, w, lines.length*14 + 6);
    c.fillStyle = '#222'; c.textAlign = 'left'; lines.forEach((t, i) => c.fillText(t, bx + 5, top + 12 + i*14));
  }
  bind(){
    const c = this.c, pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const inv = (sx, sy) => { const m = this.map; return [m.x0 + (sx - m.L)/(this.W - m.L - m.R)*(m.x1 - m.x0), m.y0 + (this.H - m.B - sy)/(this.H - m.T - m.B)*(m.y1 - m.y0)]; };
    let start = null;
    c.addEventListener('mousemove', e => { const [sx, sy] = pos(e); this.hover = inv(sx, sy)[0]; this.hoverY = sy; if (start) this.box = [start[0], start[1], sx, sy]; this.draw(); });
    c.addEventListener('mouseleave', () => { this.hover = null; this.draw(); });
    c.addEventListener('mousedown', e => { start = pos(e); e.preventDefault(); });
    window.addEventListener('mouseup', e => {
      if (!start) return; const [sx, sy] = pos(e), s0 = start; start = null; this.box = null;
      if (Math.abs(sx - s0[0]) > 6){ const a = inv(s0[0], s0[1]), b = inv(sx, sy); this.zoom = Math.abs(sy - s0[1]) > 6 ? [Math.min(a[0], b[0]), Math.max(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[1], b[1])] : [Math.min(a[0], b[0]), Math.max(a[0], b[0])]; }
      this.draw();
    });
    c.addEventListener('dblclick', () => { this.zoom = null; this.draw(); });
  }
}

// ------------------------------------------------------------------ items
function stackOpts(it, extra){
  const o = Object.assign({n: it.n, w: it.w, h: it.h, labels: it.labels, unit: it.unit, cmap: it.cmap, link: it.link, linkDisplay: it.linkDisplay,
    sections: it.sections && !!it.data, zspacing: it.zspacing, pixelSize: it.pixelSize, pixelUnit: it.pixelUnit, symmetric: it.symmetric,
    transform: it.transform, win: it.win, wins: it.wins, note: it.note}, extra || {});
  if (it.data) o.slices = decode(it.data, it.n, it.w*it.h); else o.srcs = it.srcs;
  return o;
}
function figureItem(box, it){
  const img = el('img', {src: it.src, loading: 'lazy', alt: it.title});
  img.addEventListener('click', () => openLightbox(it.src));
  box.appendChild(el('figure', {class:'fig'}, img));
}
function openLightbox(src){ const lb = document.getElementById('lightbox'); lb.querySelector('img').src = src; lb.className = ''; lb.style.display = 'block'; }
(function(){
  const lb = document.getElementById('lightbox');
  lb.addEventListener('click', e => { if (e.target.tagName === 'IMG' && !lb.classList.contains('natural')) lb.classList.add('natural'); else { lb.style.display = 'none'; lb.className = ''; } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') lb.style.display = 'none'; });
})();

function cbedPicker(box, it){
  const len = it.w*it.h, meas = decode(it.meas, it.n, len), calc = decode(it.calc, it.n, len);
  const res = meas.map((m, k) => { const r = new Float32Array(len), c = calc[k]; for (let i = 0; i < len; i++) r[i] = m[i] - c[i]; return r; });
  const bg = decode(it.bg, 1, it.sy*it.sx);
  let sel = 0, vs = [];
  const lab = el('div', {class:'picklab'});
  const row = el('div', {class:'row'}); box.append(el('div', {class:'note', text:'Click a marker (scan position) on the left map; the three panels show its measured CBED, the CBED calculated from the final reconstruction, and their difference. Panels are linked (zoom, profile).'}), lab, row);
  const left = el('div'); row.appendChild(left);
  const g = 'cbed_' + it.key;
  const select = k => { sel = k; for (const v of vs) v.setSlice(k, true); bgV.redraw(); lab.textContent = 'scan position (y ' + it.iy[k] + ', x ' + it.ix[k] + ')   R = Σ|I_meas − I_calc| / Σ I_meas = ' + fmt(it.rfactor[k]); };
  const bgV = new Viewer(left, {title: 'scan positions (background: total intensity per position)', n: 1, w: it.sx, h: it.sy, slices: bg, win: it.bgWin, cmap: 'gray', maxW: 360, maxH: 360,
    overlay: (ctx, toScr, s) => { for (let k = 0; k < it.n; k++){ const p = toScr(it.ix[k] + 0.5, it.iy[k] + 0.5); ctx.beginPath(); ctx.arc(p[0], p[1], k === sel ? 6 : 4, 0, 7); ctx.fillStyle = k === sel ? '#ff3b3b' : '#ffd400'; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = k === sel ? '#fff' : '#000'; ctx.stroke(); } },
    onClick: (x, y) => { let best = 0, bd = Infinity; for (let k = 0; k < it.n; k++){ const d = Math.hypot(it.ix[k] + 0.5 - x, it.iy[k] + 0.5 - y); if (d < bd){ bd = d; best = k; } } select(best); }});
  const mk = (title, slices, extra) => { const d = el('div'); row.appendChild(d); return new Viewer(d, Object.assign({title, n: it.n, w: it.w, h: it.h, slices, hideSlider: true, unit: it.unit, maxW: 300, maxH: 300, link: g}, extra)); };
  vs = [mk('measured', meas, {transform: 'sqrt', cmap: 'inferno', linkDisplay: true}), mk('calculated', calc, {transform: 'sqrt', cmap: 'inferno', linkDisplay: true}), mk('measured − calculated', res, {cmap: 'RdBu_r', symmetric: true})];
  const m = vs[0]; m.autoWin(); vs[1].win = m.win.slice(); vs[1].updateInputs();
  select(0);
}

function virtualDetector(box, it){
  const rings = decode(it.rings, it.n, it.sy*it.sx), pac = decode(it.pac, 1, it.dy*it.dx), E = it.edges;
  let i0 = 0, i1 = it.n;
  for (let i = 0; i <= it.n; i++) if (E[i] <= 1 + 1e-9) i1 = i;
  const row = el('div', {class:'row'}); box.append(el('div', {class:'note', text:'Choose the inner and outer radius of the annular detector (units of the BF disk radius α) with the sliders, the presets, or by clicking on the PACBED (click: outer radius, shift + click: inner radius). The image is the sum of the precomputed rings.'}), row);
  const left = el('div'), right = el('div'); row.append(left, right);
  const ctl = el('div', {class:'bar'});
  const inS = el('input', {type:'range', min:0, max:it.n, step:1}), outS = el('input', {type:'range', min:0, max:it.n, step:1});
  const lab = el('span', {class:'slab'});
  const out = new Float32Array(it.sy*it.sx);
  let resV = null;
  const update = () => {
    if (i1 <= i0) i1 = Math.min(it.n, i0 + 1);
    inS.value = i0; outS.value = i1;
    out.fill(0); for (let r = i0; r < i1; r++){ const d = rings[r]; for (let i = 0; i < out.length; i++) out[i] += d[i]; }
    lab.textContent = 'inner ' + fmt(E[i0]) + ' α   outer ' + fmt(E[i1]) + ' α';
    if (resV){ resV.setData([out]); resV.o.title = ''; }
    pacV.redraw();
  };
  const near = a => { let b = 0, bd = Infinity; for (let i = 0; i <= it.n; i++){ const d = Math.abs(E[i] - a); if (d < bd){ bd = d; b = i; } } return b; };
  inS.addEventListener('input', () => { i0 = Math.min(+inS.value, it.n - 1); if (i1 <= i0) i1 = i0 + 1; update(); });
  outS.addEventListener('input', () => { i1 = Math.max(+outS.value, 1); if (i0 >= i1) i0 = i1 - 1; update(); });
  const preset = (t, a, b) => el('button', {text: t, onclick: () => { i0 = near(a); i1 = near(b); update(); }});
  ctl.append('inner', inS, 'outer', outS, lab);
  const ctl2 = el('div', {class:'bar'}, 'presets:', preset('0–1α', 0, 1), preset('0.5–1α', 0.5, 1), preset('1–2α', 1, 2), preset('2α–max', 2, E[it.n]), preset('0–max', 0, E[it.n]));
  left.append(ctl, ctl2);
  const pacV = new Viewer(left, {title: 'PACBED (log)', n: 1, w: it.dx, h: it.dy, slices: pac, transform: 'log', win: it.pacWin, cmap: 'inferno', maxW: 360, maxH: 360,
    overlay: (ctx, toScr, s) => { const c = toScr(it.cx + 0.5, it.cy + 0.5); ctx.lineWidth = 1.5; for (const [r, col] of [[E[i0], '#4fc3f7'], [E[i1], '#ffeb3b']]){ ctx.strokeStyle = col; ctx.beginPath(); ctx.arc(c[0], c[1], Math.max(0.5, r*it.apr*s), 0, 7); ctx.stroke(); } },
    onClick: (x, y, e) => { const r = Math.hypot(x - it.cx - 0.5, y - it.cy - 0.5)/it.apr; if (e.shiftKey){ i0 = Math.min(near(r), it.n - 1); if (i1 <= i0) i1 = i0 + 1; } else { i1 = Math.max(near(r), 1); if (i0 >= i1) i0 = i1 - 1; } update(); }});
  resV = new Viewer(right, {title: 'virtual detector image', n: 1, w: it.sx, h: it.sy, slices: [out], cmap: 'gray', maxW: 520});
  update();
}

function positionMap(box, it){
  const n = it.n, xy = decode(it.xy, 4, n), PY = xy[0], PX = xy[1], DY = xy[2], DX = xy[3], u = it.unit;
  const MAG = new Float32Array(n); let mmax = 0, msum = 0, m2 = 0;
  for (let i = 0; i < n; i++){ const m = Math.hypot(DY[i], DX[i]); MAG[i] = m; if (m > mmax) mmax = m; msum += m; m2 += m*m; }
  let y0 = Infinity, y1 = -Infinity, x0 = Infinity, x1 = -Infinity;
  for (let i = 0; i < n; i++){ y0 = Math.min(y0, PY[i]); y1 = Math.max(y1, PY[i]); x0 = Math.min(x0, PX[i]); x1 = Math.max(x1, PX[i]); }
  const spacing = Math.sqrt(Math.max((y1 - y0)*(x1 - x0), 1e-12)/n) || 1;
  box.append(el('div', {class:'note', text: 'Arrows: correction of every scan position (original → corrected, lengths multiplied by the exaggeration factor), colour = |shift|. Hover: values of the nearest position; click: select it (it is also marked on the shift maps, and clicking a map selects there). Click into the plot, then wheel: zoom; drag: pan; double click: reset.'}),
             el('div', {class:'picklab', text: n + ' positions   mean |shift| ' + fmt(msum/n) + ' ' + u + '   rms ' + fmt(Math.sqrt(m2/n)) + ' ' + u + '   max ' + fmt(mmax) + ' ' + u}));
  const row = el('div', {class:'row'}); box.appendChild(row);
  const left = el('div', {class:'pv'}), right = el('div'); row.append(left, right);

  // controls
  const exS = el('input', {type:'range', min:0, max:300, step:1}), exL = el('span', {class:'slab'});
  const fac = () => Math.pow(10, +exS.value/100);
  exS.value = Math.round(Math.min(300, Math.max(0, 100*Math.log10(Math.max(1, 1.2*spacing/Math.max(mmax, 1e-12))))));
  const modeSel = el('select', {}, el('option', {value:'arrows', text:'arrows'}), el('option', {value:'points', text:'original (red) + corrected (black)'}));
  const origChk = el('input', {type:'checkbox'}); origChk.checked = true;
  left.append(el('div', {class:'bar'}, 'exaggeration', exS, exL), el('div', {class:'bar'}, modeSel, el('label', {}, origChk, ' original positions'), el('button', {text:'reset view', onclick: () => { view = {cx: (x0 + x1)/2, cy: (y0 + y1)/2, z: 1}; draw(); }}),
    saveBtn(() => savePNG([c, cb], itemTitle(box) + ' - exaggeration x' + fmt(fac()) + ', colour |shift| 0 to ' + fmt(mmax) + ' ' + u))));

  const W = Math.min(560, Math.max(320, window.innerWidth - 520)), H = W;
  const c = el('canvas', {class:'main'}); c.style.width = W + 'px'; c.style.height = H + 'px'; c.width = Math.round(W*DPR); c.height = Math.round(H*DPR);
  c.style.background = '#fff'; c.style.border = '1px solid #d8dce3';
  const cb = el('canvas'); cb.style.width = W + 'px'; cb.style.height = '10px'; cb.width = Math.round(W*DPR); cb.height = Math.round(10*DPR);
  const cbl = el('div', {class:'note', text: '|shift|: 0 … ' + fmt(mmax) + ' ' + u + ' (viridis)'});
  const ro = el('div', {class:'ro', text:' '});
  left.append(c, cb, cbl, ro);
  const ctx = c.getContext('2d'), lut = LUTS['viridis'];
  { const g = cb.getContext('2d'); for (let i = 0; i < cb.width; i++){ const k = Math.round(255*i/(cb.width - 1))*3; g.fillStyle = 'rgb(' + lut[k] + ',' + lut[k + 1] + ',' + lut[k + 2] + ')'; g.fillRect(i, 0, 1, cb.height); } }
  const base = 0.9*Math.min(W/Math.max(x1 - x0, 1e-9), H/Math.max(y1 - y0, 1e-9));
  let view = {cx: (x0 + x1)/2, cy: (y0 + y1)/2, z: 1}, sel = -1, hov = -1;
  const S = () => base*view.z;
  const toScr = (x, y) => [W/2 + (x - view.cx)*S(), H/2 + (y - view.cy)*S()];
  const col = i => { const k = Math.round(255*Math.min(1, MAG[i]/Math.max(mmax, 1e-30)))*3; return 'rgb(' + lut[k] + ',' + lut[k + 1] + ',' + lut[k + 2] + ')'; };
  const info = i => 'position ' + i + (it.iy[i] >= 0 && it.sy > 1 ? ' (scan y ' + it.iy[i] + ', x ' + it.ix[i] + ')' : '') + '   shift y ' + fmt(DY[i]) + '  x ' + fmt(DX[i]) + '  |shift| ' + fmt(MAG[i]) + ' ' + u;
  let maps = [];
  function draw(){
    const f = fac(); exL.textContent = '× ' + fmt(f);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0); ctx.clearRect(0, 0, W, H);
    const mode = modeSel.value;
    for (let i = 0; i < n; i++){
      const [a, b] = toScr(PX[i], PY[i]);
      if (a < -50 || a > W + 50 || b < -50 || b > H + 50) continue;
      const [e, g] = toScr(PX[i] + f*DX[i], PY[i] + f*DY[i]);
      if (mode === 'arrows'){
        if (origChk.checked){ ctx.fillStyle = '#9aa0a8'; ctx.fillRect(a - 1, b - 1, 2, 2); }
        ctx.strokeStyle = col(i); ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(e, g);
        const L = Math.hypot(e - a, g - b);
        if (L > 6){ const ang = Math.atan2(g - b, e - a), h = Math.min(6, L/3); ctx.moveTo(e, g); ctx.lineTo(e - h*Math.cos(ang - 0.45), g - h*Math.sin(ang - 0.45)); ctx.moveTo(e, g); ctx.lineTo(e - h*Math.cos(ang + 0.45), g - h*Math.sin(ang + 0.45)); }
        ctx.stroke();
      } else {
        if (origChk.checked){ ctx.fillStyle = '#e0312b'; ctx.fillRect(a - 1.5, b - 1.5, 3, 3); }
        ctx.fillStyle = '#111'; ctx.fillRect(e - 1.5, g - 1.5, 3, 3);
      }
    }
    for (const [k, colr] of [[hov, '#ff9800'], [sel, '#e0312b']]) if (k >= 0){ const [a, b] = toScr(PX[k], PY[k]); ctx.strokeStyle = colr; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(a, b, 7, 0, 7); ctx.stroke(); }
    ctx.fillStyle = '#555'; ctx.font = '11px sans-serif'; ctx.textAlign = 'left'; ctx.fillText('exaggeration × ' + fmt(f), 6, H - 6);
  }
  const nearest = (sx, sy) => { let b = -1, bd = Infinity; for (let i = 0; i < n; i++){ const [a, q] = toScr(PX[i], PY[i]); const d = (a - sx)*(a - sx) + (q - sy)*(q - sy); if (d < bd){ bd = d; b = i; } } return bd < 400 ? b : -1; };
  const select = i => { sel = i; ro.textContent = i >= 0 ? 'selected: ' + info(i) : ' '; draw(); for (const v of maps) v.redraw(); };
  const pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  let armed = false, drag = null;
  c.addEventListener('wheel', e => {
    if (!(armed || e.ctrlKey || e.shiftKey)) return;
    e.preventDefault();
    const [sx, sy] = pos(e), ix = view.cx + (sx - W/2)/S(), iy = view.cy + (sy - H/2)/S();
    view.z = Math.min(200, Math.max(0.5, view.z*(e.deltaY < 0 ? 1.25 : 0.8)));
    view.cx = ix - (sx - W/2)/S(); view.cy = iy - (sy - H/2)/S(); draw();
  }, {passive:false});
  c.addEventListener('mousedown', e => { armed = true; c.classList.add('armed'); const [sx, sy] = pos(e); drag = {sx, sy, cx: view.cx, cy: view.cy, moved: false}; e.preventDefault(); });
  window.addEventListener('mousemove', e => { if (!drag) return; const [sx, sy] = pos(e); if (Math.abs(sx - drag.sx) + Math.abs(sy - drag.sy) > 3) drag.moved = true; if (drag.moved){ view.cx = drag.cx - (sx - drag.sx)/S(); view.cy = drag.cy - (sy - drag.sy)/S(); draw(); } });
  window.addEventListener('mouseup', e => { if (!drag) return; const d = drag; drag = null; if (!d.moved){ const [sx, sy] = pos(e); select(nearest(sx, sy)); } });
  c.addEventListener('mousemove', e => { if (drag) return; const [sx, sy] = pos(e); const k = nearest(sx, sy); if (k !== hov){ hov = k; draw(); } ro.textContent = k >= 0 ? info(k) : (sel >= 0 ? 'selected: ' + info(sel) : ' '); });
  c.addEventListener('mouseleave', () => { armed = false; c.classList.remove('armed'); hov = -1; draw(); ro.textContent = sel >= 0 ? 'selected: ' + info(sel) : ' '; });
  c.addEventListener('dblclick', () => { view = {cx: (x0 + x1)/2, cy: (y0 + y1)/2, z: 1}; draw(); });
  exS.addEventListener('input', draw); modeSel.addEventListener('change', draw); origChk.addEventListener('change', draw);
  draw();

  // shift maps over the scan grid
  if (it.sy > 1 && it.sx > 1){
    const len = it.sy*it.sx, my = new Float32Array(len).fill(NaN), mx = new Float32Array(len).fill(NaN), mm = new Float32Array(len).fill(NaN), at = new Int32Array(len).fill(-1);
    for (let i = 0; i < n; i++){ const k = it.iy[i]*it.sx + it.ix[i]; if (k >= 0 && k < len){ my[k] = DY[i]; mx[k] = DX[i]; mm[k] = MAG[i]; at[k] = i; } }
    const g = 'posmap_' + it.key;
    const overlay = (cx, toS) => { if (sel < 0) return; const p = toS(it.ix[sel] + 0.5, it.iy[sel] + 0.5); cx.strokeStyle = '#ff3b3b'; cx.lineWidth = 2; cx.beginPath(); cx.arc(p[0], p[1], 6, 0, 7); cx.stroke(); };
    const onClick = (x, y) => { const k = Math.floor(y)*it.sx + Math.floor(x); if (x >= 0 && y >= 0 && x < it.sx && y < it.sy && at[k] >= 0) select(at[k]); };
    const d1 = el('div'), d2 = el('div'); right.append(d1, d2);
    maps = [new Viewer(d1, {title: 'shift components over the scan', n: 2, w: it.sx, h: it.sy, slices: [my, mx], labels: ['shift y (' + u + ')', 'shift x (' + u + ')'], unit: u, cmap: 'RdBu_r', symmetric: true, link: g, maxW: 360, maxH: 360, overlay, onClick}),
            new Viewer(d2, {title: '|shift| over the scan', n: 1, w: it.sx, h: it.sy, slices: [mm], unit: u, cmap: 'viridis', link: g, maxW: 360, maxH: 360, overlay, onClick})];
  }
}

function vectorMap(box, it){
  const sx = it.sx, sy = it.sy, len = sx*sy, V = decode(it.v, 2, len), VX0 = V[0], VY0 = V[1], u = it.unit, N = it.names || ['x', 'y'];
  let mx = 0, my = 0, cnt = 0;
  for (let i = 0; i < len; i++) if (VX0[i] === VX0[i] && VY0[i] === VY0[i]){ mx += VX0[i]; my += VY0[i]; cnt++; }
  mx /= Math.max(cnt, 1); my /= Math.max(cnt, 1);
  let sdx = 0, sdy = 0; for (let i = 0; i < len; i++) if (VX0[i] === VX0[i] && VY0[i] === VY0[i]){ sdx += (VX0[i] - mx)**2; sdy += (VY0[i] - my)**2; }
  sdx = Math.sqrt(sdx/Math.max(cnt, 1)); sdy = Math.sqrt(sdy/Math.max(cnt, 1));
  let VX, VY, MAG, DIR, vref = 1, sel = null, viewer = null;
  const subChk = el('input', {type:'checkbox'}), arrChk = el('input', {type:'checkbox'}); arrChk.checked = true;
  const build = () => {
    const ox = subChk.checked ? mx : 0, oy = subChk.checked ? my : 0;
    VX = new Float32Array(len); VY = new Float32Array(len); MAG = new Float32Array(len); DIR = new Float32Array(len);
    for (let i = 0; i < len; i++){ VX[i] = VX0[i] - ox; VY[i] = VY0[i] - oy; MAG[i] = Math.hypot(VX[i], VY[i]); DIR[i] = Math.atan2(VY[i], VX[i])*180/Math.PI; }
    const smp = []; for (let i = 0; i < len; i += Math.max(1, Math.floor(len/20000))) if (MAG[i] === MAG[i]) smp.push(MAG[i]);
    smp.sort((a, b) => a - b); vref = Math.max(smp.length ? smp[Math.floor(0.98*(smp.length - 1))] : 1, 1e-30);
    return [MAG, VX, VY, DIR];
  };
  const lenS = el('input', {type:'range', min:0, max:200, step:1, value:100}), denS = el('input', {type:'range', min:8, max:60, step:1, value:24});
  const lenL = el('span', {class:'slab'}), selLab = el('div', {class:'picklab', text:' '});
  const fac = () => Math.pow(10, (+lenS.value - 100)/100);
  box.append(el('div', {class:'note', text: 'Background: |' + N[0].split(' ')[0] + '|, components or direction (slider); arrows: local vector (screen down = +' + N[1] + '), length relative to the 98th percentile of |v|, their spacing follows the zoom. Hover: all values; click: select a position. "subtract mean" shows the spatial variation only.'}),
             el('div', {class:'picklab', text: 'mean ' + N[0] + ' ' + fmt(mx) + '  ' + N[1] + ' ' + fmt(my) + ' ' + u + '   |mean| ' + fmt(Math.hypot(mx, my)) + ' ' + u + '   spatial std ' + N[0] + ' ' + fmt(sdx) + '  ' + N[1] + ' ' + fmt(sdy) + ' ' + u}),
             el('div', {class:'bar'}, el('label', {}, arrChk, ' arrows'), el('span', {text:'  length'}), lenS, lenL, el('span', {text:'spacing', style:'margin-left:10px'}), denS, el('label', {}, subChk, ' subtract mean')), selLab);
  const CM = ['viridis', 'RdBu_r', 'RdBu_r', 'twilight'], SYM = [false, true, true, false];
  const setup = k => {
    viewer.cmap = CM[k]; if (viewer.cmSel) viewer.cmSel.value = CM[k]; viewer.o.symmetric = SYM[k]; viewer.o.unit = k === 3 ? '°' : u;
    if (k === 3){ viewer.win = [-180, 180]; viewer.wins[3] = [-180, 180]; viewer.updateInputs(); } else viewer.autoWin();
    viewer.redraw();
  };
  const overlay = (ctx, toScr, s) => {
    lenL.textContent = '× ' + fmt(fac());
    const W = ctx.canvas.width/DPR, H = ctx.canvas.height/DPR;
    if (arrChk.checked){
      const sp = +denS.value, st = Math.max(1, Math.round(sp/s)), L = fac()*0.9*st*s/vref, o = Math.floor(st/2);
      const segs = [];
      for (let iy = o; iy < sy; iy += st) for (let ix = o; ix < sx; ix += st){
        const k = iy*sx + ix; if (!(MAG[k] === MAG[k])) continue;
        const p = toScr(ix + 0.5, iy + 0.5); if (p[0] < -30 || p[0] > W + 30 || p[1] < -30 || p[1] > H + 30) continue;
        const dx = VX[k]*L, dy = VY[k]*L, a = [p[0] - dx/2, p[1] - dy/2], b = [p[0] + dx/2, p[1] + dy/2], l = Math.hypot(dx, dy);
        segs.push([a, b, l, Math.atan2(dy, dx)]);
      }
      for (const [lw, colr] of [[3, 'rgba(0,0,0,.55)'], [1.3, '#fff']]){
        ctx.lineWidth = lw; ctx.strokeStyle = colr; ctx.beginPath();
        for (const [a, b, l, ang] of segs){ ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); if (l > 5){ const h = Math.min(5, l/3); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - h*Math.cos(ang - 0.5), b[1] - h*Math.sin(ang - 0.5)); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - h*Math.cos(ang + 0.5), b[1] - h*Math.sin(ang + 0.5)); } }
        ctx.stroke();
      }
    }
    if (sel){ const p = toScr(sel[0] + 0.5, sel[1] + 0.5); ctx.strokeStyle = '#ff3b3b'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, 7); ctx.stroke(); }
  };
  const vals = (x, y) => { const k = y*sx + x; return N[0] + ' ' + fmt(VX[k]) + '  ' + N[1] + ' ' + fmt(VY[k]) + '  |v| ' + fmt(MAG[k]) + ' ' + u + '  direction ' + fmt(DIR[k]) + '°'; };
  const d = el('div'); box.appendChild(d);
  viewer = new Viewer(d, {n: 4, w: sx, h: sy, slices: build(), labels: ['|v| (' + u + ')', N[0] + ' (' + u + ')', N[1] + ' (' + u + ')', 'direction (degrees, 0 = +x, 90 = +y)'], unit: u, cmap: 'viridis', maxW: 640, maxH: 640,
    wins: [[0, 1], [-1, 1], [-1, 1], [-180, 180]], win: [0, 1], overlay, readoutExtra: (x, y) => '   ' + vals(x, y), onSlice: setup,
    onClick: (ix, iy) => { const x = Math.floor(ix), y = Math.floor(iy); if (x < 0 || y < 0 || x >= sx || y >= sy) return; sel = [x, y]; selLab.textContent = 'selected: scan y ' + y + ', x ' + x + '   ' + vals(x, y); viewer.redraw(); }});
  setup(0);
  for (const e of [lenS, denS]) e.addEventListener('input', () => viewer.redraw());
  arrChk.addEventListener('change', () => viewer.redraw());
  subChk.addEventListener('change', () => { viewer.data = build(); viewer._eps = null; setup(viewer.k); if (sel) selLab.textContent = 'selected: scan y ' + sel[1] + ', x ' + sel[0] + '   ' + vals(sel[0], sel[1]); });
}

function renderItem(box, it){
  if (it.type === 'figure') figureItem(box, it);
  else if (it.type === 'stack') lazy(box, () => new Viewer(box, stackOpts(it)));
  else if (it.type === 'curves') lazy(box, () => new Plot(box, {series: it.series, xlabel: it.xlabel, ylabel: it.ylabel, logy: it.logy, vlines: it.vlines, markers: it.markers}));
  else if (it.type === 'cbedpick') lazy(box, () => cbedPicker(box, it));
  else if (it.type === 'vdet') lazy(box, () => virtualDetector(box, it));
  else if (it.type === 'posmap') lazy(box, () => positionMap(box, it));
  else if (it.type === 'vecmap') lazy(box, () => vectorMap(box, it));
  else if (it.type === 'text') box.appendChild(el('pre', {class:'log', text: it.text}));
  if (it.note && it.type !== 'stack') box.appendChild(el('div', {class:'note', text: it.note}));
}

// ------------------------------------------------------------------ comparison items
function renderCompare(box, it){
  const A = it.A, B = it.B, L = P.labels || ['A', 'B'];
  if (A.type === 'figure'){
    const row = el('div', {class:'row'}); box.appendChild(row);
    for (const [x, l] of [[A, L[0]], [B, L[1]]]){ const d = el('div', {style: 'max-width:48%'}); d.appendChild(el('div', {class:'cap', text: l})); figureItem(d, x); row.appendChild(d); }
    return;
  }
  if (A.type === 'curves'){
    lazy(box, () => {
      const ser = [];
      A.series.forEach((s, i) => ser.push({name: s.name + ' (' + L[0] + ')', x: s.x, y: s.y, color: COLORS[i % COLORS.length]}));
      B.series.forEach((s, i) => ser.push({name: s.name + ' (' + L[1] + ')', x: s.x, y: s.y, color: COLORS[i % COLORS.length], dash: true}));
      new Plot(box, {series: ser, xlabel: A.xlabel, ylabel: A.ylabel, logy: A.logy, markers: A.markers});
    });
    return;
  }
  if (A.type === 'stack'){
    lazy(box, () => {
      const g = 'cmp_' + Math.random().toString(36).slice(2);
      const row = el('div', {class:'row'}); box.appendChild(row);
      const oa = stackOpts(A, {title: L[0], link: g, linkDisplay: true, maxW: 460}), ob = stackOpts(B, {title: L[1], link: g, linkDisplay: true, maxW: 460});
      const da = el('div'), db = el('div'); row.append(da, db);
      const va = new Viewer(da, oa), vb = new Viewer(db, ob);
      vb.win = va.win.slice(); vb.updateInputs(); vb.redraw();
      if (A.n === B.n && A.w === B.w && A.h === B.h){
        const row2 = el('div', {class:'row'}); box.appendChild(row2);
        const dc = el('div'); row2.appendChild(dc);
        if ((A.data && B.data) || (A.srcs && B.srcs)){
          const oc = stackOpts(Object.assign({}, A, {data: null}), {title: 'swipe / blink (key b toggles)', link: g, linkDisplay: true, maxW: 460, sections: false});
          if (A.data){ oc.srcs = null; oc.slices = va.data; oc.second = vb.data; } else oc.secondSrcs = B.srcs;
          const vc = new Viewer(dc, oc); vc.win = va.win.slice(); vc.updateInputs(); vc.redraw();
        } else dc.appendChild(el('div', {class:'note', text: 'swipe / blink needs both reports in the same mode (full or light)'}));
        if (A.data && B.data){
          const sa = va.data, sb = vb.data, diff = sa.map((x, k) => { const d = new Float32Array(x.length); for (let i = 0; i < x.length; i++) d[i] = x[i] - sb[k][i]; return d; });
          const dd = el('div'); row2.appendChild(dd);
          new Viewer(dd, {title: L[0] + ' − ' + L[1], n: A.n, w: A.w, h: A.h, slices: diff, labels: A.labels, unit: A.unit, cmap: 'RdBu_r', symmetric: true, link: g, maxW: 460});
        }
      } else box.appendChild(el('div', {class:'note', text: 'different sizes: ' + A.n + '×' + A.h + '×' + A.w + ' vs ' + B.n + '×' + B.h + '×' + B.w + ' (no swipe / difference)'}));
    });
    return;
  }
  if (A.type === 'posmap' || A.type === 'vecmap'){
    const f = A.type === 'posmap' ? positionMap : vectorMap;
    lazy(box, () => { for (const [x, l] of [[A, L[0]], [B, L[1]]]){ const d = el('div'); d.appendChild(el('div', {class:'cap', text: l})); box.appendChild(d); f(d, x); } });
    return;
  }
  box.appendChild(el('div', {class:'note', text: 'this item type is shown in the single reports only'}));
}

// ------------------------------------------------------------------ page
const main = document.getElementById('items'), toc = document.getElementById('toc');
for (const a of [['sec-metrics', 'Key results'], ['sec-params', 'Parameters']]) if (document.getElementById(a[0])) toc.appendChild(el('a', {href: '#' + a[0], text: a[1]}));
let n = 0;
for (const it of P.items){
  n++;
  if (it.type === 'section'){ const id = 'it' + n; main.appendChild(el('h2', {class:'secthead', id, text: it.title})); toc.appendChild(el('a', {class:'sec', href: '#' + id, text: it.title})); continue; }
  const id = 'it' + n, card = el('section', {class:'card'});
  card.appendChild(el('h3', {id, text: it.title}));
  const box = el('div'); card.appendChild(box); main.appendChild(card);
  toc.appendChild(el('a', {href: '#' + id, text: it.title}));
  if (P.kind === 'compare') renderCompare(box, it); else renderItem(box, it);
}
if (document.getElementById('sec-log')) toc.appendChild(el('a', {href: '#sec-log', text: 'Log'}));
const nd = document.getElementById('nondef-only');
if (nd) nd.addEventListener('change', () => { for (const tr of document.querySelectorAll('table.params tr')) tr.style.display = (nd.checked && !tr.classList.contains('nondef') && !tr.classList.contains('req')) ? 'none' : ''; });
const df = document.getElementById('diff-only');
const applyDiff = () => { for (const tr of document.querySelectorAll('table.params tr.same')) tr.style.display = df.checked ? 'none' : ''; };
if (df){ df.addEventListener('change', applyDiff); applyDiff(); }
})();
'''
