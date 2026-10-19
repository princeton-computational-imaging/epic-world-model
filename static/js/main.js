/* EpicWorldModel project page: navigation, tabs, charts and interactive figures.
 * All numbers below are taken from the paper (main text, figures and appendix). */
(function () {
    'use strict';

    const SVG_NS = 'http://www.w3.org/2000/svg';
    const ROBOCASA_COLORS = {
        lewm: '#1f5aa0',
        lewm3: '#5b93d3',
        imf0: '#f29a4a',
        imf: '#d9570a',
        fm: '#8f3300',
    };

    const COLORS = {
        ours: '#e05a00',
        base: '#1f5fa8',
        nfe1: '#00897b',
        nfe2: '#e05a00',
        nfe4: '#7b4bb8',
        ink: '#363636',
        ghost: '#b8b8b8',
    };
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Phones draw charts at their on-screen width so chart text stays at its nominal size;
    // larger screens keep the fixed desktop layouts.
    const phoneMQ = window.matchMedia('(max-width: 768px)');
    const relayouts = [];
    function onRelayout(fn) { relayouts.push(fn); }
    function phoneWidth(container) {
        return Math.max(300, Math.round(container.clientWidth || 0));
    }
    let lastWidth = window.innerWidth, relayoutTimer = null;
    function relayout() { relayouts.forEach(fn => fn()); }
    if (phoneMQ.addEventListener) phoneMQ.addEventListener('change', relayout);
    window.addEventListener('resize', () => {
        // Only width changes matter (mobile browsers resize the height while scrolling).
        if (!phoneMQ.matches || window.innerWidth === lastWidth) return;
        lastWidth = window.innerWidth;
        clearTimeout(relayoutTimer);
        relayoutTimer = setTimeout(relayout, 200);
    });

    // Wrap a label into lines no wider than maxW (phone layouts only).
    function wrapText(parent, words, maxW, attrs, lineH) {
        const lines = [];
        let line = [];
        const probe = el('text', attrs, parent);
        words.forEach(w => {
            probe.textContent = line.concat(w).join(' ');
            if (line.length && probe.getComputedTextLength() > maxW) { lines.push(line.join(' ')); line = [w]; }
            else line.push(w);
        });
        if (line.length) lines.push(line.join(' '));
        probe.remove();
        return lines.map((t, i) => {
            const node = el('text', Object.assign({}, attrs, { y: attrs.y + i * lineH }), parent);
            node.textContent = t;
            return node;
        });
    }

    // ---------------------------------------------------------------------
    // Data
    // ---------------------------------------------------------------------

    const METHODS = [
        { key: 'imf', label: 'EpicWM (iMF)', ours: true },
        { key: 'fm', label: 'EpicWM (FM)', ours: true },
        { key: 'lewm', label: 'LeWM' },
        { key: 'dino', label: 'DINO-WM' },
        { key: 'pldm', label: 'PLDM' },
        { key: 'gciql', label: 'GCIQL' },
        { key: 'gcivl', label: 'GCIVL' },
    ];

    const ENVS = [
        {
            key: 'pointmaze',
            label: 'PointMaze Giant',
            name: 'Visual PointMaze Giant',
            source: 'OGBench',
            default: { imf: 83.5, fm: 86.2, lewm: 64.5, dino: 67.8, pldm: 32.2, gciql: 10, gcivl: 18 },
            long: { imf: 44, fm: 40, lewm: 22, pldm: 28, gciql: 8, gcivl: 10 },
        },
        {
            key: 'antmaze',
            label: 'AntMaze Giant',
            name: 'Visual AntMaze Giant',
            source: 'OGBench',
            default: { imf: 27.8, fm: 29.7, lewm: 29.3, dino: 27.8, pldm: 25.5, gciql: 20, gcivl: 20 },
            long: { imf: 22, fm: 24, lewm: 24, pldm: 22, gciql: 22, gcivl: 22 },
        },
        {
            key: 'carracing',
            label: 'Car Racing',
            name: 'Car Racing',
            source: 'Gymnasium',
            default: { imf: 30, fm: 28, lewm: 16, dino: 24, pldm: 0 },
        },
        {
            key: 'labmaze',
            label: 'LabMaze',
            name: 'LabMaze',
            source: 'DMLab',
            default: { imf: 36, fm: 28, lewm: 22 },
        },
        {
            key: 'visualscene',
            label: 'Visual Scene',
            name: 'Visual Scene',
            source: 'OGBench',
            default: { imf: 60, fm: 62, lewm: 64, pldm: 62 },
        },
    ];

    // RoboCasa NavigateKitchen, controlled difficulty (success rate %)
    const DIFFICULTY = {
        columns: [
            { label: 'LeWM', ours: false, color: ROBOCASA_COLORS.lewm },
            { label: 'LeWM 3×', ours: false, color: ROBOCASA_COLORS.lewm3 },
            { label: 'EpicWM (iMF) β=0', ours: true, color: ROBOCASA_COLORS.imf0 },
            { label: 'EpicWM (iMF) β=0.1', ours: true, color: ROBOCASA_COLORS.imf },
            { label: 'EpicWM (FM) β=0.1', ours: true, color: ROBOCASA_COLORS.fm },
        ],
        rows: [
            { label: '0.50 m', values: [60.0, 93.3, 100.0, 100.0, 100.0] },
            { label: '0.92 m', values: [46.7, 75.0, 80.0, 80.0, 86.7] },
            { label: '1.26 m', values: [53.3, 40.0, 46.7, 80.0, 80.0] },
            { label: '1.46 m', values: [20.0, 25.0, 60.0, 60.0, 93.3] },
            { label: 'Average', values: [45.0, 58.3, 71.7, 80.0, 90.0], avg: true },
        ],
    };

    // RoboCasa NavigateKitchen, stratified by initial goal visibility (successes / episodes)
    const VISIBILITY = {
        columns: [
            { label: 'LeWM', ours: false, color: ROBOCASA_COLORS.lewm },
            { label: 'EpicWM (iMF) β=0', ours: true, color: ROBOCASA_COLORS.imf0 },
            { label: 'EpicWM (iMF) β=0.1', ours: true, color: ROBOCASA_COLORS.imf },
        ],
        rows: [
            { label: '< 0.5', n: 6, s: [0, 1, 5] },
            { label: '0.5 – 0.8', n: 7, s: [2, 5, 6] },
            { label: '0.8 – 0.95', n: 4, s: [1, 2, 1] },
            { label: '≥ 0.95', n: 22, s: [10, 21, 19] },
        ],
        pooled: { n: 39, s: [13, 29, 31] },
    };

    // Ablations (Visual PointMaze Giant unless noted)
    const BETA0 = {
        x: [1, 2, 4, 8, 10],
        series: [
            { name: 'β = 0.4', color: COLORS.ours, y: [51.5, 74.5, 83.5, 86.0, 86.0] },
            { name: 'β = 0 (no exploration)', short: 'β = 0', color: COLORS.base, y: [51.0, 69.5, 76.5, 81.5, 81.5] },
        ],
    };

    const COMPUTE = {
        x: [300, 600, 900, 1500, 6000],
        series: [
            { name: 'LeWM', color: COLORS.base, y: [64.0, 68.0, 72.0, 74.0, 74.0] },
        ],
        refs: [
            { name: 'EpicWM (iMF), NFE = 4', ours: true, y: 83.5, color: COLORS.ours },
        ],
    };

    const SWEEP = {
        x: [0.1, 0.4, 1.0],
        envs: {
            pointmaze: { nfe1: [54, 60, 60], nfe2: [72, 84, 80], nfe4: [80, 84, 70] },
            antmaze: { nfe1: [26, 24, 28], nfe2: [26, 28, 24], nfe4: [26, 26, 26] },
            visualscene: { nfe1: [54, 50, 60], nfe2: [44, 48, 50], nfe4: [48, 52, 50] },
        },
    };

    // ---------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------

    function el(tag, attrs, parent) {
        const node = document.createElementNS(SVG_NS, tag);
        if (attrs) {
            for (const k in attrs) node.setAttribute(k, attrs[k]);
        }
        if (parent) parent.appendChild(node);
        return node;
    }

    function fmt(v) {
        return Number.isInteger(v) ? String(v) : v.toFixed(1);
    }

    const tooltip = document.getElementById('chart-tooltip');

    function showTooltip(html, evt) {
        tooltip.innerHTML = html;
        tooltip.classList.add('visible');
        moveTooltip(evt);
    }

    function moveTooltip(evt) {
        const pad = 14;
        const rect = tooltip.getBoundingClientRect();
        let x = evt.clientX + pad;
        let y = evt.clientY + pad;
        if (x + rect.width > window.innerWidth - 8) x = evt.clientX - rect.width - pad;
        if (y + rect.height > window.innerHeight - 8) y = evt.clientY - rect.height - pad;
        tooltip.style.left = Math.max(8, x) + 'px';
        tooltip.style.top = Math.max(8, y) + 'px';
    }

    function hideTooltip() {
        tooltip.classList.remove('visible');
        tipByTouch = false;
    }

    // A tap fires pointerleave right after pointerup, which would close the tooltip immediately.
    let tipByTouch = false;
    function touchKeepsTip(evt) {
        if (evt && evt.pointerType === 'touch') { tipByTouch = true; return true; }
        return false;
    }
    document.addEventListener('pointerdown', e => {
        if (tipByTouch && !e.target.closest('.bar-hit, .hover-col')) hideTooltip();
    }, { passive: true });
    window.addEventListener('scroll', () => { if (tipByTouch) hideTooltip(); }, { passive: true });

    function key(color) {
        return '<span class="tt-key" style="background:' + color + '"></span>';
    }

    // Bar path with a 4px rounded data end and a square baseline.
    function hbarPath(x0, y, w, h) {
        if (w <= 0) return '';
        const r = Math.min(4, w, h / 2);
        return 'M' + x0 + ',' + y +
            'h' + (w - r) +
            'a' + r + ',' + r + ' 0 0 1 ' + r + ',' + r +
            'v' + (h - 2 * r) +
            'a' + r + ',' + r + ' 0 0 1 ' + (-r) + ',' + r +
            'h' + (-(w - r)) + 'z';
    }

    function tween(duration, onFrame) {
        if (reduceMotion) { onFrame(1); return; }
        const start = performance.now();
        function step(now) {
            const t = Math.min(1, (now - start) / duration);
            onFrame(1 - Math.pow(1 - t, 3));
            if (t < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
    }

    // ---------------------------------------------------------------------
    // Sticky navigation (from the WorldFlow3D page)
    // ---------------------------------------------------------------------

    function initNav() {
        const nav = document.getElementById('sticky-nav');
        const links = nav.querySelectorAll('.sticky-nav-link');
        const sectionIds = Array.from(links).map(l => l.getAttribute('href').slice(1));
        const heroEl = document.querySelector('.hero');
        const inner = nav.querySelector('.sticky-nav-inner');
        let shownId = null;

        function revealActive(link) {
            if (inner.scrollWidth <= inner.clientWidth) return;
            const r = link.getBoundingClientRect(), box = inner.getBoundingClientRect();
            inner.scrollBy({ left: r.left - box.left - (box.width - r.width) / 2, behavior: reduceMotion ? 'auto' : 'smooth' });
        }

        function updateNav() {
            const threshold = heroEl ? heroEl.offsetTop + heroEl.offsetHeight : 300;
            nav.classList.toggle('visible', window.scrollY > threshold);

            let current = '';
            for (const id of sectionIds) {
                const target = document.getElementById(id);
                if (target && target.getBoundingClientRect().top <= 80) current = id;
            }
            links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + current));
            if (current && current !== shownId) {
                shownId = current;
                revealActive(nav.querySelector('.sticky-nav-link[href="#' + current + '"]'));
            }
        }

        window.addEventListener('scroll', updateNav, { passive: true });
        updateNav();

        document.querySelectorAll('a[href^="#"]').forEach(link => {
            const id = link.getAttribute('href').slice(1);
            if (!id) return;
            link.addEventListener('click', function (e) {
                const target = document.getElementById(id);
                if (!target) return;
                e.preventDefault();
                const top = target.getBoundingClientRect().top + window.scrollY - 60;
                window.scrollTo({ top, behavior: reduceMotion ? 'auto' : 'smooth' });
            });
        });
    }

    // ---------------------------------------------------------------------
    // Generic figure tabs
    // ---------------------------------------------------------------------

    function initTabs() {
        document.querySelectorAll('.mesh-scene-tabs[data-tabgroup]').forEach(tabs => {
            const group = tabs.dataset.tabgroup;
            const panels = document.querySelector('.fig-panels[data-tabgroup="' + group + '"]');
            tabs.querySelectorAll('.mesh-scene-tab').forEach(tab => {
                tab.addEventListener('click', () => {
                    tabs.querySelectorAll('.mesh-scene-tab').forEach(t => t.classList.toggle('active', t === tab));
                    panels.querySelectorAll('.fig-panel').forEach(p => {
                        p.classList.toggle('active', p.id === tab.dataset.target);
                    });
                });
            });
        });
    }

    // ---------------------------------------------------------------------
    // Benchmark bar chart
    // ---------------------------------------------------------------------

    function initBenchmark() {
        const tabs = document.getElementById('env-tabs');
        const chart = document.getElementById('bench-chart');
        const img = document.getElementById('env-image');
        const toggle = document.getElementById('horizon-toggle');
        if (!tabs || !chart) return;

        let envIdx = 0;
        let horizon = 'default';
        let shown = {}; // method key -> currently displayed value (for tweening)

        ENVS.forEach((env, i) => {
            const b = document.createElement('button');
            b.className = 'mesh-scene-tab' + (i === 0 ? ' active' : '');
            b.textContent = env.label;
            b.addEventListener('click', () => {
                envIdx = i;
                if (!env.long) horizon = 'default';
                tabs.querySelectorAll('.mesh-scene-tab').forEach((t, j) => t.classList.toggle('active', j === i));
                update();
            });
            tabs.appendChild(b);
        });

        toggle.querySelectorAll('button').forEach(b => {
            b.addEventListener('click', () => {
                horizon = b.dataset.h;
                update();
            });
        });

        // Loop manually so each rollout holds its final frame for a moment before restarting.
        const END_HOLD_MS = 500;
        let restartTimer = null;
        img.addEventListener('ended', () => {
            clearTimeout(restartTimer);
            restartTimer = setTimeout(() => {
                img.currentTime = 0;
                img.play().catch(() => {});
            }, END_HOLD_MS);
        });

        // Preload posters so switching tasks is instant.
        ENVS.forEach(env => { const i = new Image(); i.src = 'assets/images/env_' + env.key + '.webp'; });

        const rowH = 34, barH = 20, left = 112, right = 44, top = 8, axisH = 26;

        function update() {
            const W = phoneMQ.matches ? phoneWidth(chart) : 540;
            const env = ENVS[envIdx];
            const data = env[horizon] || env.default;
            // Only methods with a result for this horizon (no long-horizon DINO-WM numbers).
            const methods = METHODS.filter(m => m.key in data);

            // The preview is a successful EpicWM (FM) rollout next to its goal; reload only when the task changes.
            if (img.dataset.env !== env.key) {
                clearTimeout(restartTimer);
                img.dataset.env = env.key;
                img.poster = 'assets/images/env_' + env.key + '.webp';
                img.src = 'assets/video/env_' + env.key + '.mp4';
                img.setAttribute('aria-label', env.name + ': successful rollout and goal observation');
                if (reduceMotion) img.pause(); else img.play().catch(() => {});
            }
            toggle.hidden = !env.long;
            toggle.querySelectorAll('button').forEach(b => b.classList.toggle('is-dark', b.dataset.h === horizon));

            const H = top + methods.length * rowH + axisH;
            const plotW = W - left - right;
            const xs = v => left + (v / 100) * plotW;

            chart.innerHTML = '';
            const svg = el('svg', {
                viewBox: '0 0 ' + W + ' ' + H,
                role: 'img',
                'aria-label': env.name + ' success rates (' + horizon + ' horizon)',
            }, chart);

            const grid = el('g', { class: 'chart-grid' }, svg);
            const axis = el('g', { class: 'chart-axis' }, svg);
            [0, 25, 50, 75, 100].forEach(t => {
                el('line', { x1: xs(t), x2: xs(t), y1: top, y2: top + methods.length * rowH }, grid);
                const lbl = el('text', { x: xs(t), y: H - 8, 'text-anchor': 'middle' }, axis);
                lbl.textContent = t;
            });

            const bars = [];
            methods.forEach((m, i) => {
                const v = data[m.key];
                const y = top + i * rowH + (rowH - barH) / 2;
                const g = el('g', { class: 'bar-row' }, svg);
                const name = el('text', { x: left - 10, y: y + barH / 2 + 4, 'text-anchor': 'end', class: 'chart-label' }, g);
                name.textContent = m.label;
                if (m.ours) name.setAttribute('style', 'font-weight:700;fill:#2c3e50');

                const path = el('path', { class: 'bar', fill: m.ours ? COLORS.ours : COLORS.base }, g);
                const val = el('text', { y: y + barH / 2 + 4, class: 'chart-value' }, g);
                bars.push({ m, v, y, path, val, from: shown[m.key] || 0 });

                const hit = el('rect', { class: 'bar-hit', x: 0, y: top + i * rowH, width: W, height: rowH }, g);
                const tip = () => key(m.ours ? COLORS.ours : COLORS.base) + '<b>' + m.label + '</b>: ' +
                    fmt(v) + '% success' +
                    '<br><span style="opacity:.75">' + env.name + (env.long ? ', ' + horizon + ' horizon' : '') + '</span>';
                hit.addEventListener('pointerenter', e => showTooltip(tip(), e));
                hit.addEventListener('pointermove', moveTooltip);
                hit.addEventListener('pointerleave', e => { if (!touchKeepsTip(e)) hideTooltip(); });
            });

            el('line', { class: 'chart-baseline', x1: left, x2: left, y1: top, y2: top + methods.length * rowH }, svg);

            const next = {};
            tween(450, t => {
                bars.forEach(b => {
                    const cur = b.from + (b.v - b.from) * t;
                    b.path.setAttribute('d', hbarPath(left, b.y, xs(cur) - left, barH));
                    b.val.setAttribute('x', xs(cur) + 6);
                    b.val.textContent = fmt(t === 1 ? b.v : Math.round(cur * 10) / 10);
                });
            });
            bars.forEach(b => { next[b.m.key] = b.v; });
            shown = next;
        }

        update();
        onRelayout(() => { shown = {}; update(); });
    }

    // ---------------------------------------------------------------------
    // Generic line chart (used for ablations)
    // ---------------------------------------------------------------------

    function lineChart(container, cfg) {
        const phone = phoneMQ.matches;
        const W = phone ? phoneWidth(container) : 800, H = phone ? 290 : 340;
        const legendItems = cfg.series.concat(cfg.refs || []);
        const hasLegend = legendItems.length >= 2 && cfg.legend !== false;
        const m = { top: hasLegend ? 30 : 18, right: cfg.endLabels ? (phone ? 92 : 112) : 20, bottom: 44, left: 48 };

        container.innerHTML = '';
        const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria }, container);

        // Legend (always present for >= 2 series); wraps onto more rows on phones
        if (hasLegend) {
            const lg = el('g', {}, svg);
            let lx = m.left, ly = 0;
            legendItems.forEach(s => {
                const line = el('line', { x1: lx, x2: lx + 16, y1: ly + 6, y2: ly + 6, stroke: s.color, 'stroke-width': 2 }, lg);
                const t = el('text', { x: lx + 22, y: ly + 10, class: 'chart-label' }, lg);
                t.textContent = s.name;
                const w = 22 + (t.getComputedTextLength() || s.name.length * 6.4);
                if (phone && lx > m.left && lx + w > W - 8) {
                    lx = m.left; ly += 18;
                    line.setAttribute('x1', lx); line.setAttribute('x2', lx + 16);
                    line.setAttribute('y1', ly + 6); line.setAttribute('y2', ly + 6);
                    t.setAttribute('x', lx + 22); t.setAttribute('y', ly + 10);
                }
                lx += w + 18;
            });
            m.top += ly;
        }
        const pw = W - m.left - m.right, ph = H - m.top - m.bottom;

        let xpos;
        if (cfg.xScale === 'log') {
            const lo = Math.log(cfg.x[0]), hi = Math.log(cfg.x[cfg.x.length - 1]);
            xpos = v => m.left + (Math.log(v) - lo) / (hi - lo) * pw;
        } else if (cfg.xScale === 'linear') {
            const lo = cfg.xDomain[0], hi = cfg.xDomain[1];
            xpos = v => m.left + (v - lo) / (hi - lo) * pw;
        } else {
            xpos = v => m.left + cfg.x.indexOf(v) / (cfg.x.length - 1) * pw;
        }
        const [y0, y1] = cfg.yDomain;
        const ypos = v => m.top + (1 - (v - y0) / (y1 - y0)) * ph;

        const grid = el('g', { class: 'chart-grid' }, svg);
        const axis = el('g', { class: 'chart-axis' }, svg);
        cfg.yTicks.forEach(t => {
            el('line', { x1: m.left, x2: m.left + pw, y1: ypos(t), y2: ypos(t) }, grid);
            const lbl = el('text', { x: m.left - 8, y: ypos(t) + 4, 'text-anchor': 'end' }, axis);
            lbl.textContent = t;
        });
        (cfg.xTicks || cfg.x).forEach(t => {
            const lbl = el('text', { x: xpos(t), y: m.top + ph + 18, 'text-anchor': 'middle' }, axis);
            lbl.textContent = cfg.xFormat ? cfg.xFormat(t) : t;
        });
        const xl = el('text', { x: m.left + pw / 2, y: H - 6, 'text-anchor': 'middle', class: 'chart-label' }, svg);
        xl.textContent = cfg.xLabel;
        const yl = el('text', {
            x: -(m.top + ph / 2), y: 13, transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'chart-label',
        }, svg);
        yl.textContent = cfg.yLabel;
        el('line', { class: 'chart-baseline', x1: m.left, x2: m.left + pw, y1: m.top + ph, y2: m.top + ph }, svg);

        // Reference lines
        (cfg.refs || []).forEach(r => {
            el('line', { class: 'ref-line', x1: m.left, x2: m.left + pw, y1: ypos(r.y), y2: ypos(r.y), stroke: r.color, 'stroke-opacity': 0.7 }, svg);
            const t = el('text', { x: m.left + 6, y: ypos(r.y) - 6, class: 'chart-label' }, svg);
            t.textContent = r.name + ': ' + fmt(r.y) + '%';
            if (r.ours) t.setAttribute('style', 'font-weight:700;fill:#2c3e50');
        });

        // Series
        const hoverGuide = el('line', { class: 'hover-guide', y1: m.top, y2: m.top + ph, visibility: 'hidden' }, svg);
        cfg.series.forEach(s => {
            const pts = cfg.x.map((x, i) => [xpos(x), ypos(s.y[i])]);
            const path = el('path', { class: 'line', stroke: s.color, d: 'M' + pts.map(p => p.join(',')).join('L') }, svg);
            if (!reduceMotion) {
                const len = path.getTotalLength ? path.getTotalLength() : 0;
                if (len) {
                    path.style.strokeDasharray = len;
                    path.style.strokeDashoffset = len;
                    path.getBoundingClientRect();
                    path.style.transition = 'stroke-dashoffset 0.7s ease-out';
                    requestAnimationFrame(() => { path.style.strokeDashoffset = 0; });
                }
            }
            pts.forEach(p => el('circle', { class: 'line-dot', cx: p[0], cy: p[1], r: 4.5, fill: s.color }, svg));
            if (cfg.endLabels) {
                const last = pts[pts.length - 1];
                const t = el('text', { x: last[0] + 10, y: last[1] + 4, class: 'chart-label' }, svg);
                t.textContent = (s.short || s.name) + ' · ' + s.y[s.y.length - 1].toFixed(1);
            }
        });

        // Hover columns: one hit target per x value showing all series
        cfg.x.forEach((x, i) => {
            const prev = i > 0 ? xpos(cfg.x[i - 1]) : m.left;
            const next = i < cfg.x.length - 1 ? xpos(cfg.x[i + 1]) : m.left + pw;
            const cx = xpos(x);
            const x0 = i === 0 ? m.left - 10 : (prev + cx) / 2;
            const x1 = i === cfg.x.length - 1 ? m.left + pw + 10 : (cx + next) / 2;
            const hit = el('rect', { class: 'hover-col', x: x0, y: m.top, width: x1 - x0, height: ph }, svg);
            const html = () => '<b>' + cfg.xLabel + ' = ' + (cfg.xFormat ? cfg.xFormat(x) : x) + '</b><br>' +
                cfg.series.slice().sort((a, b) => b.y[i] - a.y[i])
                    .map(s => key(s.color) + s.name + ': ' + fmt(s.y[i]) + '%').join('<br>');
            hit.addEventListener('pointerenter', e => {
                hoverGuide.setAttribute('x1', cx);
                hoverGuide.setAttribute('x2', cx);
                hoverGuide.setAttribute('visibility', 'visible');
                showTooltip(html(), e);
            });
            hit.addEventListener('pointermove', moveTooltip);
            hit.addEventListener('pointerleave', e => {
                hoverGuide.setAttribute('visibility', 'hidden');
                if (!touchKeepsTip(e)) hideTooltip();
            });
        });
    }

    function initAblations() {
        const beta0 = document.getElementById('chart-beta0');
        const compute = document.getElementById('chart-compute');
        const sweep = document.getElementById('chart-sweep');
        if (!beta0) return;

        const drawn = {};
        function drawBeta0() {
            lineChart(beta0, {
                aria: 'Success rate over NFE with and without exploration term',
                x: BETA0.x, series: BETA0.series, endLabels: true,
                xLabel: 'NFE', yLabel: 'Success rate (%)',
                yDomain: [45, 90], yTicks: [50, 60, 70, 80, 90],
            });
        }
        function drawCompute() {
            lineChart(compute, {
                aria: 'LeWM success rate over number of CEM candidates compared to EpicWorldModel',
                x: COMPUTE.x, series: COMPUTE.series, refs: COMPUTE.refs, endLabels: true, legend: false,
                xScale: 'log', xLabel: 'LeWM CEM candidates', yLabel: 'Success rate (%)',
                xFormat: v => v.toLocaleString('en-US'),
                yDomain: [55, 90], yTicks: [60, 70, 80, 90],
            });
        }
        let sweepEnv = 'pointmaze';
        function drawSweep() {
            const d = SWEEP.envs[sweepEnv];
            lineChart(sweep, {
                aria: 'Success rate over disagreement weight beta for NFE 1, 2 and 4',
                x: SWEEP.x, xScale: 'linear', xDomain: [0.05, 1.05],
                series: [
                    { name: 'NFE = 1', color: COLORS.nfe1, y: d.nfe1 },
                    { name: 'NFE = 2', color: COLORS.nfe2, y: d.nfe2 },
                    { name: 'NFE = 4', color: COLORS.nfe4, y: d.nfe4 },
                ],
                xLabel: 'β', yLabel: 'Success rate (%)',
                yDomain: [0, 100], yTicks: [0, 25, 50, 75, 100],
            });
        }

        const draw = { 'abl-beta0': drawBeta0, 'abl-compute': drawCompute, 'abl-sweep': drawSweep };

        // Draw lazily the first time a panel is visible so the line animation is seen.
        function drawIfVisible(id) {
            if (drawn[id]) return;
            drawn[id] = true;
            draw[id]();
        }
        document.querySelectorAll('.mesh-scene-tabs[data-tabgroup="ablation"] .mesh-scene-tab').forEach(tab => {
            tab.addEventListener('click', () => drawIfVisible(tab.dataset.target));
        });

        const io = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const active = document.querySelector('.fig-panels[data-tabgroup="ablation"] .fig-panel.active');
                    if (active) drawIfVisible(active.id);
                    io.disconnect();
                }
            });
        }, { threshold: 0.3 }) : null;
        if (io) io.observe(document.querySelector('.fig-panels[data-tabgroup="ablation"]'));
        else drawIfVisible('abl-beta0');

        onRelayout(() => {
            Object.keys(drawn).forEach(id => {
                if (!drawn[id]) return;
                if (document.getElementById(id).classList.contains('active')) draw[id]();
                else drawn[id] = false;
            });
        });

        document.querySelectorAll('#sweep-toggle button').forEach(b => {
            b.addEventListener('click', () => {
                sweepEnv = b.dataset.env;
                document.querySelectorAll('#sweep-toggle button').forEach(x => x.classList.toggle('is-dark', x === b));
                drawSweep();
            });
        });
    }

    // ---------------------------------------------------------------------
    // Proposition 1: interactive variance plot
    // ---------------------------------------------------------------------

    function initVariance() {
        const box = document.getElementById('variance-plot');
        const slider = document.getElementById('sigma-slider');
        if (!box) return;

        const m = { top: 16, right: 16, bottom: 40, left: 44 };
        const f = (tau, s2) => s2 / ((1 - tau) * (1 - tau) + tau * tau * s2);
        let W, H, pw, ph, grid, axis, ghost, ghostLbl, curve, peak, peakLbl, yTickNodes;

        function build() {
            const phone = phoneMQ.matches;
            W = phone ? phoneWidth(box) : 760;
            H = phone ? 220 : 230;
            pw = W - m.left - m.right;
            ph = H - m.top - m.bottom;
            box.innerHTML = '';
            yTickNodes = [];

            const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Conditional target variance over flow step' }, box);
            grid = el('g', { class: 'chart-grid' }, svg);
            axis = el('g', { class: 'chart-axis' }, svg);
            ghost = el('path', { class: 'line', stroke: COLORS.ghost, 'stroke-width': 2 }, svg);
            ghostLbl = el('text', { class: 'chart-label', 'font-size': 11 }, svg);
            curve = el('path', { class: 'line', stroke: COLORS.ink, 'stroke-width': 2.5 }, svg);
            peak = el('circle', { class: 'line-dot', r: 5, fill: COLORS.ours }, svg);
            peakLbl = el('text', { class: 'chart-value' }, svg);
            el('line', { class: 'chart-baseline', x1: m.left, x2: m.left + pw, y1: m.top + ph, y2: m.top + ph }, svg);

            [0, 0.25, 0.5, 0.75, 1].forEach(t => {
                const x = m.left + t * pw;
                const lbl = el('text', { x, y: m.top + ph + 16, 'text-anchor': 'middle' }, axis);
                lbl.textContent = t;
            });
            const xl = el('text', { x: m.left + pw / 2, y: H - 4, 'text-anchor': 'middle', class: 'chart-label' }, svg);
            xl.textContent = 'flow step τ';
            const yl = el('text', { x: -(m.top + ph / 2), y: 12, transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'chart-label' }, svg);
            yl.textContent = 'Var(v | z(τ)) per dim';
        }

        function niceTicks(max) {
            const raw = max / 4;
            const mag = Math.pow(10, Math.floor(Math.log10(raw)));
            const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => raw <= s);
            const ticks = [];
            for (let v = 0; v <= max + 1e-9; v += step) ticks.push(+v.toFixed(6));
            return ticks;
        }

        function render() {
            const s2 = Math.pow(10, parseFloat(slider.value));
            const ymax = Math.max(3, (1 + s2) * 1.15);
            const xs = t => m.left + t * pw;
            const ys = v => m.top + (1 - v / ymax) * ph;

            yTickNodes.forEach(n => n.remove());
            yTickNodes = [];
            niceTicks(ymax).forEach(t => {
                if (t > ymax) return;
                yTickNodes.push(el('line', { x1: m.left, x2: m.left + pw, y1: ys(t), y2: ys(t) }, grid));
                const lbl = el('text', { x: m.left - 8, y: ys(t) + 4, 'text-anchor': 'end' }, axis);
                lbl.textContent = t;
                yTickNodes.push(lbl);
            });

            const path = s => {
                let d = '';
                for (let i = 0; i <= 120; i++) {
                    const t = i / 120;
                    d += (i ? 'L' : 'M') + xs(t).toFixed(2) + ',' + ys(f(t, s)).toFixed(2);
                }
                return d;
            };
            ghost.setAttribute('d', path(1));
            ghostLbl.setAttribute('x', xs(0.5));
            ghostLbl.setAttribute('y', ys(2) - 8);
            ghostLbl.setAttribute('text-anchor', 'middle');
            ghostLbl.textContent = Math.abs(s2 - 1) > 0.05 ? 'SIGReg, σ² = 1' : '';
            curve.setAttribute('d', path(s2));

            const tPeak = 1 / (1 + s2);
            peak.setAttribute('cx', xs(tPeak));
            peak.setAttribute('cy', ys(1 + s2));
            const right = tPeak > 0.6;
            peakLbl.setAttribute('x', xs(tPeak) + (right ? -10 : 10));
            peakLbl.setAttribute('y', ys(1 + s2) + (ys(1 + s2) < m.top + 14 ? 16 : -8));
            peakLbl.setAttribute('text-anchor', right ? 'end' : 'start');
            peakLbl.textContent = 'max ' + (1 + s2).toFixed(2);

            document.getElementById('sigma-val').textContent = s2.toFixed(2);
            document.getElementById('peak-val').textContent = (1 + s2).toFixed(2);
        }

        slider.addEventListener('input', render);
        build();
        render();
        onRelayout(() => { build(); render(); });
    }

    // ---------------------------------------------------------------------
    // RoboCasa tables
    // ---------------------------------------------------------------------

    // ---------------------------------------------------------------------
    // Grouped column chart (RoboCasa)
    // ---------------------------------------------------------------------

    // Column path with a 4px rounded top and a square baseline.
    function vbarPath(x, base, w, h) {
        if (h <= 0) return '';
        const r = Math.min(4, w / 2, h);
        return 'M' + x + ',' + base +
            'v' + (-(h - r)) +
            'a' + r + ',' + r + ' 0 0 1 ' + r + ',' + (-r) +
            'h' + (w - 2 * r) +
            'a' + r + ',' + r + ' 0 0 1 ' + r + ',' + r +
            'v' + (h - r) + 'z';
    }

    // cfg: { groups: [{label, sub, values: [..], tips: [..], summary}], series: [{label, color}],
    //        aria, yLabel, xLabel, xHint }
    function groupedBars(container, cfg) {
        // Reserve an extra label row when groups carry a sub-label (e.g. episode counts).
        const hasSub = cfg.groups.some(g => g.sub);
        // Phones: drawn at on-screen width, legend and axis title wrap, the height follows the content.
        const phone = phoneMQ.matches;
        const m = phone ? { top: 40, right: 8, bottom: 0, left: 40 } : { top: 40, right: 12, bottom: hasSub ? 78 : 62, left: 48 };
        const W = phone ? phoneWidth(container) : 800;
        let H = 282 + m.bottom;

        container.innerHTML = '';
        const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria }, container);

        // Legend
        let lx = m.left, ly = 0;
        cfg.series.forEach(s => {
            const sw = el('rect', { x: lx, y: ly + 6, width: 12, height: 12, rx: 3, fill: s.color }, svg);
            const t = el('text', { x: lx + 18, y: ly + 16, class: 'chart-label' }, svg);
            t.textContent = s.label;
            if (s.ours) t.setAttribute('style', 'font-weight:700;fill:#2c3e50');
            const w = 18 + (t.getComputedTextLength() || s.label.length * 6.6);
            if (phone && lx > m.left && lx + w > W - m.right) {
                lx = m.left; ly += 18;
                sw.setAttribute('x', lx); sw.setAttribute('y', ly + 6);
                t.setAttribute('x', lx + 18); t.setAttribute('y', ly + 16);
            }
            lx += w + 22;
        });
        m.top += ly;

        const pw = W - m.left - m.right, ph = phone ? 220 : H - m.top - m.bottom;
        const ys = v => m.top + (1 - v / 100) * ph;
        const base = m.top + ph;
        const k = cfg.series.length;
        const groupW = pw / cfg.groups.length;
        const gap = 2;
        const barW = Math.min(24, (groupW * 0.72 - gap * (k - 1)) / k);
        const clusterW = k * barW + (k - 1) * gap;

        const grid = el('g', { class: 'chart-grid' }, svg);
        const axis = el('g', { class: 'chart-axis' }, svg);
        [0, 25, 50, 75, 100].forEach(t => {
            el('line', { x1: m.left, x2: m.left + pw, y1: ys(t), y2: ys(t) }, grid);
            const lbl = el('text', { x: m.left - 8, y: ys(t) + 4, 'text-anchor': 'end' }, axis);
            lbl.textContent = t;
        });
        const yl = el('text', { x: -(m.top + ph / 2), y: 13, transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'chart-label' }, svg);
        yl.textContent = cfg.yLabel;

        const bars = [];
        cfg.groups.forEach((g, gi) => {
            const gx = m.left + gi * groupW;
            const cx = gx + groupW / 2;
            if (g.summary) {
                el('line', { x1: gx, x2: gx, y1: m.top, y2: base + (hasSub ? 40 : 26), stroke: '#ccc', 'stroke-width': 1 }, svg);
            }
            const lbl = el('text', { x: cx, y: base + 18, 'text-anchor': 'middle', class: 'chart-label' }, svg);
            lbl.textContent = phone ? g.label.replace(/ \u2013 /g, '\u2013') : g.label;
            if (g.summary) lbl.setAttribute('style', 'font-weight:700;fill:#333');
            if (g.sub) {
                const sub = el('text', { x: cx, y: base + 34, 'text-anchor': 'middle', class: 'chart-label', 'font-size': 11, fill: '#888' }, svg);
                sub.textContent = g.sub;
            }
            g.values.forEach((v, si) => {
                const s = cfg.series[si];
                const x = cx - clusterW / 2 + si * (barW + gap);
                const path = el('path', { class: 'bar', fill: s.color }, svg);
                bars.push({ path, x, v });
                if (v === 0) {
                    // A zero-height bar is invisible; label it so it doesn't read as missing.
                    const z = el('text', { x: x + barW / 2, y: base - 5, 'text-anchor': 'middle', class: 'chart-label', 'font-size': 11 }, svg);
                    z.textContent = '0';
                }
                const hit = el('rect', { class: 'bar-hit', x: x - gap / 2, y: m.top, width: barW + gap, height: ph }, svg);
                const html = '<span class="tt-key" style="background:' + s.color + '"></span><b>' + s.label + '</b>: ' +
                    g.tips[si] + '<br><span style="opacity:.75">' + cfg.groupName + ': ' + g.label + '</span>';
                hit.addEventListener('pointerenter', e => { path.style.opacity = 0.8; showTooltip(html, e); });
                hit.addEventListener('pointermove', moveTooltip);
                hit.addEventListener('pointerleave', e => { path.style.opacity = ''; if (!touchKeepsTip(e)) hideTooltip(); });
            });
        });
        el('line', { class: 'chart-baseline', x1: m.left, x2: m.left + pw, y1: base, y2: base }, svg);

        // x-axis title centered under the non-summary groups, with a hint for the difficulty direction
        if (cfg.xLabel && phone) {
            // Centered under the whole plot, wrapped, with the hint on its own line.
            const attrs = { x: m.left + pw / 2, y: base + (hasSub ? 40 : 26) + 20, 'text-anchor': 'middle', class: 'chart-label', style: 'font-weight:600;fill:#333' };
            const lines = wrapText(svg, cfg.xLabel.split(' '), pw, attrs, 16);
            let y = attrs.y + (lines.length - 1) * 16;
            if (cfg.xHint) {
                y += 16;
                const hint = el('text', { x: attrs.x, y, 'text-anchor': 'middle', class: 'chart-label', style: 'fill:#888' }, svg);
                hint.textContent = '(' + cfg.xHint + ' \u2192)';
            }
            H = y + 10;
            svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
        } else if (phone) {
            H = base + (hasSub ? 40 : 26) + 10;
            svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
        } else if (cfg.xLabel) {
            const nMain = cfg.groups.filter(g => !g.summary).length;
            const x0 = m.left, x1 = m.left + nMain * groupW;
            const ty = H - 10;
            const title = el('text', { x: (x0 + x1) / 2, y: ty, 'text-anchor': 'middle', class: 'chart-label', style: 'font-weight:600;fill:#333' }, svg);
            title.textContent = cfg.xLabel;
            if (cfg.xHint) {
                const hint = el('tspan', { dx: 10, style: 'font-weight:400;fill:#888' }, title);
                hint.textContent = '(' + cfg.xHint + ' \u2192)';
            }
        }

        const draw = t => bars.forEach(b => b.path.setAttribute('d', vbarPath(b.x, base, barW, (base - ys(b.v)) * t)));
        draw(0);
        // Grow the bars once the chart scrolls into view.
        if ('IntersectionObserver' in window && !reduceMotion) {
            const io = new IntersectionObserver(entries => {
                if (entries.some(e => e.isIntersecting)) { io.disconnect(); tween(600, draw); }
            }, { threshold: 0.3 });
            io.observe(container);
        } else {
            draw(1);
        }
    }

    function initRobocasaCharts() {
        drawRobocasaCharts();
        onRelayout(drawRobocasaCharts);
    }

    function drawRobocasaCharts() {
        const diff = document.getElementById('chart-difficulty');
        if (diff) {
            groupedBars(diff, {
                aria: 'RoboCasa success rate by start distance for five methods',
                yLabel: 'Success rate (%)',
                xLabel: 'Initial distance between robot and fridge',
                xHint: 'farther = harder',
                groupName: 'Start distance',
                series: DIFFICULTY.columns,
                groups: DIFFICULTY.rows.map(r => ({
                    label: r.label,
                    summary: !!r.avg,
                    values: r.values,
                    tips: r.values.map(v => v.toFixed(1) + '% success'),
                })),
            });
        }
        const vis = document.getElementById('chart-visibility');
        if (vis) {
            // Ordered from fully visible to hidden, so difficulty increases left to right as in the distance chart.
            const rows = VISIBILITY.rows.slice().reverse()
                .concat([{ label: 'Pooled', n: VISIBILITY.pooled.n, s: VISIBILITY.pooled.s, summary: true }]);
            groupedBars(vis, {
                aria: 'RoboCasa success rate by initial goal visibility for three methods',
                yLabel: 'Success rate (%)',
                xLabel: 'Fraction of the fridge visible in the first observation',
                xHint: 'less visible = harder',
                groupName: 'Initial visibility',
                series: VISIBILITY.columns,
                groups: rows.map(r => ({
                    label: r.label,
                    sub: 'n = ' + r.n,
                    summary: !!r.summary,
                    values: r.s.map(s => 100 * s / r.n),
                    tips: r.s.map(s => s + '/' + r.n + ' episodes (' + (100 * s / r.n).toFixed(1) + '%)'),
                })),
            });
        }
    }

    // ---------------------------------------------------------------------
    // Uncertainty explainer video (two PointMaze episodes)
    // ---------------------------------------------------------------------

    function initAnalysisVideo() {
        const video = document.getElementById('analysis-video');
        const toggle = document.getElementById('analysis-toggle');
        if (!video || !toggle) return;

        toggle.querySelectorAll('button').forEach(b => {
            b.addEventListener('click', () => {
                const ep = b.dataset.ep;
                toggle.querySelectorAll('button').forEach(t => t.classList.toggle('active', t === b));
                video.poster = 'assets/images/posters/uncertainty_' + ep + '.webp';
                video.src = 'assets/video/uncertainty_' + ep + '.mp4';
                if (!reduceMotion) video.play().catch(() => {});
            });
        });

        // Play while on screen, pause when scrolled away.
        if ('IntersectionObserver' in window && !reduceMotion) {
            new IntersectionObserver(entries => {
                entries.forEach(e => {
                    if (e.isIntersecting) video.play().catch(() => {}); else video.pause();
                });
            }, { threshold: 0.5 }).observe(video);
        }
    }

    // ---------------------------------------------------------------------
    // RoboCasa video carousel (from the WorldFlow3D page)
    // ---------------------------------------------------------------------

    function initSceneCarousel() {
        const carousel = document.getElementById('sceneCarousel');
        const dots = document.querySelectorAll('#sceneCarouselDots .scene-dot');
        if (!carousel || !dots.length) return;

        // Drag to scroll
        let isDown = false, startX, scrollLeft;
        carousel.addEventListener('mousedown', e => {
            isDown = true;
            carousel.classList.add('grabbing');
            startX = e.pageX - carousel.offsetLeft;
            scrollLeft = carousel.scrollLeft;
        });
        carousel.addEventListener('mouseleave', () => { isDown = false; carousel.classList.remove('grabbing'); });
        carousel.addEventListener('mouseup', () => { isDown = false; carousel.classList.remove('grabbing'); });
        carousel.addEventListener('mousemove', e => {
            if (!isDown) return;
            e.preventDefault();
            const x = e.pageX - carousel.offsetLeft;
            carousel.scrollLeft = scrollLeft - (x - startX);
        });

        // Update active dot on scroll
        function updateDots() {
            const items = carousel.querySelectorAll('.scene-carousel-item');
            const center = carousel.scrollLeft + carousel.offsetWidth / 2;
            let closest = 0, minDist = Infinity;
            items.forEach((item, i) => {
                const dist = Math.abs(item.offsetLeft + item.offsetWidth / 2 - center);
                if (dist < minDist) { minDist = dist; closest = i; }
            });
            dots.forEach((d, i) => d.classList.toggle('active', i === closest));
        }
        carousel.addEventListener('scroll', updateDots, { passive: true });

        // Click dot to scroll to video
        dots.forEach(dot => {
            dot.addEventListener('click', () => {
                const idx = parseInt(dot.dataset.index, 10);
                const item = carousel.querySelectorAll('.scene-carousel-item')[idx];
                if (item) {
                    const offset = item.offsetLeft - (carousel.offsetWidth - item.offsetWidth) / 2;
                    carousel.scrollTo({ left: offset, behavior: reduceMotion ? 'auto' : 'smooth' });
                }
            });
        });
    }

    // ---------------------------------------------------------------------
    // Math
    // ---------------------------------------------------------------------

    function renderMath() {
        if (typeof renderMathInElement !== 'function') return;
        renderMathInElement(document.body, {
            delimiters: [
                { left: '\\[', right: '\\]', display: true },
                { left: '\\(', right: '\\)', display: false },
            ],
            ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'svg'],
            throwOnError: false,
        });
    }

    initNav();
    initTabs();
    initBenchmark();
    initVariance();
    initSceneCarousel();
    initAnalysisVideo();
    initRobocasaCharts();
    initAblations();
    // KaTeX scripts are deferred and run before DOMContentLoaded.
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', renderMath);
    } else {
        renderMath();
    }
})();
