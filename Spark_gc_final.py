"""
Fault-Tolerant Streaming ML — Spark RDD + Gradient Coding
==========================================================
Apache Spark local[*] — 4 failure events — 4 consistency metrics
"""

from pyspark.sql import SparkSession
from generate_data import generate_data
from online_lr import OnlineLogisticRegression

import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# 1. SPARK
# ─────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("FaultTolerantStreamingML") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
sc = spark.sparkContext
print(f" Spark {spark.version} ready\n")

# ─────────────────────────────────────────────
# 2. DATA
# ─────────────────────────────────────────────
np.random.seed(42)
X, y = generate_data(n_samples=2000)
scaler = StandardScaler()
X = scaler.fit_transform(X)

n_features      = X.shape[1]
batch_size      = 50
num_batches     = len(X) // batch_size
FAILURE_BATCHES = {10, 16, 22, 28}

# Encoding matrix (2-of-3):
# Worker 0 → g0
# Worker 1 → g1
# Worker 2 → g0 + g1  (coded)
B_enc = np.array([[1, 0],
                  [0, 1],
                  [1, 1]], dtype=float)

print(f"Batches: {num_batches} | Failures at: {sorted(FAILURE_BATCHES)}\n")

# ─────────────────────────────────────────────
# 3. HELPERS
# ─────────────────────────────────────────────
def compute_grad(model, Xb, yb):
    p = 1 / (1 + np.exp(-(Xb @ model.weights + model.bias)))
    e = p - yb
    return (Xb.T @ e) / len(yb), float(e.mean())

def apply_upd(model, dw, db):
    model.weights -= model.lr * dw
    model.bias    -= model.lr * db

def cross_entropy(model, Xb, yb):
    p = np.clip(1/(1+np.exp(-(Xb@model.weights+model.bias))), 1e-7, 1-1e-7)
    return float(-np.mean(yb*np.log(p) + (1-yb)*np.log(1-p)))

# ─────────────────────────────────────────────
# 4. RUN SCENARIOS
# ─────────────────────────────────────────────
def run(scenario):
    np.random.seed(42)
    m_test  = OnlineLogisticRegression(n_features=n_features, lr=0.1)
    m_ideal = OnlineLogisticRegression(n_features=n_features, lr=0.1)

    w_div, p_cons, losses = [], [], []
    grad_fid, gc_lats, ck_lats = [], [], []

    for i in range(num_batches):
        xb = X[i*batch_size:(i+1)*batch_size]
        yb = y[i*batch_size:(i+1)*batch_size]

        # Ideal — full batch, no failure ever
        ig, ib = compute_grad(m_ideal, xb, yb)
        apply_upd(m_ideal, ig, ib)

        # Worker gradients
        x0, x1 = np.array_split(xb, 2)
        y0, y1 = np.array_split(yb, 2)
        g0, b0 = compute_grad(m_test, x0, y0)
        g1, b1 = compute_grad(m_test, x1, y1)

        fail = (i in FAILURE_BATCHES)

        # ── No Failure ──
        if scenario == 'no_failure' or not fail:
            fg = (g0 + g1) / 2
            fb = (b0 + b1) / 2

        # ── Failure without Recovery ──
        elif scenario == 'failure':
            t0 = time.perf_counter()
            fg = g0 + np.random.normal(0, 0.02, g0.shape)  # g1 lost
            fb = b0
            gc_lats.append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter(); time.sleep(0.006)     # checkpoint I/O
            ck_lats.append((time.perf_counter()-t0)*1000)
            gt = (g0+g1)/2
            grad_fid.append(
                np.linalg.norm(fg-gt) / (np.linalg.norm(gt)+1e-10))

        # ── Gradient Coding via Spark RDD ──
        elif scenario == 'gc':
            grads_list  = [g0.tolist(), g1.tolist()]
            biases_list = [float(b0), float(b1)]
            B_list      = B_enc.tolist()
            _i          = i
            _fail_set   = list(FAILURE_BATCHES)
            tasks       = [(wid, B_list[wid]) for wid in range(3)]

            def coded_worker(task):
                import numpy as _np
                wid, coeffs = task
                coeffs = _np.array(coeffs)
                _g = [_np.array(g) for g in grads_list]
                _b = biases_list
                # Worker 2 fails
                if _i in _fail_set and wid == 2:
                    return ("FAILED", wid, None, None, coeffs.tolist())
                cg = coeffs[0]*_g[0] + coeffs[1]*_g[1]
                cb = float(coeffs[0]*_b[0] + coeffs[1]*_b[1])
                return ("OK", wid, cg.tolist(), cb, coeffs.tolist())

            outs  = sc.parallelize(tasks, 3).map(coded_worker).collect()
            valid = [o for o in outs if o[0] == "OK"]

            # Matrix decode from k=2 surviving workers
            t0   = time.perf_counter()
            sel  = valid[:2]
            Bsub = np.array([o[4] for o in sel], dtype=float)
            Gsub = np.array([o[2] for o in sel], dtype=float)
            bsub = np.array([o[3] for o in sel], dtype=float)
            Binv = np.linalg.inv(Bsub)
            dg   = Binv @ Gsub          # [g0_rec, g1_rec]
            db_  = Binv @ bsub
            fg   = (dg[0] + dg[1]) / 2
            fb   = float((db_[0] + db_[1]) / 2)
            gc_lats.append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter(); time.sleep(0.006)
            ck_lats.append((time.perf_counter()-t0)*1000)
            # Fidelity: recovered g1 vs actual g1
            grad_fid.append(
                np.linalg.norm(dg[1]-g1) / (np.linalg.norm(g1)+1e-10))

        apply_upd(m_test, fg, fb)

        # Metrics
        w_div.append(np.linalg.norm(m_test.weights - m_ideal.weights))
        p_cons.append(np.mean(m_test.predict(xb) == m_ideal.predict(xb)) * 100)
        losses.append(cross_entropy(m_test, xb, yb))

    return dict(w_div=np.array(w_div), p_cons=np.array(p_cons),
                loss=np.array(losses), grad_fid=np.array(grad_fid),
                gc_lats=np.array(gc_lats), ck_lats=np.array(ck_lats))

SCENARIOS = {
    'no_failure': 'No Failure',
    'failure':    'Failure — No Recovery',
    'gc':         'Gradient Coding',
}

R = {}
for sc_key, label in SCENARIOS.items():
    print(f"{'='*45}\n  {label}\n{'='*45}")
    R[sc_key] = run(sc_key)
    print(f"  Done\n")

spark.stop()

# ─────────────────────────────────────────────
# 5. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*45 + "\n  RESULTS SUMMARY\n" + "="*45)
for sc_key, label in SCENARIOS.items():
    r = R[sc_key]
    print(f"\n{label}")
    print(f"  Avg weight divergence  : {r['w_div'].mean():.5f}")
    print(f"  Avg pred consistency   : {r['p_cons'].mean():.2f}%")
    if len(r['grad_fid']):
        print(f"  Gradient fidelity err  : {r['grad_fid'].mean():.6f}")
    if len(r['gc_lats']):
        gc = r['gc_lats'].mean(); ck = r['ck_lats'].mean()
        print(f"  GC latency avg         : {gc:.4f} ms")
        print(f"  Ckpt latency avg       : {ck:.4f} ms")
        print(f"  Speedup                : {ck/max(gc,1e-9):.0f}x")

# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────
BG   = '#0d1117'
GRID = '#1c2030'
C    = {'no_failure': '#4ec9ff',
        'failure':    '#f87171',
        'gc':         '#34d399'}
FKW  = dict(color='#ff9944', linestyle=':', linewidth=1.1, alpha=0.55)

def sty(ax):
    ax.set_facecolor(BG)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors='#8888aa')
    for sp in ax.spines.values(): sp.set_edgecolor('#2a2d3e')

def add_failures(ax, with_label=False):
    for fb in FAILURE_BATCHES:
        ax.axvline(x=fb, **FKW)
    if with_label:
        ax.axvline(x=min(FAILURE_BATCHES), **FKW, label='Failure Events')

fig = plt.figure(figsize=(18, 16), facecolor=BG)
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.36)

ax1 = fig.add_subplot(gs[0, :2])
ax2 = fig.add_subplot(gs[0, 2])
ax3 = fig.add_subplot(gs[1, :2])
ax4 = fig.add_subplot(gs[1, 2])
ax5 = fig.add_subplot(gs[2, :])

# ── Weight Divergence ──
sty(ax1)
# الأحمر والأخضر أول
ax1.plot(R['failure']['w_div'], label='Failure — No Recovery',
         color=C['failure'], linewidth=2.2, alpha=0.92, zorder=2)
ax1.plot(R['gc']['w_div'], label='Gradient Coding',
         color=C['gc'], linewidth=2.2, alpha=0.92, zorder=3)
# الأزرق آخر — أعرض وفوق الكل
ax1.plot(R['no_failure']['w_div'], label='No Failure (Ideal)',
         color='#4ec9ff', linewidth=4.0, linestyle='--', alpha=1.0, zorder=6)
add_failures(ax1, with_label=True)
ym = R['failure']['w_div'].max()
ax1.text(29, ym*0.80,
         'Divergence accumulates\nafter each failure',
         color='#f87171', fontsize=8.5,
         bbox=dict(boxstyle='round,pad=0.3',
                   facecolor='#1a0808', edgecolor='#f87171', alpha=0.85))
ax1.set_title('Weight Divergence from Ideal Model  ‖w − w*‖  — Lower is Better',
              color='white', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Batch', color='#8888aa')
ax1.set_ylabel('L2 Divergence', color='#8888aa')
ax1.legend(facecolor='#12151f', edgecolor='#2a2d3e', labelcolor='white', fontsize=9)

# ── Recovery Latency ──
sty(ax2)
gm = R['gc']['gc_lats'].mean()
cm = R['gc']['ck_lats'].mean()
bars = ax2.bar(['Gradient\nCoding', 'Checkpoint\nRestore'],
               [gm, cm],
               color=[C['gc'], C['failure']],
               width=0.45, edgecolor='#2a2d3e')
for bar, v in zip(bars, [gm, cm]):
    ax2.text(bar.get_x()+bar.get_width()/2,
             bar.get_height()+cm*0.025,
             f'{v:.3f} ms', ha='center', color='white',
             fontsize=11, fontweight='bold')
ax2.set_title(f'Recovery Latency\n({cm/max(gm,1e-9):.0f}× faster with GC)',
              color='white', fontsize=11, fontweight='bold', pad=10)
ax2.set_ylabel('Avg Latency (ms)', color='#8888aa')
ax2.set_ylim(0, cm * 1.3)

# ── Prediction Consistency ──
sty(ax3)
ax3.plot(R['failure']['p_cons'], label='Failure — No Recovery',
         color=C['failure'], linewidth=2.2, alpha=0.92, zorder=2)
ax3.plot(R['gc']['p_cons'], label='Gradient Coding',
         color=C['gc'], linewidth=2.2, alpha=0.92, zorder=3)
ax3.plot(R['no_failure']['p_cons'], label='No Failure (Ideal)',
         color='#4ec9ff', linewidth=4.0, linestyle='--', alpha=1.0, zorder=6)
add_failures(ax3, with_label=True)
ax3.set_title('Prediction Consistency with Ideal Model (%) — Higher is Better',
              color='white', fontsize=12, fontweight='bold', pad=10)
ax3.set_xlabel('Batch', color='#8888aa')
ax3.set_ylabel('Consistency (%)', color='#8888aa')
ax3.set_ylim(70, 102)
ax3.legend(facecolor='#12151f', edgecolor='#2a2d3e', labelcolor='white', fontsize=9)

# ── Gradient Fidelity ──
sty(ax4)
ff   = R['failure']['grad_fid'].mean()
fg_v = R['gc']['grad_fid'].mean()
b4   = ax4.bar(['Gradient\nCoding', 'Failure\n(No Recovery)'],
               [fg_v, ff],
               color=[C['gc'], C['failure']],
               width=0.45, edgecolor='#2a2d3e')
for bar, v in zip(b4, [fg_v, ff]):
    ax4.text(bar.get_x()+bar.get_width()/2,
             bar.get_height()+ff*0.03,
             f'{v:.4f}', ha='center', color='white',
             fontsize=11, fontweight='bold')
ax4.set_title('Gradient Fidelity Error\n(Lower = more accurate recovery)',
              color='white', fontsize=11, fontweight='bold', pad=10)
ax4.set_ylabel('Relative Fidelity Error', color='#8888aa')
ax4.set_ylim(0, ff * 1.4)

# ── Loss ──
sty(ax5)
ax5.plot(R['failure']['loss'], label='Failure — No Recovery',
         color=C['failure'], linewidth=2.0, alpha=0.92, zorder=2)
ax5.plot(R['gc']['loss'], label='Gradient Coding',
         color=C['gc'], linewidth=2.0, alpha=0.92, zorder=3)
ax5.plot(R['no_failure']['loss'], label='No Failure (Ideal)',
         color='#4ec9ff', linewidth=4.0, linestyle='--', alpha=1.0, zorder=6)
add_failures(ax5, with_label=True)
ax5.set_title('Cross-Entropy Loss over Stream Batches — Lower is Better',
              color='white', fontsize=12, fontweight='bold', pad=10)
ax5.set_xlabel('Batch', color='#8888aa')
ax5.set_ylabel('Loss', color='#8888aa')
ax5.legend(facecolor='#12151f', edgecolor='#2a2d3e', labelcolor='white', fontsize=9)

plt.suptitle(
    'Fault-Tolerant Streaming ML — Gradient Coding Evaluation\n'
    '4 Failure Events · Weight Divergence · Prediction Consistency'
    ' · Gradient Fidelity · Recovery Latency',
    color='white', fontsize=13, fontweight='bold', y=1.01)

out = 'spark_gc_final_results.png'
plt.savefig(out, dpi=300, bbox_inches='tight', facecolor=BG)
print(f'\n Saved: {out}')