"""
Final Experiment — Original setup + Consistency Metrics
========================================================
نفس الـ data والـ model السابق (LR_SGD)
+ إضافة:
  1. Weight Divergence  ||w - w*||
  2. Prediction Consistency  %
  3. Gradient Fidelity Error
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score

np.random.seed(42)

# ── Data ──
X, y = make_classification(
    n_samples=10000, n_features=15, n_informative=8,
    n_redundant=3, n_classes=2, class_sep=0.6,
    flip_y=0.05, random_state=42
)

BATCH_SIZE      = 200
N_BATCHES       = len(X) // BATCH_SIZE
LR              = 0.08
FAILURE_BATCHES = {15, 20, 25, 30}
# ── Model ──
class LR_SGD:
    def __init__(self, d, lr):
        self.w  = np.zeros(d)
        self.lr = lr
    def sigmoid(self, z):
        return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))
    def grad(self, X, y):
        e = self.sigmoid(X @ self.w) - y
        return X.T @ e / len(y)
    def predict(self, X):
        return (self.sigmoid(X @ self.w) >= 0.5).astype(int)
    def loss(self, X, y):
        p = np.clip(self.sigmoid(X @ self.w), 1e-7, 1-1e-7)
        return -np.mean(y*np.log(p) + (1-y)*np.log(1-p))

# ── Runner ──
def run(scenario):
    model = LR_SGD(X.shape[1], LR)
    ideal = LR_SGD(X.shape[1], LR)

    accs, losses       = [], []
    w_div              = []   # ||w - w*|| L2
    p_cons             = []   # prediction consistency %
    grad_fid           = []   # gradient fidelity error
    gc_lats, ck_lats   = [], []

    for i in range(N_BATCHES):
        xb = X[i*BATCH_SIZE:(i+1)*BATCH_SIZE]
        yb = y[i*BATCH_SIZE:(i+1)*BATCH_SIZE]

        x0, x1, _ = np.array_split(xb, 3)
        y0, y1, _ = np.array_split(yb, 3)

        # Ideal — full batch always
        ideal.w -= LR * ideal.grad(xb, yb)

        # Worker gradients
        g0       = model.grad(x0, y0)
        g1_actual= model.grad(x1, y1)
        g_coded  = g0 + g1_actual   # coded worker pre-computes

        failure = (i in FAILURE_BATCHES)

        if scenario == 'no_failure' or not failure:
            final_g = (g0 + g1_actual) / 2

        elif scenario == 'failure_no_recovery':
            t0 = time.perf_counter()
            noise   = np.random.normal(0, 0.02, size=g0.shape)
            final_g = g0 + noise     # biased — g1 ضاعت
            gc_lats.append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter(); time.sleep(0.006)
            ck_lats.append((time.perf_counter()-t0)*1000)
            # Fidelity: كم الـ gradient المستخدم بعيد عن الصح
            g_true = (g0 + g1_actual) / 2
            grad_fid.append(
                np.linalg.norm(final_g - g_true) / (np.linalg.norm(g_true) + 1e-10)
            )

        elif scenario == 'gradient_coding':
            t0 = time.perf_counter()
            g1_rec  = g_coded - g0           # استرداد جبري
            final_g = (g0 + g1_rec) / 2
            gc_lats.append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter(); time.sleep(0.006)
            ck_lats.append((time.perf_counter()-t0)*1000)
            # Fidelity: g1_recovered vs g1_actual
            fid = np.linalg.norm(g1_rec - g1_actual) / (np.linalg.norm(g1_actual) + 1e-10)
            grad_fid.append(fid)

        model.w -= LR * final_g

        # Metrics
        accs.append(accuracy_score(yb, model.predict(xb)))
        losses.append(model.loss(xb, yb))
        w_div.append(np.linalg.norm(model.w - ideal.w))
        pred_m = model.predict(xb)
        pred_i = ideal.predict(xb)
        p_cons.append(np.mean(pred_m == pred_i) * 100)

    return dict(
        acc      = np.array(accs),
        loss     = np.array(losses),
        w_div    = np.array(w_div),
        p_cons   = np.array(p_cons),
        grad_fid = np.array(grad_fid),
        gc_lat   = np.array(gc_lats),
        ck_lat   = np.array(ck_lats),
    )

print("Running scenarios...")
R = {
    'No Failure':            run('no_failure'),
    'Failure — No Recovery': run('failure_no_recovery'),
    'Gradient Coding':       run('gradient_coding'),
}
print("Done.\n")

for name, r in R.items():
    print(f"{name}")
    print(f"  Avg weight divergence   : {r['w_div'].mean():.5f}")
    print(f"  Avg pred consistency    : {r['p_cons'].mean():.2f}%")
    if len(r['grad_fid']):
        print(f"  Avg gradient fidelity   : {r['grad_fid'].mean():.6f}")
    if len(r['gc_lat']):
        print(f"  GC latency avg          : {r['gc_lat'].mean():.4f} ms")
        print(f"  Ckpt latency avg        : {r['ck_lat'].mean():.4f} ms")
        print(f"  Speedup                 : {r['ck_lat'].mean()/max(r['gc_lat'].mean(),1e-9):.0f}x")
    print()

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
BG   = '#0d1117'
GRID = '#1c2030'
C = {
    'No Failure':            '#4ec9ff',
    'Failure — No Recovery': '#f87171',
    'Gradient Coding':       '#34d399',
}
FAIL_KW = dict(color='#ff9944', linestyle=':', linewidth=1.1, alpha=0.55)

def style(ax):
    ax.set_facecolor(BG)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors='#8888aa')
    for sp in ax.spines.values(): sp.set_edgecolor('#2a2d3e')

def add_failures(ax, with_label=False):
    for fb in FAILURE_BATCHES:
        ax.axvline(x=fb, **FAIL_KW)
    if with_label:
        ax.axvline(x=min(FAILURE_BATCHES), **FAIL_KW, label='Failure Events')

fig = plt.figure(figsize=(18, 16), facecolor=BG)
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.36)

ax1 = fig.add_subplot(gs[0, :2])   # Weight Divergence
ax2 = fig.add_subplot(gs[0, 2])    # Latency
ax3 = fig.add_subplot(gs[1, :2])   # Prediction Consistency
ax4 = fig.add_subplot(gs[1, 2])    # Gradient Fidelity
ax5 = fig.add_subplot(gs[2, :])    # Loss — full width

# ── 1. Weight Divergence ──
style(ax1)
ax1.plot(R['Failure — No Recovery']['w_div'], label='Failure — No Recovery',
         color=C['Failure — No Recovery'], linewidth=2.2, alpha=0.92, zorder=2)
ax1.plot(R['Gradient Coding']['w_div'], label='Gradient Coding',
         color=C['Gradient Coding'], linewidth=2.2, alpha=0.92, zorder=3)
ax1.plot(R['No Failure']['w_div'], label='No Failure (Ideal)',
         color='#4ec9ff', linewidth=4.0, linestyle='--', alpha=1.0, zorder=6)
add_failures(ax1, with_label=True)
ymax = R['Failure — No Recovery']['w_div'].max()
ax1.text(31, ymax * 0.80,
         'Divergence accumulates\nafter each failure',
         color='#f87171', fontsize=8.5,
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a0808', edgecolor='#f87171', alpha=0.85))
ax1.set_title('Weight Divergence from Ideal Model  ‖w − w*‖  — Lower is Better',
              color='white', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Batch', color='#8888aa')
ax1.set_ylabel('L2 Divergence', color='#8888aa')
ax1.legend(facecolor='#12151f', edgecolor='#2a2d3e', labelcolor='white', fontsize=9)

# ── 2. Recovery Latency ──
style(ax2)
gc_m = R['Gradient Coding']['gc_lat'].mean()
ck_m = R['Gradient Coding']['ck_lat'].mean()
bars = ax2.bar(['Gradient\nCoding', 'Checkpoint\nRestore'],
               [gc_m, ck_m],
               color=[C['Gradient Coding'], C['Failure — No Recovery']],
               width=0.45, edgecolor='#2a2d3e')
for bar, val in zip(bars, [gc_m, ck_m]):
    ax2.text(bar.get_x()+bar.get_width()/2,
             bar.get_height() + ck_m*0.025,
             f'{val:.3f} ms', ha='center', color='white',
             fontsize=11, fontweight='bold')
sp = ck_m / max(gc_m, 1e-9)
ax2.set_title(f'Recovery Latency\n({sp:.0f}× faster with GC)',
              color='white', fontsize=11, fontweight='bold', pad=10)
ax2.set_ylabel('Avg Latency (ms)', color='#8888aa')
ax2.set_ylim(0, ck_m * 1.3)

# ── 3. Prediction Consistency ──
style(ax3)
ax3.plot(R['Failure — No Recovery']['p_cons'], label='Failure — No Recovery',
         color=C['Failure — No Recovery'], linewidth=2.2, alpha=0.92, zorder=2)
ax3.plot(R['Gradient Coding']['p_cons'], label='Gradient Coding',
         color=C['Gradient Coding'], linewidth=2.2, alpha=0.92, zorder=3)
ax3.plot(R['No Failure']['p_cons'], label='No Failure (Ideal)',
         color='#4ec9ff', linewidth=4.0, linestyle='--', alpha=1.0, zorder=6)
add_failures(ax3, with_label=True)
ax3.set_title('Prediction Consistency with Ideal Model (%) — Higher is Better',
              color='white', fontsize=12, fontweight='bold', pad=10)
ax3.set_xlabel('Batch', color='#8888aa')
ax3.set_ylabel('Consistency (%)', color='#8888aa')
ax3.set_ylim(70, 102)
ax3.legend(facecolor='#12151f', edgecolor='#2a2d3e', labelcolor='white', fontsize=9)

# ── 4. Gradient Fidelity ──
style(ax4)
fid_fail = R['Failure — No Recovery']['grad_fid'].mean()
fid_gc   = R['Gradient Coding']['grad_fid'].mean()
bars4 = ax4.bar(['Gradient\nCoding', 'Failure\n(No Recovery)'],
                [fid_gc, fid_fail],
                color=[C['Gradient Coding'], C['Failure — No Recovery']],
                width=0.45, edgecolor='#2a2d3e')
for bar, val in zip(bars4, [fid_gc, fid_fail]):
    ax4.text(bar.get_x()+bar.get_width()/2,
             bar.get_height() + fid_fail*0.03,
             f'{val:.4f}', ha='center', color='white',
             fontsize=11, fontweight='bold')
ax4.set_title('Gradient Fidelity Error\n(Lower = more accurate recovery)',
              color='white', fontsize=11, fontweight='bold', pad=10)
ax4.set_ylabel('Relative Fidelity Error', color='#8888aa')
ax4.set_ylim(0, fid_fail * 1.4)

# ── 5. Loss ──
style(ax5)
ax5.plot(R['Failure — No Recovery']['loss'], label='Failure — No Recovery',
         color=C['Failure — No Recovery'], linewidth=2.0, alpha=0.92, zorder=2)
ax5.plot(R['Gradient Coding']['loss'], label='Gradient Coding',
         color=C['Gradient Coding'], linewidth=2.0, alpha=0.92, zorder=3)
ax5.plot(R['No Failure']['loss'], label='No Failure (Ideal)',
         color='#4ec9ff', linewidth=4.0, linestyle='--', alpha=1.0, zorder=6)
add_failures(ax5, with_label=True)
ax5.set_title('Cross-Entropy Loss over Stream Batches — Lower is Better',
              color='white', fontsize=12, fontweight='bold', pad=10)
ax5.set_xlabel('Batch', color='#8888aa')
ax5.set_ylabel('Loss', color='#8888aa')
ax5.legend(facecolor='#12151f', edgecolor='#2a2d3e', labelcolor='white', fontsize=9)

plt.suptitle(
    'Fault-Tolerant Streaming ML — Gradient Coding Evaluation\n'
    '4 Failure Events · Weight Divergence · Prediction Consistency · Gradient Fidelity · Recovery Latency',
    color='white', fontsize=13, fontweight='bold', y=1.01)

import shutil
plt.savefig('final_results.png',
            dpi=300, bbox_inches='tight', facecolor=BG)

print("Saved.")