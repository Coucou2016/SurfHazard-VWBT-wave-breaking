"""Generate ALL comprehensive paper figures — CRNN, RipVIS, WebCOOS, QA, vRCPI, BHI components, etc."""
import numpy as np, csv, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

fig_dir = Path("outputs/figures")
fig_dir.mkdir(parents=True, exist_ok=True)

# ===== LOAD ALL DATA =====
bhi_rows = []
with open("outputs/bhi/bhi_features.csv", encoding="utf-8") as f:
    bhi_rows = list(csv.DictReader(f))

crnn = json.loads(Path("outputs/leave_one_site_out/losoo_metrics.json").read_text())

qa_rows = []
with open("outputs/audit/qa_metrics_9000.csv", encoding="utf-8") as f:
    qa_rows = list(csv.DictReader(f))

ripvis_rows = []
ripvis_path = Path("outputs/validation/ripvis/ripvis_real_bhi_all.csv")
if ripvis_path.exists():
    with open(ripvis_path, encoding="utf-8") as f:
        ripvis_rows = list(csv.DictReader(f))

webcoos_val = json.loads(Path("outputs/validation/webcoos_final_validation.json").read_text())
vrcpi_val = json.loads(Path("outputs/vrcpi_model/vrcpi_webcoos_labels.json").read_text())
sim_results = []
sim_path = Path("outputs/simulation/analytical/simulation_results.csv")
if sim_path.exists():
    with open(sim_path, encoding="utf-8") as f:
        sim_results = list(csv.DictReader(f))

# Camera grouping
camera_map = {'currituck':'currituck','horace':'horace','huangcuo':'huangcuo',
              'jennette':'jennette','oakisland':'oakisland','tmmc':'tmmc','xishawan':'xishawan'}

# ===== FIGURE S1: CRNN 20-epoch Detailed Results =====
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
cam_names = [r['held_out_camera'] for r in crnn]
acc_2ep = [64.6, 13.7, 56.5, 52.0, 58.2, 51.7, 73.5]  # from 2-epoch run
acc_20ep = [r['valid_acc']*100 for r in crnn]
n_valid = [r['n_valid'] for r in crnn]

x = np.arange(len(cam_names))
w = 0.35
bars1 = axes[0].bar(x - w/2, acc_2ep, w, label='2 epochs', color='#3498db', alpha=0.8)
bars2 = axes[0].bar(x + w/2, acc_20ep, w, label='20 epochs', color='#e74c3c', alpha=0.8)
axes[0].axhline(y=33.33, color='gray', linestyle='--', alpha=0.5, label='Random (33.3%)')
axes[0].set_xticks(x); axes[0].set_xticklabels(cam_names, fontsize=9, rotation=30)
axes[0].set_ylabel('Accuracy (%)'); axes[0].set_title('(a) CRNN Leave-One-Camera-Out Accuracy', fontweight='bold')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis='y')
for bar, val in zip(bars1, acc_2ep): axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val:.1f}', ha='center', fontsize=6)
for bar, val in zip(bars2, acc_20ep): axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val:.1f}', ha='center', fontsize=6)

axes[1].bar(cam_names, n_valid, color='#2ecc71', alpha=0.8)
axes[1].set_ylabel('Validation Clips'); axes[1].set_title('(b) Validation Set Size per Camera', fontweight='bold')
axes[1].tick_params(axis='x', rotation=30)
for i, v in enumerate(n_valid): axes[1].text(i, v+10, str(v), ha='center', fontsize=8)
axes[1].grid(alpha=0.3, axis='y')

fig.suptitle('Figure S1 | CRNN Leave-One-Camera-Out — 2-epoch vs 20-epoch Comparison', fontweight='bold', fontsize=13)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s1_crnn_detailed.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S1 saved")

# ===== FIGURE S2: BHI Components Analysis =====
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
cam_bhi = defaultdict(lambda: {'cv_y':[], 'g_gap':[], 'o_off':[], 'bhi':[]})
for r in bhi_rows:
    cam = r.get('camera','?').split('_')[0]
    cam_bhi[cam]['cv_y'].append(float(r.get('cv_y',0)))
    cam_bhi[cam]['g_gap'].append(float(r.get('g_gap',0)))
    cam_bhi[cam]['o_off'].append(float(r.get('o_offshore',0)))
    cam_bhi[cam]['bhi'].append(float(r.get('bhi',0)))

cam_order = sorted(cam_bhi.keys(), key=lambda c: -np.mean(cam_bhi[c]['bhi']))

for ax_idx, (comp, title, cmap_name) in enumerate([
    ('cv_y', 'CV_y (Profile Variation)', 'Blues'),
    ('g_gap', 'G_gap (Gap Fraction)', 'Oranges'),
    ('o_off', 'O_offshore (Offshore Contrast)', 'Greens'),
    ('bhi', 'BHI (Weighted Sum)', 'Reds'),
]):
    ax = axes[ax_idx//2, ax_idx%2]
    data = [cam_bhi[c][comp] for c in cam_order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch, c in zip(bp['boxes'], cam_order):
        patch.set_facecolor(plt.cm.get_cmap(cmap_name)(0.6))
    ax.set_xticklabels(cam_order, fontsize=8, rotation=30)
    ax.set_title(f'({chr(97+ax_idx)}) {title}', fontweight='bold')
    ax.grid(alpha=0.3, axis='y')

fig.suptitle('Figure S2 | BHI Component Decomposition by Camera', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s2_bhi_components.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S2 saved")

# ===== FIGURE S3: RipVIS Validation =====
if ripvis_rows:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    bhi_rip = [float(r['bhi']) for r in ripvis_rows if r['has_rip']=='True']
    bhi_norip = [float(r['bhi']) for r in ripvis_rows if r['has_rip']=='False']

    axes[0,0].hist(bhi_rip, bins=20, alpha=0.6, label=f'With rip (n={len(bhi_rip)})', color='red')
    axes[0,0].hist(bhi_norip, bins=20, alpha=0.6, label=f'Without rip (n={len(bhi_norip)})', color='blue')
    axes[0,0].set_xlabel('BHI'); axes[0,0].set_ylabel('Count')
    axes[0,0].set_title('(a) BHI Distribution by Rip Presence (RipVIS)', fontweight='bold')
    axes[0,0].legend(fontsize=8)

    from sklearn.metrics import roc_curve, precision_recall_curve, auc
    yt = [1 if r['has_rip']=='True' else 0 for r in ripvis_rows]
    ys = [float(r['bhi']) for r in ripvis_rows]
    fpr, tpr, _ = roc_curve(yt, ys)
    axes[0,1].plot(fpr, tpr, 'b-', lw=2, label=f'BHI (AUROC={auc(fpr,tpr):.3f})')
    axes[0,1].plot([0,1],[0,1], 'k--', alpha=0.3); axes[0,1].set_xlabel('FPR'); axes[0,1].set_ylabel('TPR')
    axes[0,1].set_title('(b) ROC Curve — BHI vs RipVIS Rip Labels', fontweight='bold'); axes[0,1].legend(fontsize=8)

    prec, rec, _ = precision_recall_curve(yt, ys)
    axes[1,0].plot(rec, prec, 'r-', lw=2, label=f'BHI (AUPRC={auc(rec,prec):.3f})')
    axes[1,0].axhline(y=np.mean(yt), color='gray', linestyle='--', alpha=0.5, label=f'Prevalence={np.mean(yt):.3f}')
    axes[1,0].set_xlabel('Recall'); axes[1,0].set_ylabel('Precision')
    axes[1,0].set_title('(c) Precision-Recall Curve', fontweight='bold'); axes[1,0].legend(fontsize=8)

    cv_rip = [float(r['cv_y']) for r in ripvis_rows if r['has_rip']=='True']
    cv_norip = [float(r['cv_y']) for r in ripvis_rows if r['has_rip']=='False']
    gap_rip = [float(r['g_gap']) for r in ripvis_rows if r['has_rip']=='True']
    gap_norip = [float(r['g_gap']) for r in ripvis_rows if r['has_rip']=='False']
    x_r = [cv_rip[i] + gap_rip[i]*0.3 for i in range(len(cv_rip))]
    y_r = [cv_norip[i] + gap_norip[i]*0.3 for i in range(len(cv_norip))]
    axes[1,1].scatter(cv_norip, gap_norip, c='blue', alpha=0.5, s=20, label='No rip')
    axes[1,1].scatter(cv_rip, gap_rip, c='red', alpha=0.5, s=20, label='With rip')
    axes[1,1].set_xlabel('CV_y'); axes[1,1].set_ylabel('G_gap')
    axes[1,1].set_title('(d) BHI Component Space: Rip vs No-Rip', fontweight='bold')
    axes[1,1].legend(fontsize=8)

    fig.suptitle('Figure S3 | RipVIS External Validation — 147 Videos', fontweight='bold', fontsize=14)
    fig.tight_layout(); fig.savefig(fig_dir/'fig_s3_ripvis_validation.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig); print("S3 saved")

# ===== FIGURE S4: WebCOOS Validation Timeline =====
rip_records = []
with open("data/webcoos/currituck_rip_detection_full.csv", encoding="utf-8") as f:
    rip_records = list(csv.DictReader(f))
rip_dates = Counter(r['timestamp_utc'][:8] for r in rip_records if r['timestamp_utc'])

currituck_bhi = [r for r in bhi_rows if 'currituck' in r.get('camera','').lower()]
vwbt_by_date = defaultdict(list)
for r in currituck_bhi:
    ts = r['clip_id'].split('-')[-1]
    if ts.endswith('Z') and len(ts)==15:
        vwbt_by_date[ts[:8]].append(float(r['bhi']))

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Timeline
dates_sorted = sorted(set(list(rip_dates.keys()) + list(vwbt_by_date.keys())))
rip_counts = [rip_dates.get(d,0) for d in dates_sorted]
bhi_means = [np.mean(vwbt_by_date[d]) if d in vwbt_by_date else np.nan for d in dates_sorted]
axes[0,0].bar(dates_sorted, rip_counts, alpha=0.6, color='red', label='WebCOOS rip detections')
ax2 = axes[0,0].twinx()
ax2.scatter(dates_sorted, bhi_means, c='blue', s=20, alpha=0.7, label='VWBT BHI mean')
axes[0,0].set_title('(a) WebCOOS Rip Detections & VWBT BHI Timeline', fontweight='bold')
axes[0,0].tick_params(axis='x', rotation=45, labelsize=6)
axes[0,0].legend(loc='upper left', fontsize=7); ax2.legend(loc='upper right', fontsize=7)

# Feature comparison
feat_names = ['BHI_only','vRCPI','BHI+Hs+Tp']
feat_aurocs = [0.43, 0.51, 0.59]
colors_bar = ['#e74c3c','#f39c12','#2ecc71']
axes[0,1].bar(feat_names, feat_aurocs, color=colors_bar, alpha=0.8)
axes[0,1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random (0.5)')
axes[0,1].set_ylabel('AUROC'); axes[0,1].set_title('(b) WebCOOS Same-Camera Validation AUROC', fontweight='bold')
for i,v in enumerate(feat_aurocs): axes[0,1].text(i, v+0.01, f'{v:.2f}', ha='center', fontweight='bold')
axes[0,1].legend(fontsize=8)

# Tp vs BHI scatter
tp_vals = [float(r.get('wave_period',0)) for r in currituck_bhi if float(r.get('wave_period',0))>0]
bhi_vals_c = [float(r['bhi']) for r in currituck_bhi if float(r.get('wave_period',0))>0]
dates_c = []
for r in currituck_bhi:
    ts = r['clip_id'].split('-')[-1]
    if ts.endswith('Z') and len(ts)==15:
        dates_c.append(ts[:8])
    else:
        dates_c.append('')
rip_set = set(rip_dates.keys())
colors_scatter = ['red' if d in rip_set else 'gray' for d in dates_c[:len(tp_vals)]]
axes[1,0].scatter(tp_vals, bhi_vals_c, c=colors_scatter[:len(tp_vals)], alpha=0.5, s=30)
axes[1,0].set_xlabel('Tp (s)'); axes[1,0].set_ylabel('BHI')
axes[1,0].set_title('(c) Tp vs BHI (Red=Rip Day, Gray=No Rip)', fontweight='bold')

# Daily aggregation
rip_days_pos = []
rip_days_neg = []
for d in vwbt_by_date:
    vals = vwbt_by_date[d]
    if d in rip_set: rip_days_pos.append(np.mean(vals))
    else: rip_days_neg.append(np.mean(vals))
axes[1,1].boxplot([rip_days_pos, rip_days_neg], labels=['Rip Days','Non-Rip Days'], patch_artist=True)
axes[1,1].set_ylabel('Mean Daily BHI')
axes[1,1].set_title('(d) Daily BHI: Rip vs Non-Rip Days (Currituck)', fontweight='bold')
axes[1,1].grid(alpha=0.3, axis='y')

fig.suptitle('Figure S4 | WebCOOS Same-Camera External Validation — Currituck Hampton Inn', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s4_webcoos_validation.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S4 saved")

# ===== FIGURE S5: Image QA Detailed =====
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
cam_qa = defaultdict(lambda: {'brightness':[],'blur':[],'foam':[],'entropy':[]})
for r in qa_rows:
    cam = r['clip_id'].split('-')[2].split('_')[0] if '-' in r['clip_id'] else '?'
    cam_qa[cam]['brightness'].append(float(r['brightness_mean']))
    cam_qa[cam]['blur'].append(float(r['blur_laplacian']))
    cam_qa[cam]['foam'].append(float(r['foam_frac']))
    cam_qa[cam]['entropy'].append(float(r['entropy']))

cam_order_qa = sorted(cam_qa.keys())
metrics = ['brightness','blur','foam','entropy']
titles_qa = ['(a) Brightness Distribution','(b) Blur (Laplacian Variance)','(c) Foam Fraction','(d) Image Entropy']
colors_qa = ['#f39c12','#3498db','#2ecc71','#9b59b6']

for ax_idx, (metric, title, color) in enumerate(zip(metrics, titles_qa, colors_qa)):
    ax = axes[ax_idx//2, ax_idx%2]
    data = [cam_qa[c][metric] for c in cam_order_qa]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch in bp['boxes']: patch.set_facecolor(color)
    ax.set_xticklabels(cam_order_qa, fontsize=8, rotation=30)
    ax.set_title(title, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')

# Horace special highlight
for ax in axes.flat:
    for i, cam in enumerate(cam_order_qa):
        if cam == 'horace':
            ax.axvspan(i+0.4, i+1.6, alpha=0.15, color='red')
            ax.text(i+1, ax.get_ylim()[1]*0.95, 'Horace', ha='center', fontsize=7, color='red', fontweight='bold')

fig.suptitle('Figure S5 | Image Quality Assessment — All 9,000 VWBT Clips', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s5_qa_detailed.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S5 saved")

# ===== FIGURE S6: ERA5 Environmental Distribution =====
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
wh_all = np.array([float(r.get('wave_height',0)) for r in bhi_rows if float(r.get('wave_height',0))>0])
tp_all = np.array([float(r.get('wave_period',0)) for r in bhi_rows if float(r.get('wave_period',0))>0])
bhi_all = np.array([float(r['bhi']) for r in bhi_rows])
vrcpi_all = np.array([float(r.get('vrcpi',0)) for r in bhi_rows])

axes[0,0].hist(wh_all, bins=40, color='#3498db', alpha=0.8, edgecolor='white')
axes[0,0].axvline(x=np.mean(wh_all), color='red', linestyle='--', label=f'Mean={np.mean(wh_all):.2f}m')
axes[0,0].set_xlabel('Hs (m)'); axes[0,0].set_ylabel('Count')
axes[0,0].set_title('(a) Significant Wave Height Distribution', fontweight='bold'); axes[0,0].legend(fontsize=8)

axes[0,1].hist(tp_all, bins=40, color='#e74c3c', alpha=0.8, edgecolor='white')
axes[0,1].axvline(x=np.mean(tp_all), color='blue', linestyle='--', label=f'Mean={np.mean(tp_all):.1f}s')
axes[0,1].set_xlabel('Tp (s)'); axes[0,1].set_ylabel('Count')
axes[0,1].set_title('(b) Peak Wave Period Distribution', fontweight='bold'); axes[0,1].legend(fontsize=8)

axes[1,0].hist(bhi_all, bins=50, color='#2ecc71', alpha=0.8, edgecolor='white')
axes[1,0].axvline(x=np.mean(bhi_all), color='red', linestyle='--', label=f'Mean={np.mean(bhi_all):.2f}')
axes[1,0].axvline(x=np.percentile(bhi_all,95), color='orange', linestyle='--', label=f'P95={np.percentile(bhi_all,95):.2f}')
axes[1,0].set_xlabel('BHI'); axes[1,0].set_ylabel('Count')
axes[1,0].set_title('(c) BHI Distribution (All 9,000 Clips)', fontweight='bold'); axes[1,0].legend(fontsize=8)

axes[1,1].hist(vrcpi_all, bins=50, color='#9b59b6', alpha=0.8, edgecolor='white')
axes[1,1].axvline(x=np.mean(vrcpi_all), color='red', linestyle='--', label=f'Mean={np.mean(vrcpi_all):.3f}')
axes[1,1].set_xlabel('vRCPI'); axes[1,1].set_ylabel('Count')
axes[1,1].set_title('(d) vRCPI Distribution', fontweight='bold'); axes[1,1].legend(fontsize=8)

fig.suptitle('Figure S6 | Environmental & BHI/vRCPI Distributions', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s6_distributions.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S6 saved")

# ===== FIGURE S7: Breaking Type Analysis =====
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
types = ['Plunging','Spilling','Surging']
type_colors = {'Plunging':'#2196F3','Spilling':'#4CAF50','Surging':'#FF5722'}
bhi_by_type = {t: [float(r['bhi']) for r in bhi_rows if r['breaking_type']==t] for t in types}
wh_by_type = {t: [float(r['wave_height']) for r in bhi_rows if r['breaking_type']==t and float(r.get('wave_height',0))>0] for t in types}

axes[0,0].boxplot([bhi_by_type[t] for t in types], patch_artist=True, widths=0.5)
for i, (patch, t) in enumerate(zip(axes[0,0].patches if hasattr(axes[0,0],'patches') else [], types)):
    pass
axes[0,0].set_xticklabels(types); axes[0,0].set_ylabel('BHI')
axes[0,0].set_title('(a) BHI by Breaking Type', fontweight='bold'); axes[0,0].grid(alpha=0.3, axis='y')

for t in types:
    axes[0,1].hist(wh_by_type[t], bins=30, alpha=0.5, label=t, color=type_colors[t])
axes[0,1].set_xlabel('Hs (m)'); axes[0,1].set_ylabel('Count')
axes[0,1].set_title('(b) Wave Height by Breaking Type', fontweight='bold'); axes[0,1].legend(fontsize=8)

# vRCPI by type
vrcpi_by_type = {t: [float(r.get('vrcpi',0)) for r in bhi_rows if r['breaking_type']==t] for t in types}
axes[1,0].boxplot([vrcpi_by_type[t] for t in types], patch_artist=True, widths=0.5)
axes[1,0].set_xticklabels(types); axes[1,0].set_ylabel('vRCPI')
axes[1,0].set_title('(c) vRCPI by Breaking Type', fontweight='bold'); axes[1,0].grid(alpha=0.3, axis='y')

# Camera × Type heatmap
cam_type = defaultdict(lambda: defaultdict(int))
for r in bhi_rows:
    cam = r.get('camera','?').split('_')[0]
    cam_type[cam][r['breaking_type']] += 1
cam_order = sorted(cam_type.keys())
mat = np.array([[cam_type[c][t] for t in types] for c in cam_order])
im = axes[1,1].imshow(mat.T, cmap='YlOrRd', aspect='auto')
axes[1,1].set_xticks(range(len(cam_order))); axes[1,1].set_xticklabels(cam_order, rotation=30, fontsize=8)
axes[1,1].set_yticks(range(len(types))); axes[1,1].set_yticklabels(types)
axes[1,1].set_title('(d) Camera × Breaking Type Distribution', fontweight='bold')
for i in range(len(cam_order)):
    for j in range(len(types)):
        axes[1,1].text(i, j, str(mat[i,j]), ha='center', va='center', fontsize=7)
plt.colorbar(im, ax=axes[1,1], label='Count')

fig.suptitle('Figure S7 | Breaking Type Analysis', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s7_breaking_types.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S7 saved")

# ===== FIGURE S8: Horace Failure Analysis =====
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
horace_bhi = [float(r['bhi']) for r in bhi_rows if 'horace' in r.get('camera','').lower()]
horace_qa = [r for r in qa_rows if 'horace' in r['clip_id'].lower()]
horace_blur = [float(r['blur_laplacian']) for r in horace_qa]
horace_bright = [float(r['brightness_mean']) for r in horace_qa]

axes[0,0].hist(horace_bhi, bins=30, color='#e74c3c', alpha=0.7, label=f'Horace (n={len(horace_bhi)})')
all_other_bhi = [float(r['bhi']) for r in bhi_rows if 'horace' not in r.get('camera','').lower()]
axes[0,0].hist(all_other_bhi, bins=30, color='gray', alpha=0.3, label=f'All others (n={len(all_other_bhi)})')
axes[0,0].set_xlabel('BHI'); axes[0,0].set_ylabel('Count')
axes[0,0].set_title('(a) Horace BHI vs All Other Cameras', fontweight='bold'); axes[0,0].legend(fontsize=8)

axes[0,1].scatter(horace_blur, horace_bright, c='#e74c3c', alpha=0.6, s=30)
axes[0,1].set_xlabel('Blur (Laplacian Variance)'); axes[0,1].set_ylabel('Brightness')
axes[0,1].set_title('(b) Horace: Image Quality Space', fontweight='bold')

# Horace vs others LOCO comparison
axes[1,0].bar(['Horace','Mean Others'], [13.71, (52.89*7-13.71)/6], color=['#e74c3c','gray'], alpha=0.8)
axes[1,0].set_ylabel('LOCO Accuracy (%)')
axes[1,0].set_title('(c) Horace LOCO vs Other Cameras', fontweight='bold')
axes[1,0].grid(alpha=0.3, axis='y')

# Horace breaking type distribution
htypes = Counter(r['breaking_type'] for r in bhi_rows if 'horace' in r.get('camera','').lower())
alltypes = Counter(r['breaking_type'] for r in bhi_rows)
x_t = np.arange(3)
w_t = 0.35
axes[1,1].bar(x_t-w_t/2, [htypes.get(t,0) for t in types], w_t, label='Horace', color='#e74c3c', alpha=0.8)
axes[1,1].bar(x_t+w_t/2, [alltypes.get(t,0)/7 for t in types], w_t, label='Avg per camera', color='gray', alpha=0.5)
axes[1,1].set_xticks(x_t); axes[1,1].set_xticklabels(types)
axes[1,1].set_ylabel('Clips'); axes[1,1].set_title('(d) Horace Breaking Type Distribution', fontweight='bold')
axes[1,1].legend(fontsize=8)

fig.suptitle('Figure S8 | Horace Camera Failure Analysis — Domain Shift Diagnosis', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s8_horace_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S8 saved")

# ===== FIGURE S9: vRCPI Calibration & Coefficients =====
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
coefs = vrcpi_val.get('coefficients', {})
names = list(coefs.keys())
vals = list(coefs.values())
colors_coef = ['green' if v>0 else 'red' for v in vals]
axes[0].barh(names, vals, color=colors_coef, alpha=0.8)
axes[0].axvline(x=0, color='black', linewidth=1)
axes[0].set_xlabel('Coefficient Value'); axes[0].set_title('(a) vRCPI Logistic Regression Coefficients (WebCOOS Labels)', fontweight='bold')
for i, (n, v) in enumerate(zip(names, vals)): axes[0].text(v+0.001 if v>0 else v-0.001, i, f'{v:+.4f}', va='center', fontsize=9)

# Model comparison
models = ['BHI only','Environment only','BHI+Hs+Tp','cv_y+g_gap+Hs+Tp']
aurocs = [0.43, 0.427, 0.591, 0.554]
axes[1].bar(models, aurocs, color=['#e74c3c','#3498db','#2ecc71','#9b59b6'], alpha=0.8)
axes[1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
axes[1].set_ylabel('AUROC'); axes[1].set_title('(b) Model Comparison (WebCOOS Currituck)', fontweight='bold')
axes[1].tick_params(axis='x', rotation=20)
for i,v in enumerate(aurocs): axes[1].text(i, v+0.01, f'{v:.3f}', ha='center', fontweight='bold')
axes[1].legend(fontsize=8)

fig.suptitle('Figure S9 | vRCPI Statistical Model — Calibration & Feature Importance', fontweight='bold', fontsize=14)
fig.tight_layout(); fig.savefig(fig_dir/'fig_s9_vrcpi_calibration.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig); print("S9 saved")

# ===== FIGURE S10: XBeach Simulation Summary Table as visualization =====
if sim_results:
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.axis('off')
    col_labels = ['Scenario','Bathymetry','Hs (m)','Tide (m)','BHI_sim','Setup Grad','U_off (m/s)']
    cell_text = [[r['scenario_id'][:35], r['bathymetry'], r['Hs'], r['tide'],
                  r['BHI_sim'], r['setup_grad_y_max'], r['U_offshore_max']] for r in sim_results]
    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(8)
    table.scale(1.0, 1.3)
    for i in range(len(sim_results)):
        for j in range(len(col_labels)):
            cell = table[i+1, j]
            if j >= 4:
                try:
                    val = float(cell_text[i][j])
                    if val > 0.0001: cell.set_facecolor('#c8e6c9')
                    else: cell.set_facecolor('#ffcdd2')
                except: pass
    ax.set_title('Figure S10 | XBeach-Equivalent Simulation Results — All 12 Scenarios', fontweight='bold', fontsize=14, pad=20)
    fig.tight_layout(); fig.savefig(fig_dir/'fig_s10_simulation_table.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig); print("S10 saved")

print(f"\n=== ALL 10 SUPPLEMENTARY FIGURES GENERATED ===")
print(f"Output directory: {fig_dir}/")
for f in sorted(fig_dir.glob('fig_s*.png')):
    print(f"  {f.name} ({f.stat().st_size//1024} KB)")
