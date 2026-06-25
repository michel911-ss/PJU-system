"""
Evaluasi Komparasi Algoritma & ROC-AUC
Sistem Rekomendasi PJU - Michelle Umboh
========================================
Jalankan: python evaluasi_model_pju.py
Output:
  - Tabel metrik komparasi di terminal
  - kurva_roc.png (untuk artikel)
  - confusion_matrix.png (opsional)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# KONFIGURASI - SESUAIKAN NAMA FILE DATASET KAMU
# ============================================================
DATASET_PATH = "dataset.xlsx"   # <-- ganti dengan nama file Excel kamu
# Kalau CSV: DATASET_PATH = "dataset_pju.csv"

RANDOM_STATE = 42
TEST_SIZE    = 0.3

# Expert labeling thresholds (sama persis dengan app1.py)
QUANTILE_HIGH    = 0.75
QUANTILE_MEDIUM  = 0.60
SPATIAL_THRESHOLD = 50.0

# ============================================================
# STEP 1: LOAD & PREPROCESSING
# ============================================================
print("="*60)
print("EVALUASI KOMPARASI ALGORITMA - SISTEM REKOMENDASI PJU")
print("="*60)

print("\n[1] Loading dataset...")
if DATASET_PATH.endswith('.csv'):
    df = pd.read_csv(DATASET_PATH)
else:
    df = pd.read_excel(DATASET_PATH)

print(f"    Raw data: {len(df)} baris")
df = df.dropna().drop_duplicates()
print(f"    Setelah clean: {len(df)} baris")

# Encoding
encoding_maps = {
    'JENIS LAMPU':        {'MERKURI': 1, 'LED': 2, 'PIJAR': 3, 'SPIRAL': 4},
    'KATEGORI LAMPU':     {'PELEPAS GAS': 1, 'NON PELEPAS GAS': 0},
    'KETERANGAN':         {'NYALA': 1, 'TIDAK NYALA': 0},
    'JENIS SAMBUNGAN PJU':{'ABONEMEN': 1, 'METERISASI': 0}
}
for col, mapping in encoding_maps.items():
    if col in df.columns:
        df[col] = df[col].str.upper().map(mapping).fillna(-1).astype(int)

# Split koordinat
if 'latitude' not in df.columns:
    sample = str(df['TITIK KOORDINAT'].iloc[0])
    if ',' in sample:
        df[['latitude', 'longitude']] = df['TITIK KOORDINAT'].str.split(',', expand=True)
    else:
        df[['latitude', 'longitude']] = df['TITIK KOORDINAT'].str.split(expand=True)
    df['latitude']  = pd.to_numeric(df['latitude'],  errors='coerce')
    df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    df = df.dropna(subset=['latitude', 'longitude'])

print(f"    Final: {len(df)} baris siap diproses")

# ============================================================
# STEP 2: SPATIAL FEATURE ENGINEERING (sama dengan app1.py)
# ============================================================
print("\n[2] Menghitung fitur spasial (KDTree)...")

coordinates = df[['latitude', 'longitude']].values
df = df.reset_index(drop=True)
kdtree = KDTree(coordinates)

RADIUS_100M       = 0.0009
GAP_THRESHOLD_30M = 0.00027
GAP_THRESHOLD_50M = 0.00045

def calculate_spatial_features(i, row):
    distances, neighbors = kdtree.query(
        [row['latitude'], row['longitude']], k=min(50, len(df))
    )
    neighbors_100m = neighbors[distances <= RADIUS_100M]
    neighbors_100m = neighbors_100m[neighbors_100m != i]
    nearest_distance = distances[1] if len(distances) > 1 else 999

    if len(neighbors_100m) > 0:
        kepadatan         = len(neighbors_100m)
        daya_rata_rata    = df.iloc[neighbors_100m]['CLASS DAYA (WATT)'].mean()
        prop_tidak_nyala  = (df.iloc[neighbors_100m]['KETERANGAN'] == 0).mean() * 100
        prop_pelepas_gas  = (df.iloc[neighbors_100m]['JENIS LAMPU'] == 1).mean() * 100
        rasio_pencahayaan = df.iloc[neighbors_100m]['CLASS DAYA (WATT)'].sum() / kepadatan
        old_lamps         = ((df.iloc[neighbors_100m]['JENIS LAMPU'] == 1) |
                             (df.iloc[neighbors_100m]['JENIS LAMPU'] == 3)).sum()
        prop_old_lamps    = (old_lamps / len(neighbors_100m)) * 100
    else:
        kepadatan         = 0
        daya_rata_rata    = row['CLASS DAYA (WATT)']
        prop_tidak_nyala  = (row['KETERANGAN'] == 0) * 100
        prop_pelepas_gas  = (row['JENIS LAMPU'] == 1) * 100
        rasio_pencahayaan = row['CLASS DAYA (WATT)']
        prop_old_lamps    = ((row['JENIS LAMPU'] == 1) or (row['JENIS LAMPU'] == 3)) * 100

    if nearest_distance > GAP_THRESHOLD_50M:
        gap_category  = 3; gap_prioritas = True
    elif nearest_distance > GAP_THRESHOLD_30M:
        gap_category  = 2; gap_prioritas = False
    else:
        gap_category  = 1; gap_prioritas = False

    buffer_prioritas = (row['KETERANGAN'] == 0) and (kepadatan < 2)
    hotspot_score    = min(10.0, (prop_tidak_nyala / 50.0) * 10.0)

    return (int(kepadatan), float(daya_rata_rata), float(prop_tidak_nyala),
            float(prop_pelepas_gas), float(prop_old_lamps), float(nearest_distance),
            int(gap_category), bool(gap_prioritas), bool(buffer_prioritas),
            float(hotspot_score), float(rasio_pencahayaan))

spatial_results = []
for i, (_, row) in enumerate(df.iterrows()):
    spatial_results.append(calculate_spatial_features(i, row))
    if (i+1) % 500 == 0:
        print(f"    Progress: {i+1}/{len(df)}")

df['kepadatan']           = [r[0]       for r in spatial_results]
df['daya_rata_rata']      = [r[1]       for r in spatial_results]
df['prop_tidak_nyala']    = [r[2]       for r in spatial_results]
df['prop_pelepas_gas']    = [r[3]       for r in spatial_results]
df['prop_old_lamps']      = [r[4]       for r in spatial_results]
df['nearest_distance_km'] = [r[5] * 111 for r in spatial_results]
df['gap_category']        = [r[6]       for r in spatial_results]
df['gap_prioritas']       = [r[7]       for r in spatial_results]
df['buffer_prioritas']    = [r[8]       for r in spatial_results]
df['hotspot_score']       = [r[9]       for r in spatial_results]
df['rasio_pencahayaan']   = [r[10]      for r in spatial_results]
df = df.fillna(0)

print("    Fitur spasial selesai.")

# ============================================================
# STEP 3: DBSCAN + KECAMATAN
# ============================================================
print("\n[3] DBSCAN clustering & analisis kecamatan...")

clustering = DBSCAN(eps=0.0018, min_samples=3).fit(coordinates)
df['cluster_id']    = clustering.labels_
df['isolated_area'] = (df['cluster_id'] == -1).astype(int)

kecamatan_stats = df.groupby('KECAMATAN').agg(
    total_pju  = ('NO', 'count'),
    lat_min    = ('latitude',  'min'),
    lat_max    = ('latitude',  'max'),
    lng_min    = ('longitude', 'min'),
    lng_max    = ('longitude', 'max'),
    avg_kepadatan = ('kepadatan', 'mean')
).reset_index()

kecamatan_stats['luas_estimasi_km2'] = (
    (kecamatan_stats['lat_max'] - kecamatan_stats['lat_min']) * 111 *
    (kecamatan_stats['lng_max'] - kecamatan_stats['lng_min']) * 111 *
    np.cos(np.radians(kecamatan_stats['lat_min']))
).replace(0, 0.01)
kecamatan_stats['pju_per_km2'] = (
    kecamatan_stats['total_pju'] / kecamatan_stats['luas_estimasi_km2']
)
median_density = kecamatan_stats['pju_per_km2'].median()
kecamatan_stats['underserved'] = (
    (kecamatan_stats['pju_per_km2'] < 10) |
    (kecamatan_stats['pju_per_km2'] < median_density * 0.5)
)
underserved_kec = kecamatan_stats[kecamatan_stats['underserved']]['KECAMATAN'].tolist()
df['underserved_area'] = df['KECAMATAN'].isin(underserved_kec).astype(int)

print("    DBSCAN & kecamatan selesai.")

# ============================================================
# STEP 4: DOMAIN FEATURES
# ============================================================
df['is_mati']     = (df['KETERANGAN'] == 0).astype(int)
df['is_old_lamp'] = ((df['JENIS LAMPU'] == 1) | (df['JENIS LAMPU'] == 3)).astype(int)
df['is_low_power'] = (
    ((df['JENIS LAMPU'] == 2) & (df['CLASS DAYA (WATT)'] < 50)) |
    ((df['JENIS LAMPU'] == 1) & (df['CLASS DAYA (WATT)'] < 60)) |
    ((df['JENIS LAMPU'] == 4) & (df['CLASS DAYA (WATT)'] < 40)) |
    ((df['JENIS LAMPU'] == 3) & (df['CLASS DAYA (WATT)'] < 80))
).astype(int)

# ============================================================
# STEP 5: EXPERT LABELING
# ============================================================
print("\n[4] Expert labeling...")

df['spatial_risk'] = 0.0
df.loc[df['gap_category']    == 3, 'spatial_risk'] += 40
df.loc[df['gap_category']    == 2, 'spatial_risk'] += 25
df.loc[df['gap_category']    == 1, 'spatial_risk'] += 10
df['kepadatan_clipped'] = df['kepadatan'].clip(0, 10)
df['spatial_risk'] += (10 - df['kepadatan_clipped']) * 3
df.loc[df['isolated_area']    == 1, 'spatial_risk'] += 20
df.loc[df['underserved_area'] == 1, 'spatial_risk'] += 10

df['condition_risk'] = 0.0
df.loc[df['is_mati']      == 1, 'condition_risk'] += 30
df.loc[df['is_old_lamp']  == 1, 'condition_risk'] += 20
df.loc[df['is_low_power'] == 1, 'condition_risk'] += 15
df['condition_risk'] += (df['hotspot_score'] / 10) * 20
df.loc[df['buffer_prioritas'] == True, 'condition_risk'] += 15

df['total_risk'] = (df['spatial_risk'] * 0.7) + (df['condition_risk'] * 0.3)

thr_high_raw   = df['total_risk'].quantile(QUANTILE_HIGH)
thr_medium_raw = df['total_risk'].quantile(QUANTILE_MEDIUM)
thr_high   = round(thr_high_raw   * 2) / 2
thr_medium = round(thr_medium_raw * 2) / 2

df['expert_label'] = (
    (df['total_risk'] >= thr_high) |
    ((df['total_risk'] >= thr_medium) & (df['spatial_risk'] >= SPATIAL_THRESHOLD))
).astype(int)

if df['expert_label'].nunique() < 2:
    df['expert_label'] = (df['total_risk'] >= df['total_risk'].quantile(0.80)).astype(int)

pos = df['expert_label'].sum()
print(f"    Positive: {pos} ({pos/len(df)*100:.1f}%)")
print(f"    Negative: {len(df)-pos} ({(len(df)-pos)/len(df)*100:.1f}%)")

# ============================================================
# STEP 6: TRAIN-TEST SPLIT
# ============================================================
ml_features = [
    'latitude', 'longitude',
    'kepadatan', 'daya_rata_rata',
    'prop_tidak_nyala', 'prop_old_lamps', 'hotspot_score',
    'rasio_pencahayaan',
    'JENIS LAMPU', 'CLASS DAYA (WATT)',
    'is_mati', 'is_old_lamp', 'is_low_power'
]
available_features = [f for f in ml_features if f in df.columns]

X = df[available_features]
y = df['expert_label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"\n[5] Train: {len(X_train)}, Test: {len(X_test)}")

# ============================================================
# STEP 7: DEFINISI MODEL
# ============================================================
models = {
    'Decision Tree': DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=20,
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=RANDOM_STATE
    ),
    'Naive Bayes': GaussianNB(),
    'K-Nearest Neighbor': KNeighborsClassifier(
        n_neighbors=5,
        weights='distance'
    )
}

# ============================================================
# STEP 8: TRAINING, EVALUASI & CROSS-VALIDATION
# ============================================================
print("\n[6] Training & evaluasi semua model...\n")

results  = {}
cv       = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, model in models.items():
    print(f"  >> {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Probability untuk ROC-AUC
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    # Metrik utama
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)

    # 5-fold CV
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        'accuracy':  acc,
        'precision': prec,
        'recall':    rec,
        'f1':        f1,
        'auc':       auc,
        'cv_mean':   cv_scores.mean(),
        'cv_std':    cv_scores.std(),
        'y_prob':    y_prob,
        'cm':        cm
    }

    print(f"     Akurasi:    {acc*100:.2f}%")
    print(f"     Precision:  {prec*100:.2f}%")
    print(f"     Recall:     {rec*100:.2f}%")
    print(f"     F1-Score:   {f1*100:.2f}%")
    print(f"     ROC-AUC:    {auc:.4f}")
    print(f"     CV 5-fold:  {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"     CM: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}\n")

# ============================================================
# STEP 9: TABEL KOMPARASI (terminal)
# ============================================================
print("\n" + "="*75)
print("TABEL KOMPARASI ALGORITMA")
print("="*75)
print(f"{'Metrik':<22} {'Decision Tree':>14} {'Naive Bayes':>13} {'KNN':>10}")
print("-"*75)

metrics = [
    ('Akurasi (%)',     'accuracy',  100),
    ('Precision (%)',   'precision', 100),
    ('Recall (%)',      'recall',    100),
    ('F1-Score (%)',    'f1',        100),
    ('ROC-AUC',        'auc',       1),
    ('CV 5-fold (%)',   'cv_mean',   100),
    ('Std. Deviasi CV', 'cv_std',    100),
]

for label, key, mult in metrics:
    dt_val = results['Decision Tree'][key]   * mult
    nb_val = results['Naive Bayes'][key]     * mult
    kn_val = results['K-Nearest Neighbor'][key] * mult
    if mult == 1:
        print(f"  {label:<20} {dt_val:>14.4f} {nb_val:>13.4f} {kn_val:>10.4f}")
    else:
        print(f"  {label:<20} {dt_val:>13.2f}% {nb_val:>12.2f}% {kn_val:>9.2f}%")

print("="*75)

# ============================================================
# STEP 10: KURVA ROC (untuk artikel)
# ============================================================
print("\n[7] Membuat kurva ROC...")

fig, ax = plt.subplots(figsize=(7, 6))

colors     = ['#1f77b4', '#ff7f0e', '#2ca02c']
linestyles = ['-', '--', '-.']

for (name, res), color, ls in zip(results.items(), colors, linestyles):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr,
            color=color, lw=2, linestyle=ls,
            label=f"{name} (AUC = {res['auc']:.4f})")

ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('Kurva ROC - Komparasi Algoritma Klasifikasi\nSistem Rekomendasi PJU', fontsize=13)
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kurva_roc.png', dpi=300, bbox_inches='tight')
plt.close()
print("    Tersimpan: kurva_roc.png")

# ============================================================
# STEP 11: ANALISIS FP/FN Decision Tree (bonus untuk artikel)
# ============================================================
print("\n[8] Analisis False Positive & False Negative (Decision Tree)...")

dt_model = models['Decision Tree']
y_pred_dt = dt_model.predict(X_test)

X_test_copy = X_test.copy()
X_test_copy['y_true'] = y_test.values
X_test_copy['y_pred'] = y_pred_dt

fp_df = X_test_copy[(X_test_copy['y_true'] == 0) & (X_test_copy['y_pred'] == 1)]
fn_df = X_test_copy[(X_test_copy['y_true'] == 1) & (X_test_copy['y_pred'] == 0)]

print(f"\n  FALSE POSITIVE (diprediksi perlu, sebenarnya tidak): {len(fp_df)} titik")
print(f"    Rata-rata kepadatan : {fp_df['kepadatan'].mean():.2f}")
print(f"    Rata-rata hotspot   : {fp_df['hotspot_score'].mean():.2f}")
print(f"    Rata-rata is_mati   : {fp_df['is_mati'].mean()*100:.1f}%")

print(f"\n  FALSE NEGATIVE (diprediksi tidak perlu, sebenarnya perlu): {len(fn_df)} titik")
print(f"    Rata-rata kepadatan : {fn_df['kepadatan'].mean():.2f}")
print(f"    Rata-rata hotspot   : {fn_df['hotspot_score'].mean():.2f}")
print(f"    Rata-rata is_mati   : {fn_df['is_mati'].mean()*100:.1f}%")

# ============================================================
# STEP 12: CONFUSION MATRIX - Decision Tree saja (untuk artikel)
# ============================================================
print("\n[9] Membuat confusion matrix Decision Tree...")

cm_dt = results['Decision Tree']['cm']
tn, fp, fn, tp = cm_dt[0][0], cm_dt[0][1], cm_dt[1][0], cm_dt[1][1]

fig, ax = plt.subplots(figsize=(6, 5))

# Heatmap manual
im = ax.imshow(cm_dt, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)

# Label
classes = ['Tidak Perlu\nPenambahan', 'Perlu\nPenambahan']
tick_marks = [0, 1]
ax.set_xticks(tick_marks)
ax.set_yticks(tick_marks)
ax.set_xticklabels(classes, fontsize=11)
ax.set_yticklabels(classes, fontsize=11)

# Isi nilai di tiap sel
thresh = cm_dt.max() / 2.0
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm_dt[i, j]),
                ha='center', va='center', fontsize=16, fontweight='bold',
                color='white' if cm_dt[i, j] > thresh else 'black')

ax.set_ylabel('Aktual (Expert Label)', fontsize=12)
ax.set_xlabel('Prediksi (Decision Tree)', fontsize=12)
ax.set_title(
    f'Confusion Matrix - Decision Tree\n'
    f'Accuracy={results["Decision Tree"]["accuracy"]*100:.2f}%  '
    f'Precision={results["Decision Tree"]["precision"]*100:.2f}%  '
    f'Recall={results["Decision Tree"]["recall"]*100:.2f}%  '
    f'F1={results["Decision Tree"]["f1"]*100:.2f}%',
    fontsize=11
)

# Tambahkan label TN/FP/FN/TP
labels = [['TN', 'FP'], ['FN', 'TP']]
for i in range(2):
    for j in range(2):
        ax.text(j, i + 0.35, labels[i][j],
                ha='center', va='center', fontsize=10,
                color='white' if cm_dt[i, j] > thresh else 'gray')

plt.tight_layout()
plt.savefig('confusion_matrix_dt.png', dpi=300, bbox_inches='tight')
plt.close()
print("    Tersimpan: confusion_matrix_dt.png")

# ============================================================
# STEP 13: CONFUSION MATRIX - Semua algoritma (1 figure, 3 subplot)
# ============================================================
print("\n[10] Membuat confusion matrix semua algoritma...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

algo_names = ['Decision Tree', 'Naive Bayes', 'K-Nearest Neighbor']
classes    = ['Tidak Perlu', 'Perlu']

for ax, name in zip(axes, algo_names):
    cm = results[name]['cm']
    thresh = cm.max() / 2.0

    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center', fontsize=15, fontweight='bold',
                    color='white' if cm[i, j] > thresh else 'black')

    ax.set_xlabel('Prediksi', fontsize=10)
    ax.set_ylabel('Aktual', fontsize=10)
    ax.set_title(
        f'{name}\nAUC={results[name]["auc"]:.4f}  Acc={results[name]["accuracy"]*100:.2f}%',
        fontsize=11
    )

plt.suptitle('Confusion Matrix - Komparasi Algoritma Klasifikasi PJU',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('confusion_matrix_komparasi.png', dpi=300, bbox_inches='tight')
plt.close()
print("    Tersimpan: confusion_matrix_komparasi.png")

print("\n" + "="*60)
print("SELESAI. File output:")
print("  - kurva_roc.png                → kurva ROC untuk artikel")
print("  - confusion_matrix_dt.png      → CM Decision Tree untuk artikel")
print("  - confusion_matrix_komparasi.png → CM semua algoritma")
print("="*60)

# Tambahkan sementara di akhir evaluasi_model_pju.py
# atau jalankan terpisah setelah model sudah dilatih

fi_df = pd.DataFrame({
    'feature': available_features,
    'importance': models['Decision Tree'].feature_importances_
}).sort_values('importance', ascending=False)

print("\nSEMUA FITUR (13):")
for i, (_, row) in enumerate(fi_df.iterrows(), 1):
    print(f"  {i:2d}. {row['feature']:30} {row['importance']:.4f}  ({row['importance']*100:.2f}%)")

# Tambahkan sementara di akhir evaluasi_model_pju.py
predicted_all = models['Decision Tree'].predict(X)

print("\nREKOMENDASI SISTEM:")
print(f"  Total PJU             : {len(df)}")
print(f"  Perlu penambahan      : {predicted_all.sum()} ({predicted_all.sum()/len(df)*100:.1f}%)")
print(f"  Tidak perlu           : {(predicted_all==0).sum()} ({(predicted_all==0).sum()/len(df)*100:.1f}%)")
print(f"  Perlu perbaikan       : {df['is_mati'].sum()} ({df['is_mati'].sum()/len(df)*100:.1f}%)")
print(f"  Perlu upgrade         : {df['is_old_lamp'].sum()} ({df['is_old_lamp'].sum()/len(df)*100:.1f}%)")
print(f"  Perlu peningkatan daya: {df['is_low_power'].sum()} ({df['is_low_power'].sum()/len(df)*100:.1f}%)")

# Priority score
df['predicted_need'] = predicted_all
df['priority_score_calc'] = 0.0
df.loc[df['gap_category']     == 3, 'priority_score_calc'] += 8.0
df.loc[df['kepadatan']         < 2,  'priority_score_calc'] += 6.0
df.loc[df['isolated_area']    == 1,  'priority_score_calc'] += 7.0
df.loc[df['underserved_area'] == 1,  'priority_score_calc'] += 5.0
df.loc[df['gap_category']     == 2,  'priority_score_calc'] += 4.0
df.loc[df['is_mati']          == 1,  'priority_score_calc'] += 3.0
df.loc[df['is_old_lamp']      == 1,  'priority_score_calc'] += 2.0
df.loc[df['is_low_power']     == 1,  'priority_score_calc'] += 1.5
df.loc[df['hotspot_score']    >= 7,  'priority_score_calc'] += 2.0
df.loc[df['buffer_prioritas'] == True, 'priority_score_calc'] += 3.0

max_score = df['priority_score_calc'].max()
if max_score > 10:
    df['priority_score_calc'] = (df['priority_score_calc'] / max_score * 10).round(1)
else:
    df['priority_score_calc'] = df['priority_score_calc'].clip(0, 10).round(1)

print(f"  Priority score >= 7   : {((df['predicted_need']==1) & (df['priority_score_calc']>=7)).sum()}")