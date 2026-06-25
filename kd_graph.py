"""
K-Distance Graph & Sensitivity Analysis DBSCAN
Sistem Rekomendasi PJU - Michelle Umboh
=========================================
Jalankan: python kdistance_graph.py
Output:
  - kdistance_graph.png   → untuk artikel (justifikasi eps=0.0018)
  - dbscan_sensitivity.png → sensitivity analysis min_samples
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# KONFIGURASI - samakan dengan evaluasi_model_pju.py
# ============================================================
DATASET_PATH = "dataset.xlsx"  # <-- sesuaikan nama file kamu
EPS_SELECTED  = 0.0018
EPS_METER     = EPS_SELECTED * 111 * 1000  # konversi ke meter

# ============================================================
# STEP 1: LOAD & PREPROCESSING (minimal, hanya koordinat)
# ============================================================
print("="*60)
print("K-DISTANCE GRAPH & SENSITIVITY ANALYSIS DBSCAN")
print("="*60)

print("\n[1] Loading dataset...")
if DATASET_PATH.endswith('.csv'):
    df = pd.read_csv(DATASET_PATH)
else:
    df = pd.read_excel(DATASET_PATH)

df = df.dropna().drop_duplicates()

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

df = df.reset_index(drop=True)
coordinates = df[['latitude', 'longitude']].values
print(f"    {len(coordinates)} titik PJU dimuat.")

# ============================================================
# STEP 2: K-DISTANCE GRAPH (k=3, sesuai min_samples=3)
# ============================================================
print("\n[2] Menghitung k-distance (k=3)...")

k = 3  # sama dengan min_samples
nbrs = NearestNeighbors(n_neighbors=k).fit(coordinates)
distances, _ = nbrs.kneighbors(coordinates)

# Ambil jarak ke tetangga ke-k (kolom terakhir), urutkan descending
k_distances = np.sort(distances[:, k-1])[::-1]

# Cari "elbow" point otomatis (titik dengan perubahan gradien terbesar)
gradients  = np.diff(k_distances)
elbow_idx  = np.argmax(np.abs(gradients)) + 1
elbow_eps  = k_distances[elbow_idx]
elbow_meter = elbow_eps * 111 * 1000

print(f"    Elbow point terdeteksi: eps ≈ {elbow_eps:.4f} ({elbow_meter:.0f} meter)")
print(f"    Parameter yang digunakan: eps = {EPS_SELECTED} ({EPS_METER:.0f} meter)")

# ============================================================
# STEP 3: PLOT K-DISTANCE GRAPH
# ============================================================
print("\n[3] Membuat k-distance graph...")

fig, ax = plt.subplots(figsize=(9, 5))

x_points = np.arange(len(k_distances))
ax.plot(x_points, k_distances, color='#1f77b4', lw=1.5, label='3-distance')

# Garis elbow
ax.axhline(y=elbow_eps, color='orange', linestyle='--', lw=1.5,
           label=f'Elbow point ≈ {elbow_eps:.4f} ({elbow_meter:.0f} m)')

# Garis eps yang dipilih
ax.axhline(y=EPS_SELECTED, color='red', linestyle='-', lw=2,
           label=f'eps yang dipilih = {EPS_SELECTED} ({EPS_METER:.0f} m)')

# Anotasi elbow
ax.annotate(f'Elbow\n({elbow_eps:.4f})',
            xy=(elbow_idx, elbow_eps),
            xytext=(elbow_idx + len(k_distances)*0.05, elbow_eps + 0.0003),
            fontsize=9, color='orange',
            arrowprops=dict(arrowstyle='->', color='orange', lw=1.2))

# Anotasi eps dipilih
ax.annotate(f'eps = {EPS_SELECTED}\n(≈ {EPS_METER:.0f} m)',
            xy=(len(k_distances)*0.6, EPS_SELECTED),
            xytext=(len(k_distances)*0.6, EPS_SELECTED + 0.0005),
            fontsize=9, color='red',
            arrowprops=dict(arrowstyle='->', color='red', lw=1.2))

ax.set_xlabel('Titik PJU (diurutkan berdasarkan jarak)', fontsize=11)
ax.set_ylabel('Jarak ke tetangga ke-3 (derajat koordinat)', fontsize=11)
ax.set_title('K-Distance Graph (k=3) untuk Penentuan Parameter eps DBSCAN\n'
             'Sistem Rekomendasi PJU Kabupaten Minahasa', fontsize=12)
ax.legend(fontsize=10, loc='upper right')
ax.grid(True, alpha=0.3)

# Tambahkan secondary y-axis dalam meter
ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim()[0] * 111000, ax.get_ylim()[1] * 111000)
ax2.set_ylabel('Jarak (meter)', fontsize=11)

plt.tight_layout()
plt.savefig('kdistance_graph.png', dpi=300, bbox_inches='tight')
plt.close()
print("    Tersimpan: kdistance_graph.png")

# ============================================================
# STEP 4: SENSITIVITY ANALYSIS - variasi eps & min_samples
# ============================================================
print("\n[4] Menjalankan sensitivity analysis...")

eps_values        = [0.0009, 0.0013, 0.0018, 0.0023, 0.0027]
min_samples_values = [2, 3, 4, 5]

# Simpan hasil
results_sensitivity = {}

for ms in min_samples_values:
    n_clusters_list  = []
    n_isolated_list  = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(coordinates)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_isolated = (labels == -1).sum()
        n_clusters_list.append(n_clusters)
        n_isolated_list.append(n_isolated)
    results_sensitivity[ms] = {
        'clusters':  n_clusters_list,
        'isolated':  n_isolated_list
    }

# Print tabel sensitivity ke terminal
print(f"\n{'eps':>8} {'meter':>8} | ", end='')
for ms in min_samples_values:
    print(f"  min={ms}(cl/iso)", end='')
print()
print("-" * 70)

for i, eps in enumerate(eps_values):
    meter = eps * 111 * 1000
    marker = " ← DIPILIH" if eps == EPS_SELECTED else ""
    print(f"{eps:>8.4f} {meter:>7.0f}m | ", end='')
    for ms in min_samples_values:
        cl  = results_sensitivity[ms]['clusters'][i]
        iso = results_sensitivity[ms]['isolated'][i]
        print(f"  {cl:4d}/{iso:<4d}   ", end='')
    print(marker)

# ============================================================
# STEP 5: PLOT SENSITIVITY ANALYSIS
# ============================================================
print("\n[5] Membuat plot sensitivity analysis...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors_sa = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
eps_labels = [f'{e:.4f}\n({e*111000:.0f}m)' for e in eps_values]

# Plot 1: Jumlah Klaster
ax1 = axes[0]
for ms, color in zip(min_samples_values, colors_sa):
    ax1.plot(eps_labels, results_sensitivity[ms]['clusters'],
             marker='o', lw=2, color=color, label=f'min_samples={ms}')

# Tandai parameter yang dipilih
eps_idx = eps_values.index(EPS_SELECTED)
for ms, color in zip(min_samples_values, colors_sa):
    ax1.scatter(eps_labels[eps_idx],
                results_sensitivity[ms]['clusters'][eps_idx],
                s=120, color=color, zorder=5, edgecolors='black', linewidths=1.5)

ax1.axvline(x=eps_idx, color='red', linestyle='--', alpha=0.4, lw=1.5)
ax1.set_xlabel('Nilai eps (derajat / meter)', fontsize=11)
ax1.set_ylabel('Jumlah Klaster', fontsize=11)
ax1.set_title('Jumlah Klaster vs eps', fontsize=12)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# Plot 2: Jumlah Titik Terisolasi
ax2 = axes[1]
for ms, color in zip(min_samples_values, colors_sa):
    ax2.plot(eps_labels, results_sensitivity[ms]['isolated'],
             marker='s', lw=2, color=color, label=f'min_samples={ms}')

for ms, color in zip(min_samples_values, colors_sa):
    ax2.scatter(eps_labels[eps_idx],
                results_sensitivity[ms]['isolated'][eps_idx],
                s=120, color=color, zorder=5, edgecolors='black', linewidths=1.5)

ax2.axvline(x=eps_idx, color='red', linestyle='--', alpha=0.4, lw=1.5)
ax2.set_xlabel('Nilai eps (derajat / meter)', fontsize=11)
ax2.set_ylabel('Jumlah Titik Terisolasi', fontsize=11)
ax2.set_title('Jumlah Titik Terisolasi vs eps', fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# Anotasi parameter yang dipilih
for ax in axes:
    ax.annotate('Parameter\ndipilih',
                xy=(eps_idx, ax.get_ylim()[0]),
                xytext=(eps_idx + 0.3, ax.get_ylim()[0] + (ax.get_ylim()[1]-ax.get_ylim()[0])*0.1),
                fontsize=8, color='red',
                arrowprops=dict(arrowstyle='->', color='red', lw=1))

plt.suptitle('Sensitivity Analysis Parameter DBSCAN\n'
             'Sistem Rekomendasi PJU Kabupaten Minahasa',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('dbscan_sensitivity.png', dpi=300, bbox_inches='tight')
plt.close()
print("    Tersimpan: dbscan_sensitivity.png")

print("\n" + "="*60)
print("SELESAI. File output:")
print("  - kdistance_graph.png    → masukkan ke artikel")
print("  - dbscan_sensitivity.png → masukkan ke artikel")
print("="*60)