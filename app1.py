"""
PJU System - Main Application
Production-Ready Flask App with SQLite Integration
"""

import os
import time as time_module
from datetime import datetime
from flask import Flask, render_template, redirect, url_for, request, flash, jsonify, send_file, make_response, session
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_migrate import Migrate
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from functools import wraps
import pytz

# Import models and config
from models import db, User, Analysis, PJUData, PriorityArea, FeatureImportance, KecamatanStats
from config import config
from sqlalchemy.orm import joinedload

# ========== EXPERT LABELING THRESHOLDS ==========
# Fixed thresholds untuk consistency antara upload dan reanalyze
# Calibrated based on data analysis:
#   - Dataset: 2506 PJU
#   - Total Risk Q75: 41.3, Q60: 35.4
#   - Mean: 33.5, Range: 14-100
EXPERT_LABELING_USE_QUANTILE = True
EXPERT_LABELING_QUANTILE_HIGH = 0.75
EXPERT_LABELING_QUANTILE_MEDIUM = 0.60
EXPERT_LABELING_SPATIAL_THRESHOLD = 50.0

print(f"[CONFIG] Using QUANTILE-BASED thresholds with rounding for consistency")
# ================================================

# Initialize Flask app
app = Flask(__name__)

# Load configuration
env = os.environ.get('FLASK_ENV', 'development')
app.config.from_object(config[env])

# SQLite Configuration untuk Windows
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    'connect_args': {
        'timeout': 30,
        'check_same_thread': False
    },
    'pool_pre_ping': True,
    'pool_recycle': 3600
}


# Initialize extensions
db.init_app(app)
migrate = Migrate(app, db)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Silakan login terlebih dahulu untuk mengakses halaman ini.'
login_manager.login_message_category = 'warning'

# ========== TEMPLATE FILTERS ==========

@app.template_filter('local_datetime')
def local_datetime_filter(dt, timezone='Asia/Makassar'):
    """Convert UTC datetime to local timezone"""
    if dt is None:
        return '-'
    
    # Jika datetime belum timezone-aware, anggap sebagai UTC
    if dt.tzinfo is None:
        dt = pytz.utc.localize(dt)
    
    # Convert ke timezone lokal
    local_tz = pytz.timezone(timezone)
    local_dt = dt.astimezone(local_tz)
    
    return local_dt.strftime('%d %b %Y, %H:%M')  # ✅ BENAR - tanpa | local_datetime

@app.template_filter('local_date')
def local_date_filter(dt, timezone='Asia/Makassar'):
    """Convert UTC datetime to local date"""
    if dt is None:
        return '-'
    
    if dt.tzinfo is None:
        dt = pytz.utc.localize(dt)
    
    local_tz = pytz.timezone(timezone)
    local_dt = dt.astimezone(local_tz)
    
    return local_dt.strftime('%d %b %Y')  # ✅ BENAR

@app.template_filter('local_time')
def local_time_filter(dt, timezone='Asia/Makassar'):
    """Convert UTC datetime to local time"""
    if dt is None:
        return '-'
    
    if dt.tzinfo is None:
        dt = pytz.utc.localize(dt)
    
    local_tz = pytz.timezone(timezone)
    local_dt = dt.astimezone(local_tz)
    
    return local_dt.strftime('%H:%M')  # ✅ BENAR

# Create necessary folders
UPLOAD_FOLDER = app.config.get('UPLOAD_FOLDER', 'uploads')
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

def no_cache(view):
    """Decorator untuk mencegah browser caching"""
    @wraps(view)
    def no_cache_view(*args, **kwargs):
        response = make_response(view(*args, **kwargs))
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '-1'
        return response
    return no_cache_view

# User loader for Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Helper functions
def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def get_unique_filename(filename):
    """Generate unique filename with timestamp"""
    name, ext = os.path.splitext(secure_filename(filename))
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{name}_{timestamp}{ext}"

# ========== AUTHENTICATION ROUTES ==========

@app.route('/login', methods=['GET', 'POST'])
@no_cache
def login():
    """User login"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        remember = request.form.get('remember', False)
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user, remember=remember)
            user.last_login = datetime.utcnow()
            db.session.commit()
            
            flash(f'Selamat datang, {user.full_name or user.username}!', 'success')
            
            # Redirect to next page or dashboard
            next_page = request.args.get('next')
            return redirect(next_page) if next_page else redirect(url_for('index'))
        else:
            flash('Username atau password salah!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
@no_cache  # Tambahkan ini setelah verify tidak error
def logout():
    """User logout"""
    logout_user()
    flash('Anda telah logout.', 'info')
    return redirect(url_for('login'))

# ========== MAIN ROUTES ==========

@app.route('/')
def index():
    """Home/Landing page"""
    if current_user.is_authenticated:
        # Get latest analysis for this user
        latest_analysis = Analysis.query.filter_by(user_id=current_user.id)\
            .order_by(Analysis.created_at.desc()).first()
        
        # Get statistics
        total_analyses = Analysis.query.filter_by(user_id=current_user.id).count()
        
        return render_template('index.html', 
                             latest_analysis=latest_analysis,
                             total_analyses=total_analyses)
    
    return render_template('index.html')


@app.route('/upload', methods=['GET', 'POST'])
@login_required
@no_cache
def upload():
    """Upload and process dataset"""
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('Tidak ada file yang diupload', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('Tidak ada file yang dipilih', 'error')
            return redirect(request.url)
        
        if not allowed_file(file.filename):
            flash('Format file tidak didukung. Gunakan .xlsx, .xls, atau .csv', 'error')
            return redirect(request.url)
        
        filepath = None  # Initialize untuk cleanup
        
        try:
            start_time = time_module.time()
            
            # Save uploaded file
            original_filename = file.filename
            unique_filename = get_unique_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
            file.save(filepath)
            
            print(f"[UPLOAD] File saved: {filepath}")
            
            # Read file
            if filepath.endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                df = pd.read_excel(filepath)
            
            print(f"[UPLOAD] Dataset loaded: {len(df)} rows")
            
            # Validate columns
            required_columns = ['TITIK KOORDINAT', 'JENIS LAMPU', 'CLASS DAYA (WATT)', 'KETERANGAN']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                flash(f'Kolom wajib hilang: {", ".join(missing_columns)}', 'error')
                if filepath and os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(request.url)
            
            # PROCESS DATA
            print(f"[UPLOAD] Starting analysis...")
            
            result_filename, created_analysis_id = process_and_save_analysis_optimized(
                df, current_user.id, original_filename, unique_filename
            )
            
            print(f"[UPLOAD] Analysis function returned ID: {created_analysis_id}")
            
            # CRITICAL: COMMIT & VERIFY
            db.session.commit()  # Pastikan semua perubahan dari proses sudah commit
            
            # Ambil object Analysis dengan nama berbeda (hindari konflik)
            created_analysis = Analysis.query.get(created_analysis_id)
            
            if not created_analysis:
                raise Exception(f"Analysis ID {created_analysis_id} not found after commit!")
            
            print(f"[UPLOAD] Analysis verified: ID={created_analysis.id}, Total PJU={created_analysis.total_pju}")
            
            # Update processing time
            processing_time = time_module.time() - start_time
            created_analysis.processing_time = processing_time
            db.session.commit()
            
            print(f"[UPLOAD] Processing time updated: {processing_time:.2f}s")
            
            # Clean up uploaded file
            if filepath and os.path.exists(filepath):
                os.remove(filepath)
                print(f"[UPLOAD] Cleaned up: {filepath}")
            
            flash(f'✅ File berhasil diproses dalam {processing_time:.2f} detik! Total PJU: {created_analysis.total_pju}', 'success')
            
            return redirect(url_for('dashboard', analysis_id=created_analysis_id))
        
        except Exception as e:
            print(f"[UPLOAD ERROR] General error: {str(e)}")
            import traceback
            traceback.print_exc()
            
            db.session.rollback()
            
            # Clean up file
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass
            
            flash(f'❌ Error saat memproses file: {str(e)}', 'error')
            return redirect(request.url)
    
    # GET request - show form
    return render_template('upload.html')

# ========== OPTIMIZED ANALYSIS FUNCTION ==========

def process_and_save_analysis_optimized(df, user_id, original_filename, unique_filename):
    """
    OPTIMIZED VERSION 4.0 - Decision Tree as Core Decision Maker
    
    Approach:
    1. Feature Engineering (Spatial Analysis)
    2. Expert-based Labeling (for training)
    3. Decision Tree learns patterns
    4. ML makes final decisions
    """

    try:
        # ==== PREPROCESSING ====
        initial_rows = len(df)
        df = df.dropna()
        df = df.drop_duplicates()
        
        print(f"[V4.0] Data loaded: {len(df)} rows")        
        # ==== ENCODING ====
        encoding_maps = {
            'JENIS LAMPU': {'MERKURI': 1, 'LED': 2, 'PIJAR': 3, 'SPIRAL': 4},
            'KATEGORI LAMPU': {'PELEPAS GAS': 1, 'NON PELEPAS GAS': 0},
            'KETERANGAN': {'NYALA': 1, 'TIDAK NYALA': 0},
            'JENIS SAMBUNGAN PJU': {'ABONEMEN': 1, 'METERISASI': 0}
        }
        
        for col, mapping in encoding_maps.items():
            if col in df.columns:
                df[col] = df[col].str.upper().map(mapping).fillna(-1).astype(int)
        
        # ==== SPLIT COORDINATES ====
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            if ',' in str(df['TITIK KOORDINAT'].iloc[0]):
                df[['latitude', 'longitude']] = df['TITIK KOORDINAT'].str.split(',', expand=True)
            else:
                df[['latitude', 'longitude']] = df['TITIK KOORDINAT'].str.split(expand=True)
            
            df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
            df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
            df = df.dropna(subset=['latitude', 'longitude'])
        
        # ========================================
        # STEP 1: FEATURE ENGINEERING
        # ========================================
        print(f"\n[V4.0] ========== FEATURE ENGINEERING ==========")
        
        coordinates = df[['latitude', 'longitude']].values
        
        if np.isnan(coordinates).any():
            print("[V4.0 WARNING] Found NaN in coordinates, cleaning...")
            df = df.dropna(subset=['latitude', 'longitude'])
            coordinates = df[['latitude', 'longitude']].values
        
        print(f"[V4.0] Analyzing {len(df)} PJU points...")
        
        kdtree = KDTree(coordinates)
        
        RADIUS_100M = 0.0009
        GAP_THRESHOLD_30M = 0.00027
        GAP_THRESHOLD_50M = 0.00045
        
        def calculate_spatial_features(i, row):
            """Calculate spatial features for ML"""
            try:
                distances, neighbors = kdtree.query([row['latitude'], row['longitude']], k=min(50, len(df)))
                
                neighbors_100m = neighbors[distances <= RADIUS_100M]
                neighbors_100m = neighbors_100m[neighbors_100m != i] if len(neighbors_100m) > 0 else []
                
                if len(distances) > 1:
                    nearest_distance = distances[1]
                else:
                    nearest_distance = 999
                
                if len(neighbors_100m) > 0:
                    kepadatan = len(neighbors_100m)
                    daya_rata_rata = df.iloc[neighbors_100m]['CLASS DAYA (WATT)'].mean()
                    prop_tidak_nyala = (df.iloc[neighbors_100m]['KETERANGAN'] == 0).mean() * 100
                    prop_pelepas_gas = (df.iloc[neighbors_100m]['JENIS LAMPU'] == 1).mean() * 100
                    
                    old_lamps = ((df.iloc[neighbors_100m]['JENIS LAMPU'] == 1) | 
                                (df.iloc[neighbors_100m]['JENIS LAMPU'] == 3)).sum()
                    prop_old_lamps = (old_lamps / len(neighbors_100m)) * 100
                else:
                    kepadatan = 0
                    daya_rata_rata = row['CLASS DAYA (WATT)']
                    prop_tidak_nyala = (row['KETERANGAN'] == 0) * 100
                    prop_pelepas_gas = (row.get('KATEGORI LAMPU', 0) == 1) * 100
                    prop_old_lamps = ((row['JENIS LAMPU'] == 1) or (row['JENIS LAMPU'] == 3)) * 100
                
                if nearest_distance > GAP_THRESHOLD_50M:
                    gap_category = 3
                    gap_prioritas = True
                elif nearest_distance > GAP_THRESHOLD_30M:
                    gap_category = 2
                    gap_prioritas = False
                else:
                    gap_category = 1
                    gap_prioritas = False
                
                buffer_prioritas = (row['KETERANGAN'] == 0) and (kepadatan < 2)
                hotspot_score = min(10.0, (prop_tidak_nyala / 50.0) * 10.0)
                rasio_pencahayaan = df.iloc[neighbors_100m]['CLASS DAYA (WATT)'].sum() / kepadatan if kepadatan > 0 else row['CLASS DAYA (WATT)']
                
                return (
                    int(kepadatan), float(daya_rata_rata), float(prop_tidak_nyala), 
                    float(prop_pelepas_gas), float(prop_old_lamps), float(nearest_distance),
                    int(gap_category), bool(gap_prioritas), bool(buffer_prioritas),
                    float(hotspot_score), float(rasio_pencahayaan)
                )
            except Exception as e:
                print(f"[V4.0 ERROR] Row {i} failed: {str(e)}")
                return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, False, False, 0.0, 0.0)
        
        # Calculate spatial features
        print("[V4.0] Calculating spatial features...")
        spatial_results = []
        for i, row in df.iterrows():
            result = calculate_spatial_features(i, row)
            if result is None:
                result = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, False, False, 0.0, 0.0)
            spatial_results.append(result)
        
        # Assign to DataFrame
        df['kepadatan'] = [r[0] for r in spatial_results]
        df['daya_rata_rata'] = [r[1] for r in spatial_results]
        df['prop_tidak_nyala'] = [r[2] for r in spatial_results]
        df['prop_pelepas_gas'] = [r[3] for r in spatial_results]
        df['prop_old_lamps'] = [r[4] for r in spatial_results]
        df['nearest_distance_km'] = [r[5] * 111 for r in spatial_results]
        df['gap_category'] = [r[6] for r in spatial_results]
        df['gap_prioritas'] = [r[7] for r in spatial_results]
        df['buffer_prioritas'] = [r[8] for r in spatial_results]
        df['hotspot_score'] = [r[9] for r in spatial_results]
        df['rasio_pencahayaan'] = [r[10] for r in spatial_results]
        
        df = df.fillna(0)
        
        print(f"[V4.0] Spatial features calculated: {len(spatial_results)} rows")
        
        # CLUSTERING ANALYSIS
        from sklearn.cluster import DBSCAN
        
        print(f"[V4.0] Running DBSCAN clustering...")
        clustering = DBSCAN(eps=0.0018, min_samples=3).fit(coordinates)
        df['cluster_id'] = clustering.labels_
        df['isolated_area'] = (df['cluster_id'] == -1).astype(int)
        
        isolated_count = df['isolated_area'].sum()
        cluster_count = len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        print(f"[V4.0] Clusters: {cluster_count}, Isolated: {isolated_count}")
        
        # ANALISIS KECAMATAN
        print(f"[V4.0] Analyzing per kecamatan...")
        kecamatan_stats = df.groupby('KECAMATAN').agg({
            'NO': 'count',
            'latitude': ['min', 'max'],
            'longitude': ['min', 'max'],
            'kepadatan': 'mean'
        }).reset_index()
        
        kecamatan_stats.columns = [
            'kecamatan', 'total_pju',
            'lat_min', 'lat_max', 'lng_min', 'lng_max',
            'avg_kepadatan'
        ]
        
        kecamatan_stats['luas_estimasi_km2'] = (
            (kecamatan_stats['lat_max'] - kecamatan_stats['lat_min']) * 111 *
            (kecamatan_stats['lng_max'] - kecamatan_stats['lng_min']) * 111 * 
            np.cos(np.radians(kecamatan_stats['lat_min']))
        )
        kecamatan_stats['luas_estimasi_km2'] = kecamatan_stats['luas_estimasi_km2'].replace(0, 0.01)
        kecamatan_stats['pju_per_km2'] = kecamatan_stats['total_pju'] / kecamatan_stats['luas_estimasi_km2']
        
        median_density = kecamatan_stats['pju_per_km2'].median()
        kecamatan_stats['underserved'] = (
            (kecamatan_stats['pju_per_km2'] < 10) |
            (kecamatan_stats['pju_per_km2'] < median_density * 0.5)
        )
        
        underserved_kec = kecamatan_stats[kecamatan_stats['underserved']]['kecamatan'].tolist()
        df['underserved_area'] = df['KECAMATAN'].isin(underserved_kec).astype(int)
        
        print(f"[V4.0] Kecamatan underserved: {len(underserved_kec)} dari {len(kecamatan_stats)}")
        
        # DOMAIN FEATURES (Binary flags untuk ML)
        print(f"[V4.0] Creating domain features...")
        df['is_mati'] = (df['KETERANGAN'] == 0).astype(int)
        df['is_merkuri'] = (df['JENIS LAMPU'] == 1).astype(int)
        df['is_pijar'] = (df['JENIS LAMPU'] == 3).astype(int)
        df['is_led'] = (df['JENIS LAMPU'] == 2).astype(int)
        df['is_old_lamp'] = ((df['JENIS LAMPU'] == 1) | (df['JENIS LAMPU'] == 3)).astype(int)
        
        df['is_low_power'] = (
            ((df['JENIS LAMPU'] == 2) & (df['CLASS DAYA (WATT)'] < 50)) |
            ((df['JENIS LAMPU'] == 1) & (df['CLASS DAYA (WATT)'] < 60)) |
            ((df['JENIS LAMPU'] == 4) & (df['CLASS DAYA (WATT)'] < 40)) |
            ((df['JENIS LAMPU'] == 3) & (df['CLASS DAYA (WATT)'] < 80))
        ).astype(int)
        
        df['gap_large'] = (df['gap_category'] == 3).astype(int)
        df['gap_medium'] = (df['gap_category'] == 2).astype(int)
        df['kepadatan_rendah'] = (df['kepadatan'] < 2).astype(int)
        df['kepadatan_sangat_rendah'] = (df['kepadatan'] == 0).astype(int)
        
        # Kategori perbaikan/upgrade (BUKAN untuk penambahan!)
        df['perlu_perbaikan'] = df['is_mati']
        df['perlu_upgrade'] = df['is_old_lamp']
        df['perlu_peningkatan_daya'] = df['is_low_power']
        
        print(f"[V4.0] Domain features created")
        
        # ========================================
        # STEP 2: EXPERT LABELING (IMPROVED - NO DATA LEAKAGE)
        # ========================================
        print(f"\n[V4.0] ========== EXPERT LABELING (AGGREGATED SCORING) ==========")

        # ========================================
        # A. BUAT RISK SCORES (Aggregated dari multiple factors)
        # ========================================

        # 1. SPATIAL RISK SCORE (0-100)
        # Semakin tinggi = semakin perlu PJU tambahan
        df['spatial_risk'] = 0.0

        # Gap category: 0/1/2/3 → Score: 0/10/25/40
        df.loc[df['gap_category'] == 3, 'spatial_risk'] += 40  # Gap besar
        df.loc[df['gap_category'] == 2, 'spatial_risk'] += 25  # Gap sedang
        df.loc[df['gap_category'] == 1, 'spatial_risk'] += 10  # Gap kecil

        # Kepadatan: Inverse scoring (semakin sedikit = semakin berisiko)
        # 0 PJU → +30, 1 PJU → +25, 2 PJU → +20, 3 PJU → +15, dst
        df['kepadatan_clipped'] = df['kepadatan'].clip(0, 10)  # Max 10
        df['spatial_risk'] += (10 - df['kepadatan_clipped']) * 3  # Max +30

        # Isolated area: 0/1 → Score: 0/20
        df.loc[df['isolated_area'] == 1, 'spatial_risk'] += 20

        # Underserved area: 0/1 → Score: 0/10
        df.loc[df['underserved_area'] == 1, 'spatial_risk'] += 10

        print(f"[V4.0] Spatial Risk - Min: {df['spatial_risk'].min():.1f}, Max: {df['spatial_risk'].max():.1f}, Mean: {df['spatial_risk'].mean():.1f}")

        # 2. CONDITION RISK SCORE (0-100)
        # Kondisi lampu buruk = risk tinggi (tapi ini BUKAN untuk penambahan, untuk prioritas)
        df['condition_risk'] = 0.0

        # Lampu mati: +30
        df.loc[df['is_mati'] == 1, 'condition_risk'] += 30

        # Lampu tua (Merkuri/Pijar): +20
        df.loc[df['is_old_lamp'] == 1, 'condition_risk'] += 20

        # Daya rendah: +15
        df.loc[df['is_low_power'] == 1, 'condition_risk'] += 15

        # Hotspot score: 0-10 → 0-20
        df['condition_risk'] += (df['hotspot_score'] / 10) * 20

        # Buffer priority: +15
        df.loc[df['buffer_prioritas'] == True, 'condition_risk'] += 15

        print(f"[V4.0] Condition Risk - Min: {df['condition_risk'].min():.1f}, Max: {df['condition_risk'].max():.1f}, Mean: {df['condition_risk'].mean():.1f}")

        # ========================================
        # B. KOMBINASI RISK SCORES
        # ========================================

        # Total risk = Spatial (70%) + Condition (30%)
        # Karena fokus utama adalah SPATIAL analysis untuk penambahan
        df['total_risk'] = (df['spatial_risk'] * 0.7) + (df['condition_risk'] * 0.3)

        print(f"[V4.0] Total Risk - Min: {df['total_risk'].min():.1f}, Max: {df['total_risk'].max():.1f}, Mean: {df['total_risk'].mean():.1f}")

        # ========================================
        # C. CREATE LABEL DENGAN DYNAMIC THRESHOLD
        # ========================================

        # Hitung threshold berdasarkan distribusi data
        # Kita ambil top 20-30% sebagai "perlu penambahan"
        # USING FIXED THRESHOLDS untuk consistency dengan reanalyze

        # Calculate quantile
        threshold_high_raw = df['total_risk'].quantile(EXPERT_LABELING_QUANTILE_HIGH)
        threshold_medium_raw = df['total_risk'].quantile(EXPERT_LABELING_QUANTILE_MEDIUM)
        
        # Round to nearest 0.5 untuk consistency (removes tiny numerical differences)
        threshold_high = round(threshold_high_raw * 2) / 2
        threshold_medium = round(threshold_medium_raw * 2) / 2
        spatial_threshold = EXPERT_LABELING_SPATIAL_THRESHOLD
        
        print(f"[V4.0] Quantile thresholds - Raw: High={threshold_high_raw:.2f}, Med={threshold_medium_raw:.2f}")
        print(f"[V4.0] Rounded thresholds - High={threshold_high:.1f}, Med={threshold_medium:.1f}, Spatial={spatial_threshold:.1f}")

        # Create label:
        # 1 = Perlu penambahan, jika:
        #    - Total risk tinggi (>= threshold_high), ATAU
        #    - Total risk medium (>= threshold_medium) DAN spatial risk dominan
        df['expert_label'] = (
            (df['total_risk'] >= threshold_high) |
            ((df['total_risk'] >= threshold_medium) & (df['spatial_risk'] >= spatial_threshold))
        ).astype(int)

        # ========================================
        # D. SUMMARY
        # ========================================

        expert_positive = df['expert_label'].sum()
        expert_negative = (df['expert_label'] == 0).sum()

        print(f"[V4.0] Expert labels created:")
        print(f"  - Positive (perlu penambahan): {expert_positive} ({expert_positive/len(df)*100:.1f}%)")
        print(f"  - Negative (tidak perlu): {expert_negative} ({expert_negative/len(df)*100:.1f}%)")

        # Validate: Harus ada kedua kelas
        if df['expert_label'].nunique() < 2:
            print(f"[V4.0 WARNING] Only one class in labels! Adjusting threshold...")
            # Fallback: paksa ambil top 20%
            threshold_fallback = df['total_risk'].quantile(0.80)
            df['expert_label'] = (df['total_risk'] >= threshold_fallback).astype(int)
            
            expert_positive = df['expert_label'].sum()
            expert_negative = (df['expert_label'] == 0).sum()
            print(f"[V4.0] Adjusted labels:")
            print(f"  - Positive: {expert_positive} ({expert_positive/len(df)*100:.1f}%)")
            print(f"  - Negative: {expert_negative} ({expert_negative/len(df)*100:.1f}%)")
        
        # ========================================
        # STEP 3: DECISION TREE TRAINING
        # ========================================
        print(f"\n[V4.0] ========== DECISION TREE TRAINING ==========")
        
        # Define features untuk ML
        ml_features = [
            # Koordinat
            'latitude', 'longitude',
            
            # Spatial features
            'kepadatan', 'daya_rata_rata',
            'prop_tidak_nyala', 'prop_old_lamps', 'hotspot_score',
            'rasio_pencahayaan',
            
            # Domain features
            'JENIS LAMPU', 'CLASS DAYA (WATT)',
            'is_mati', 'is_old_lamp', 'is_low_power'
        ]
        
        # Pastikan semua features ada
        available_features = [f for f in ml_features if f in df.columns]
        
        X = df[available_features]
        y = df['expert_label']
        
        print(f"[V4.0] Features used: {len(available_features)}")
        print(f"[V4.0] Training samples: {len(X)}")
        print(f"[V4.0] Positive class: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
        print(f"[V4.0] Negative class: {(y==0).sum()} ({(y==0).sum()/len(y)*100:.1f}%)")
        
        # Check class balance
        if y.nunique() < 2:
            print(f"[V4.0 WARNING] Only one class in target! Using expert labels as final prediction.")
            df['predicted_need'] = df['expert_label']
            accuracy = 1.0
            model = None
            feature_importance_df = None
        else:
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            print(f"[V4.0] Train set: {len(X_train)}, Test set: {len(X_test)}")
            
            # Train Decision Tree
            from sklearn.tree import DecisionTreeClassifier
            
            model = DecisionTreeClassifier(
                max_depth=8,                # Cukup dalam untuk capture patterns
                min_samples_split=20,       # Minimal 20 samples untuk split
                min_samples_leaf=10,        # Minimal 10 samples per leaf
                class_weight='balanced',    # Handle class imbalance
                random_state=42
            )
            
            print(f"[V4.0] Training Decision Tree...")
            model.fit(X_train, y_train)
            
            # ========================================
            # 5-FOLD CROSS VALIDATION
            # ========================================
            print(f"\n[V4.0] ========== 5-FOLD CROSS VALIDATION ==========")
            
            cv_model = DecisionTreeClassifier(
                max_depth=8,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight='balanced',
                random_state=42
            )
            
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
                X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
                y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
                
                cv_model.fit(X_fold_train, y_fold_train)
                fold_acc = accuracy_score(y_fold_val, cv_model.predict(X_fold_val))
                cv_scores.append(fold_acc)
                print(f"  Fold {fold}: {fold_acc:.4f}")
            
            cv_mean = np.mean(cv_scores)
            cv_std  = np.std(cv_scores)
            
            print(f"CV Mean Accuracy : {cv_mean:.4f} ({cv_mean*100:.2f}%)")
            print(f"CV Std Deviation : {cv_std:.4f} (±{cv_std*100:.2f}%)")
            
            # Predict
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Evaluate
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
            
            train_accuracy = accuracy_score(y_train, y_pred_train)
            test_accuracy = accuracy_score(y_test, y_pred_test)
            precision = precision_score(y_test, y_pred_test, zero_division=0)
            recall = recall_score(y_test, y_pred_test, zero_division=0)
            f1 = f1_score(y_test, y_pred_test, zero_division=0)
            
            print(f"\n[V4.0] ========== MODEL EVALUATION ==========")
            print(f"Train Accuracy: {train_accuracy:.4f}")
            print(f"Test Accuracy:  {test_accuracy:.4f}")
            print(f"Precision:      {precision:.4f}")
            print(f"Recall:         {recall:.4f}")
            print(f"F1-Score:       {f1:.4f}")
            print(f"CV Accuracy:    {cv_mean:.4f} ± {cv_std:.4f}")
            
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred_test)
            print(f"\nConfusion Matrix:")
            print(f"                Predicted NO  Predicted YES")
            print(f"Actual NO       {cm[0][0]:8d}      {cm[0][1]:8d}")
            print(f"Actual YES      {cm[1][0]:8d}      {cm[1][1]:8d}")
            
            # Feature Importance
            feature_importance_df = pd.DataFrame({
                'feature': available_features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n[V4.0] Top 10 Feature Importance:")
            for idx, row in feature_importance_df.head(10).iterrows():
                print(f"  {row['feature']:30} {row['importance']:.4f}")
            
            # ========================================
            # STEP 4: ML PREDICTION (Final Decision!)
            # ========================================
            print(f"\n[V4.0] ========== ML PREDICTION ==========")
            
            # Model MEMUTUSKAN, bukan rule!
            df['predicted_need'] = model.predict(X)
            
            accuracy = test_accuracy
        
        # ========================================
        # STEP 5: PRIORITY SCORING (Untuk Ranking)
        # ========================================
        print(f"\n[V4.0] ========== PRIORITY SCORING ==========")
        
        # Priority score untuk ranking (bukan untuk keputusan!)
        df['priority_score'] = 0.0
        
        # Spatial factors
        df.loc[df['gap_category'] == 3, 'priority_score'] += 8.0
        df.loc[df['kepadatan'] < 2, 'priority_score'] += 6.0
        df.loc[df['isolated_area'] == 1, 'priority_score'] += 7.0
        df.loc[df['underserved_area'] == 1, 'priority_score'] += 5.0
        df.loc[df['gap_category'] == 2, 'priority_score'] += 4.0
        
        # Condition factors (bonus)
        df.loc[df['is_mati'] == 1, 'priority_score'] += 3.0
        df.loc[df['is_old_lamp'] == 1, 'priority_score'] += 2.0
        df.loc[df['is_low_power'] == 1, 'priority_score'] += 1.5
        df.loc[df['hotspot_score'] >= 7, 'priority_score'] += 2.0
        df.loc[df['buffer_prioritas'] == True, 'priority_score'] += 3.0
        
        # Normalize
        max_score = df['priority_score'].max()
        if max_score > 10:
            df['priority_score'] = (df['priority_score'] / max_score * 10).round(1)
        else:
            df['priority_score'] = df['priority_score'].clip(0, 10).round(1)
        
        # Kriteria terpenuhi
        # df['kriteria_terpenuhi'] = ''
        # df.loc[df['is_mati'] == 1, 'kriteria_terpenuhi'] += 'LAMPU_MATI;'
        # df.loc[df['gap_large'] == 1, 'kriteria_terpenuhi'] += 'GAP_BESAR;'
        # df.loc[df['gap_medium'] == 1, 'kriteria_terpenuhi'] += 'GAP_SEDANG;'
        # df.loc[df['is_merkuri'] == 1, 'kriteria_terpenuhi'] += 'UPGRADE_MERKURI;'
        # df.loc[df['is_pijar'] == 1, 'kriteria_terpenuhi'] += 'UPGRADE_PIJAR;'
        # df.loc[df['is_low_power'] == 1, 'kriteria_terpenuhi'] += 'DAYA_RENDAH;'
        # df.loc[df['hotspot_score'] >= 7, 'kriteria_terpenuhi'] += 'HOTSPOT_TINGGI;'
        # df.loc[(df['hotspot_score'] >= 4) & (df['hotspot_score'] < 7), 'kriteria_terpenuhi'] += 'HOTSPOT_SEDANG;'
        # df.loc[df['kepadatan_rendah'] == 1, 'kriteria_terpenuhi'] += 'KEPADATAN_RENDAH;'
        # df.loc[df['buffer_prioritas'] == True, 'kriteria_terpenuhi'] += 'BUFFER_CRITICAL;'
        # df.loc[df['isolated_area'] == 1, 'kriteria_terpenuhi'] += 'AREA_TERISOLIR;'
        # df.loc[df['underserved_area'] == 1, 'kriteria_terpenuhi'] += 'KEC_UNDERSERVED;'
        
        # ========================================
        # SUMMARY
        # ========================================
        print(f"\n[V4.0] ========== SUMMARY ==========")
        count_need = df['predicted_need'].sum()
        count_no_need = (df['predicted_need'] == 0).sum()
        count_perbaikan = df['perlu_perbaikan'].sum()
        count_upgrade = df['perlu_upgrade'].sum()
        
        print(f"Total PJU: {len(df)}")
        print(f"ML Decision - Perlu Penambahan: {count_need} ({count_need/len(df)*100:.1f}%)")
        print(f"ML Decision - Tidak Perlu: {count_no_need} ({count_no_need/len(df)*100:.1f}%)")
        print(f"Perlu Perbaikan (Mati): {count_perbaikan} ({count_perbaikan/len(df)*100:.1f}%)")
        print(f"Perlu Upgrade (Tua): {count_upgrade} ({count_upgrade/len(df)*100:.1f}%)")
        print(f"Model Accuracy: {accuracy:.4f}")
        
        # ========================================
        # SAVE TO DATABASE
        # ========================================
        result_filename = f"result_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        new_analysis = Analysis(
            user_id=user_id,
            filename=original_filename,
            original_filename=original_filename,
            algorithm='Decision Tree (Hybrid Spatial ML)',
            features_used=len(available_features),
            optimization='V4.0 - ML as Core Decision Maker',
            total_pju=len(df),
            accuracy=accuracy,
            total_need=int(count_need),
            total_no_need=int(count_no_need),
            priority_high=int((df['priority_score'] >= 8).sum()),
            priority_medium=int(((df['priority_score'] >= 5) & (df['priority_score'] < 8)).sum()),
            priority_low=int((df['priority_score'] < 5).sum()),
            status='completed',
            processing_time=0.0
        )
        
        db.session.add(new_analysis)
        db.session.flush()
        
        # Save PJU Data
        print(f"[V4.0] New analysis created with ID: {new_analysis.id}")
        pju_data_list = []
        for idx, row in df.iterrows():
            try:
                pju = PJUData(
                    analysis_id=new_analysis.id,
                    no=str(row.get('NO', idx)),
                    kode_pju=str(row.get('KODE PJU', '')),
                    alamat=str(row.get('ALAMAT/DESA', '')),
                    kecamatan=str(row.get('KECAMATAN', '')),
                    latitude=float(row['latitude']),
                    longitude=float(row['longitude']),
                    jenis_lampu=int(row.get('JENIS LAMPU', -1)),
                    daya_watt=int(row.get('CLASS DAYA (WATT)', 0)),
                    keterangan=int(row.get('KETERANGAN', -1)),
                    kepadatan=int(row.get('kepadatan', 0)),
                    daya_rata_rata=float(row.get('daya_rata_rata', 0.0)),
                    prop_pelepas_gas=float(row.get('prop_pelepas_gas', 0.0)),
                    prop_tidak_nyala=float(row.get('prop_tidak_nyala', 0.0)),
                    rasio_pencahayaan=float(row.get('rasio_pencahayaan', 0.0)),
                    predicted_need=int(row['predicted_need']),
                    priority_score=int(row['priority_score']),
                    gap_prioritas=bool(row.get('gap_prioritas', False)),
                    buffer_prioritas=bool(row.get('buffer_prioritas', False)),
                    hotspot_score=float(row.get('hotspot_score', 0.0)),
                    perlu_perbaikan=bool(row.get('perlu_perbaikan', False)),
                    perlu_upgrade=bool(row.get('perlu_upgrade', False)),
                    perlu_peningkatan_daya=bool(row.get('perlu_peningkatan_daya', False)),
                    isolated_area=bool(row.get('isolated_area', False)),
                    underserved_area=bool(row.get('underserved_area', False)),
                    cluster_id=int(row.get('cluster_id', -1))
                )
                pju_data_list.append(pju)
            except Exception as e:
                print(f"[V4.0 WARNING] Failed to save PJU row {idx}: {str(e)}")
        
        db.session.bulk_save_objects(pju_data_list)
        
        # Save Priority Areas - ALL with priority_score >= 7
        PriorityArea.query.filter_by(analysis_id=new_analysis.id).delete()
        
        # Filter HIGH priority only (score >= 7) instead of top 20
        priority_df = df[
            (df['predicted_need'] == 1) & 
            (df['priority_score'] >= 7)
        ].sort_values(by='priority_score', ascending=False)
        
        for rank, (idx, row) in enumerate(priority_df.iterrows(), 1):
            try:
                priority_area = PriorityArea(
                    analysis_id=new_analysis.id,
                    rank=rank,
                    latitude=float(row['latitude']),
                    longitude=float(row['longitude']),
                    alamat=str(row.get('ALAMAT/DESA', '')),
                    kode_pju=str(row.get('KODE PJU', '')),
                    priority_score=int(row['priority_score']),
                    kepadatan=int(row.get('kepadatan', 0)),
                    prop_tidak_nyala=float(row.get('prop_tidak_nyala', 0.0))
                )
                db.session.add(priority_area)
            except Exception as e:
                print(f"[V4.0 WARNING] Failed to save PriorityArea rank {rank}: {str(e)}")
        
        # Save Feature Importance
        FeatureImportance.query.filter_by(analysis_id=new_analysis.id).delete()
        
        if feature_importance_df is not None:
            for rank, (idx, row) in enumerate(feature_importance_df.head(10).iterrows(), 1):
                fi = FeatureImportance(
                    analysis_id=new_analysis.id,
                    rank=rank,
                    feature_name=row['feature'],
                    importance_score=float(row['importance'])
                )
                db.session.add(fi)
        
        # Save Kecamatan Stats (if model exists)
        try:
            from models import KecamatanStats
            
            for _, kec_row in kecamatan_stats.iterrows():
                kec_data = df[df['KECAMATAN'] == kec_row['kecamatan']]
                
                kec_stat = KecamatanStats(
                    analysis_id=new_analysis.id,
                    kecamatan=kec_row['kecamatan'],
                    total_pju=int(kec_row['total_pju']),
                    avg_kepadatan=float(kec_row['avg_kepadatan']),
                    need_tambah=int(kec_data['predicted_need'].sum()),
                    need_perbaikan=int(kec_data['perlu_perbaikan'].sum()),
                    need_upgrade=int(kec_data['perlu_upgrade'].sum()),
                    luas_estimasi_km2=float(kec_row['luas_estimasi_km2']),
                    pju_per_km2=float(kec_row['pju_per_km2']),
                    is_underserved=bool(kec_row['underserved']),
                    lat_min=float(kec_row['lat_min']),
                    lat_max=float(kec_row['lat_max']),
                    lng_min=float(kec_row['lng_min']),
                    lng_max=float(kec_row['lng_max'])
                )
                db.session.add(kec_stat)
        except ImportError:
            print(f"[V4.0 INFO] KecamatanStats model not found, skipping")
        except Exception as e:
            print(f"[V4.0 WARNING] Failed to save kecamatan stats: {str(e)}")
        
        # Commit with retry
        import time
        max_retries = 5
        for attempt in range(max_retries):
            try:
                db.session.commit()
                print(f"[V4.0] ✅ Database committed successfully - Analysis ID: {new_analysis.id}")
                break
            except Exception as e:
                if 'locked' in str(e).lower() and attempt < max_retries - 1:
                    print(f"[V4.0] ⚠️  Database locked, retrying... ({attempt+1}/{max_retries})")
                    time.sleep(2)
                    db.session.rollback()
                else:
                    print(f"[V4.0] ❌ Database commit failed: {str(e)}")
                    db.session.rollback()
                    raise e
        
        return result_filename, new_analysis.id
    
    except Exception as e:
        db.session.rollback()
        raise e


@app.route('/dashboard/<int:analysis_id>')
@login_required
@no_cache
def dashboard(analysis_id):
    """Display analysis dashboard"""
    try:
        analysis = Analysis.query.get_or_404(analysis_id)
        
        # Check access based on role
        if not current_user.can_view_analysis(analysis):
            flash('Anda tidak memiliki akses ke analisis ini!', 'error')
            return redirect(url_for('history'))
        
        # Get PJU data
        pju_data = PJUData.query.filter_by(analysis_id=analysis_id).all()
        
        # Get priority areas - HIGH priority only (score >= 7)
        # Show ALL high priority areas, not limited to top N
        priority_areas = PriorityArea.query.filter_by(analysis_id=analysis_id)\
            .filter(PriorityArea.priority_score >= 7)\
            .order_by(PriorityArea.priority_score.desc(), PriorityArea.rank).all()
        
        # Get feature importance
        feature_importance = FeatureImportance.query.filter_by(analysis_id=analysis_id)\
            .order_by(FeatureImportance.rank).all()
        
        # Get kecamatan stats
        kecamatan_stats = KecamatanStats.query.filter_by(analysis_id=analysis_id).all()
        
        # Calculate average coordinates for map center
        if pju_data and len(pju_data) > 0:
            avg_lat = sum(p.latitude for p in pju_data) / len(pju_data)
            avg_lon = sum(p.longitude for p in pju_data) / len(pju_data)
        else:
            avg_lat, avg_lon = 0, 0
        
        # ========================================
        # CALCULATE STATS SUMMARY FROM PJU DATA
        # ========================================
        stats_summary = {
            'total_pju': len(pju_data),
            'need_new': 0,
            'need_repair': 0,
            'need_upgrade': 0,
            'clusters': 0,
            'isolated': 0,
        }
        
        if pju_data:
            stats_summary['need_new'] = sum(1 for p in pju_data if p.predicted_need == 1)
            stats_summary['need_repair'] = sum(1 for p in pju_data if hasattr(p, 'perlu_perbaikan') and p.perlu_perbaikan)
            stats_summary['need_upgrade'] = sum(1 for p in pju_data if hasattr(p, 'perlu_upgrade') and p.perlu_upgrade)
            stats_summary['isolated'] = sum(1 for p in pju_data if hasattr(p, 'isolated_area') and p.isolated_area)
            
            # Count unique clusters (excluding -1 = isolated)
            cluster_ids = set(p.cluster_id for p in pju_data if hasattr(p, 'cluster_id') and p.cluster_id != -1)
            stats_summary['clusters'] = len(cluster_ids)
        
        # ========================================
        # GET SELECTED PJU WITH ERROR HANDLING
        # ========================================
        selected_pju = None
        
        # Try from priority areas
        if priority_areas and len(priority_areas) > 0:
            try:
                first_priority = priority_areas[0]
                selected_pju = PJUData.query.filter_by(
                    analysis_id=analysis_id,
                    kode_pju=first_priority.kode_pju
                ).first()
            except Exception as e:
                print(f"[WARNING] Failed to get priority area: {e}")
                selected_pju = None
        
        # Fallback: Get first PJU that needs addition
        if not selected_pju and pju_data and len(pju_data) > 0:
            try:
                selected_pju = next((p for p in pju_data if p.predicted_need == 1), None)
            except Exception as e:
                print(f"[WARNING] Failed to get PJU with predicted_need: {e}")
        
        # Fallback: Get first PJU
        if not selected_pju and pju_data and len(pju_data) > 0:
            selected_pju = pju_data[0]
        
        # CV Accuracy
        cv_accuracy = analysis.accuracy if analysis.accuracy is not None else 0.0
        
        # Convert kecamatan_stats to JSON-serializable format
        kecamatan_stats_json = []
        if kecamatan_stats:
            for kec in kecamatan_stats:
                kecamatan_stats_json.append({
                    'kecamatan': kec.kecamatan,
                    'total_pju': kec.total_pju,
                    'pju_per_km2': float(kec.pju_per_km2),
                    'need_tambah': kec.need_tambah,
                    'need_perbaikan': kec.need_perbaikan,
                    'need_upgrade': kec.need_upgrade,
                    'is_underserved': kec.is_underserved,
                    'lat_min': float(kec.lat_min),
                    'lat_max': float(kec.lat_max),
                    'lng_min': float(kec.lng_min),
                    'lng_max': float(kec.lng_max),
                    'avg_kepadatan': float(kec.avg_kepadatan)
                })
        
        # Convert pju_data for convex hull (only essential fields)
        pju_data_json = []
        if pju_data:
            for pju in pju_data:
                pju_data_json.append({
                    'kecamatan': pju.kecamatan,
                    'latitude': float(pju.latitude),
                    'longitude': float(pju.longitude)
                })
        
        return render_template('dashboard.html',
                             analysis=analysis,
                             pju_data=pju_data,
                             priority_areas=priority_areas,
                             feature_importance=feature_importance,
                             avg_lat=avg_lat,
                             avg_lon=avg_lon,
                             cv_accuracy=cv_accuracy,
                             selected_pju=selected_pju,
                             kecamatan_stats=kecamatan_stats,
                             kecamatan_stats_json=kecamatan_stats_json,
                             pju_data_json=pju_data_json,
                             stats_summary=stats_summary
                             )
    
    except Exception as e:
        print(f"[ERROR] Dashboard error: {str(e)}")
        import traceback
        traceback.print_exc()
        flash(f'Error loading dashboard: {str(e)}', 'error')
        return redirect(url_for('history'))

@app.route('/history')
@login_required
@no_cache
def history():
    """Display user's analysis history"""
    page = request.args.get('page', 1, type=int)
    per_page = app.config.get('ITEMS_PER_PAGE', 10)
    
    if current_user.role == 'super_admin':
        # Super Admin lihat SEMUA analisis
        analyses = Analysis.query\
            .options(joinedload(Analysis.user))\
            .order_by(Analysis.created_at.desc())\
            .paginate(page=page, per_page=per_page, error_out=False)
    
    elif current_user.role == 'manager':
        # Manager lihat:
        # 1. Analisis sendiri
        # 2. Analisis dari operator yang dia buat
        
        # Get IDs dari operator yang dibuat manager ini
        operator_ids = [u.id for u in User.query.filter_by(created_by=current_user.id).all()]
        operator_ids.append(current_user.id)  # Tambah ID manager sendiri
        
        analyses = Analysis.query\
            .filter(Analysis.user_id.in_(operator_ids))\
            .options(joinedload(Analysis.user))\
            .order_by(Analysis.created_at.desc())\
            .paginate(page=page, per_page=per_page, error_out=False)
    
    else:
        # Operator/Viewer hanya lihat analisis sendiri
        analyses = Analysis.query\
            .filter_by(user_id=current_user.id)\
            .options(joinedload(Analysis.user))\
            .order_by(Analysis.created_at.desc())\
            .paginate(page=page, per_page=per_page, error_out=False)
    
    return render_template('history.html', analyses=analyses)

@app.route('/profile')
@login_required
@no_cache
def profile():
    """User profile page"""
    total_analyses = Analysis.query.filter_by(user_id=current_user.id).count()
    latest_analysis = Analysis.query.filter_by(user_id=current_user.id)\
        .order_by(Analysis.created_at.desc()).first()
    
    return render_template('profile.html',
                         total_analyses=total_analyses,
                         latest_analysis=latest_analysis)
@app.route('/admin')
@login_required
@no_cache
def admin_panel():
    """Admin panel - only accessible by super_admin"""
    if current_user.role != 'super_admin':  # ✅ UPDATE: Check role instead of string
        flash('Anda tidak memiliki akses ke halaman ini!', 'error')
        return redirect(url_for('index'))
    
    # Get statistics
    total_users = User.query.count()
    total_analyses = Analysis.query.count()
    total_pju = db.session.query(db.func.sum(Analysis.total_pju)).scalar() or 0
    
    # Get all users with their analysis count
    users = User.query.all()
    user_stats = []
    for user in users:
        analysis_count = Analysis.query.filter_by(user_id=user.id).count()
        latest_analysis = Analysis.query.filter_by(user_id=user.id)\
            .order_by(Analysis.created_at.desc()).first()
        
        user_stats.append({
            'user': user,
            'analysis_count': analysis_count,
            'latest_analysis': latest_analysis
        })
    
    # Get recent activities (last 10 analyses from all users)
    recent_activities = Analysis.query\
        .order_by(Analysis.created_at.desc())\
        .limit(10).all()
    
    return render_template('admin_panel.html',
                         total_users=total_users,
                         total_analyses=total_analyses,
                         total_pju=total_pju,
                         user_stats=user_stats,
                         recent_activities=recent_activities)

# ========== USER MANAGEMENT ROUTES (ADMIN ONLY) ==========
@app.cli.command('create-superadmin')
def create_superadmin():
    """Create initial super admin account"""
    username = input("Username: ")
    email = input("Email: ")
    password = input("Password: ")
    full_name = input("Full Name: ")
    
    # Check if user exists
    if User.query.filter_by(username=username).first():
        print("❌ Username already exists!")
        return
    
    # Create super admin
    admin = User(
        username=username,
        email=email,
        full_name=full_name,
        role='super_admin'
    )
    admin.set_password(password)
    
    db.session.add(admin)
    db.session.commit()
    
    print(f"✅ Super Admin '{username}' created successfully!")

@app.route('/admin/users')
@login_required
@no_cache
def admin_users():
    """Manage users - Admin and Manager can access"""
    # ✅ Super Admin dan Manager bisa akses
    if current_user.role not in ['super_admin', 'manager']:
        flash('Anda tidak memiliki akses ke halaman ini!', 'error')
        return redirect(url_for('index'))
    
    if current_user.role == 'super_admin':
        # Super Admin lihat SEMUA user
        users = User.query.order_by(User.created_at.desc()).all()
    else:
        # Manager hanya lihat:
        # 1. Dirinya sendiri
        # 2. Operator yang dia buat
        users = User.query.filter(
            db.or_(
                User.id == current_user.id,  # Diri sendiri
                User.created_by == current_user.id  # Yang dia buat
            )
        ).order_by(User.created_at.desc()).all()
    
    return render_template('admin_users.html', users=users)

@app.route('/admin/users/create', methods=['GET', 'POST'])
@login_required
@no_cache
def admin_create_user():
    """Create new user - Admin and Manager can create"""
    # ✅ Super Admin dan Manager bisa akses
    if current_user.role not in ['super_admin', 'manager']:
        flash('Anda tidak memiliki akses!', 'error')
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        full_name = request.form.get('full_name')
        role = request.form.get('role', 'operator')
        
        # ✅ Manager HANYA bisa buat Operator
        if current_user.role == 'manager' and role != 'operator':
            flash('Manager hanya bisa membuat user dengan role Operator!', 'error')
            return redirect(request.url)
        
        # Validation
        if not all([username, email, password]):
            flash('Semua field wajib diisi!', 'error')
            return redirect(request.url)
        
        # Check if user exists
        if User.query.filter_by(username=username).first():
            flash('Username sudah digunakan!', 'error')
            return redirect(request.url)
        
        if User.query.filter_by(email=email).first():
            flash('Email sudah terdaftar!', 'error')
            return redirect(request.url)
        
        # Create new user
        user = User(
            username=username,
            email=email,
            full_name=full_name,
            role=role,
            created_by=current_user.id  # ✅ Catat siapa yang buat user ini
        )
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        flash(f'User {username} berhasil dibuat!', 'success')
        return redirect(url_for('admin_users'))
    
    return render_template('admin_create_user.html')

@app.route('/admin/users/<int:user_id>/edit', methods=['GET', 'POST'])
@login_required
@no_cache
def admin_edit_user(user_id):
    """Edit user - Admin and Manager (limited)"""
    if current_user.role not in ['super_admin', 'manager']:
        flash('Anda tidak memiliki akses!', 'error')
        return redirect(url_for('index'))
    
    user = User.query.get_or_404(user_id)
    
    # ✅ Manager hanya bisa edit operator yang dia buat
    if current_user.role == 'manager':
        if user.created_by != current_user.id and user.id != current_user.id:
            flash('Anda tidak bisa mengedit user ini!', 'error')
            return redirect(url_for('admin_users'))
    
    if request.method == 'POST':
        user.full_name = request.form.get('full_name', user.full_name)
        user.email = request.form.get('email', user.email)
        
        # ✅ Manager tidak bisa ubah role
        if current_user.role == 'super_admin':
            user.role = request.form.get('role', user.role)
        
        user.is_active = request.form.get('is_active') == 'on'
        
        # Update password if provided
        new_password = request.form.get('new_password')
        if new_password:
            user.set_password(new_password)
        
        db.session.commit()
        
        flash(f'User {user.username} berhasil diupdate!', 'success')
        return redirect(url_for('admin_users'))
    
    return render_template('admin_edit_user.html', user=user)

@app.route('/admin/users/<int:user_id>/delete', methods=['POST'])
@login_required
@no_cache
def admin_delete_user(user_id):
    """Delete user - Admin only"""
    if current_user.role != 'super_admin':
        return jsonify({'error': 'Access denied'}), 403
    
    # Prevent deleting yourself
    if user_id == current_user.id:
        return jsonify({'error': 'Tidak bisa menghapus akun sendiri!'}), 400
    
    user = User.query.get_or_404(user_id)
    
    # Option 1: Soft delete (deactivate)
    user.is_active = False
    db.session.commit()
    
    # Option 2: Hard delete (uncomment if needed)
    # db.session.delete(user)
    # db.session.commit()
    
    return jsonify({'success': True, 'message': f'User {user.username} berhasil dihapus'})

# ========== DATA MANAGEMENT ROUTES ==========

@app.route('/data-management/<int:analysis_id>')
@login_required
@no_cache
def data_management(analysis_id):
    """View and manage PJU data"""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    # Check access
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        flash('Anda tidak memiliki akses ke data ini!', 'error')
        return redirect(url_for('history'))
    
    # Get search parameters
    search = request.args.get('search', '')
    page = request.args.get('page', 1, type=int)
    per_page = 50  # Show 50 rows per page
    
    # Query with search
    query = PJUData.query.filter_by(analysis_id=analysis_id)
    
    if search:
        search_filter = f"%{search}%"
        query = query.filter(
            db.or_(
                PJUData.kode_pju.like(search_filter),
                PJUData.alamat.like(search_filter),
                PJUData.kecamatan.like(search_filter)
            )
        )
    
    pju_data = query.order_by(PJUData.id).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    return render_template('data_management.html',
                         analysis=analysis,
                         pju_data=pju_data,
                         search=search)

@app.route('/api/pju/<int:pju_id>', methods=['GET', 'PUT', 'DELETE'])
@login_required
@no_cache
def api_pju_item(pju_id):
    """Get, update, or delete single PJU data"""
    pju = PJUData.query.get_or_404(pju_id)
    analysis = Analysis.query.get(pju.analysis_id)
    
    # Check access
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    if request.method == 'GET':
        return jsonify(pju.to_dict())
    
    elif request.method == 'PUT':
        # Update PJU data
        data = request.json
        
        try:
            pju.kode_pju = data.get('kode_pju', pju.kode_pju)
            pju.alamat = data.get('alamat', pju.alamat)
            pju.kecamatan = data.get('kecamatan', pju.kecamatan)
            pju.latitude = float(data.get('latitude', pju.latitude))
            pju.longitude = float(data.get('longitude', pju.longitude))
            pju.jenis_lampu = int(data.get('jenis_lampu', pju.jenis_lampu))
            pju.daya_watt = int(data.get('daya_watt', pju.daya_watt))
            pju.keterangan = int(data.get('keterangan', pju.keterangan))
            
            db.session.commit()
            return jsonify({'success': True, 'message': 'Data berhasil diupdate'})
        
        except Exception as e:
            db.session.rollback()
            return jsonify({'error': str(e)}), 400
    
    elif request.method == 'DELETE':
        try:
            db.session.delete(pju)
            
            # Update analysis totals
            analysis.total_pju = PJUData.query.filter_by(analysis_id=analysis.id).count()
            
            db.session.commit()
            return jsonify({'success': True, 'message': 'Data berhasil dihapus'})
        
        except Exception as e:
            db.session.rollback()
            return jsonify({'error': str(e)}), 400

@app.route('/api/pju/add/<int:analysis_id>', methods=['POST'])
@login_required
@no_cache
def api_add_pju(analysis_id):
    """Add new PJU data point"""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    # Check access
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    data = request.json
    
    try:
        new_pju = PJUData(
            analysis_id=analysis_id,
            kode_pju=data.get('kode_pju', ''),
            alamat=data.get('alamat', ''),
            kecamatan=data.get('kecamatan', ''),
            latitude=float(data['latitude']),
            longitude=float(data['longitude']),
            jenis_lampu=int(data.get('jenis_lampu', 2)),  # Default LED
            daya_watt=int(data.get('daya_watt', 60)),
            keterangan=int(data.get('keterangan', 1)),  # Default NYALA
            kepadatan=0,  # Will be recalculated
            daya_rata_rata=float(data.get('daya_watt', 60)),
            prop_pelepas_gas=0,
            prop_tidak_nyala=0,
            rasio_pencahayaan=float(data.get('daya_watt', 60)),
            predicted_need=0,
            priority_score=0
        )
        
        db.session.add(new_pju)
        
        # Update analysis totals
        analysis.total_pju += 1
        
        db.session.commit()
        
        return jsonify({
            'success': True, 
            'message': 'Data PJU baru berhasil ditambahkan',
            'pju_id': new_pju.id
        })
    
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 400
    
@app.route('/reanalyze/<int:analysis_id>', methods=['POST'])
@login_required
@no_cache
def reanalyze(analysis_id):
    analysis = Analysis.query.get_or_404(analysis_id)

    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403

    try:
        start_time = time_module.time()

        pju_data_list = PJUData.query.filter_by(analysis_id=analysis_id)\
            .order_by(PJUData.id).all()

        if not pju_data_list:
            return jsonify({'error': 'Tidak ada data PJU untuk dianalisis'}), 400

        # ── 1. LOAD DATA ──────────────────────────────────────────────
        # db_id disimpan sebagai KOLOM BIASA, index di-reset ke 0-based
        # KRITIS: index harus 0-based agar KDTree neighbor exclusion benar
        data_dict = {
            'db_id':             [p.id for p in pju_data_list],
            'latitude':          [p.latitude for p in pju_data_list],
            'longitude':         [p.longitude for p in pju_data_list],
            'JENIS LAMPU':       [p.jenis_lampu for p in pju_data_list],
            'CLASS DAYA (WATT)': [p.daya_watt for p in pju_data_list],
            'KETERANGAN':        [p.keterangan for p in pju_data_list],
            'KECAMATAN':         [p.kecamatan for p in pju_data_list],
        }

        df = pd.DataFrame(data_dict)
        df = df.reset_index(drop=True)  # index = 0, 1, 2, ... (KRITIS)

        print(f"[REANALYZE V4.1] Loaded {len(df)} rows, index: {df.index[0]}..{df.index[-1]}")

        # ── 2. SPATIAL FEATURES ───────────────────────────────────────
        coordinates = df[['latitude', 'longitude']].values
        kdtree = KDTree(coordinates)

        RADIUS_100M       = 0.0009
        GAP_THRESHOLD_30M = 0.00027
        GAP_THRESHOLD_50M = 0.00045

        def calculate_spatial_features(i, row):
            # i = posisi array (0-based), SAMA dengan upload
            distances, neighbors = kdtree.query(
                [row['latitude'], row['longitude']], k=min(50, len(df))
            )

            neighbors_100m = neighbors[distances <= RADIUS_100M]
            # exclude self: i adalah posisi array, neighbors juga posisi array → BENAR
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
                gap_category  = 3
                gap_prioritas = True
            elif nearest_distance > GAP_THRESHOLD_30M:
                gap_category  = 2
                gap_prioritas = False
            else:
                gap_category  = 1
                gap_prioritas = False

            buffer_prioritas = (row['KETERANGAN'] == 0) and (kepadatan < 2)
            hotspot_score    = min(10.0, (prop_tidak_nyala / 50.0) * 10.0)

            return (
                int(kepadatan), float(daya_rata_rata), float(prop_tidak_nyala),
                float(prop_pelepas_gas), float(prop_old_lamps), float(nearest_distance),
                int(gap_category), bool(gap_prioritas), bool(buffer_prioritas),
                float(hotspot_score), float(rasio_pencahayaan)
            )

        print(f"[REANALYZE V4.1] Calculating spatial features...")
        spatial_results = []
        # enumerate untuk dapat posisi array (i), bukan db_id
        for i, (_, row) in enumerate(df.iterrows()):
            result = calculate_spatial_features(i, row)
            if result is None:
                result = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, False, False, 0.0, 0.0)
            spatial_results.append(result)

        # ── 3. ASSIGN SPATIAL RESULTS ────────────────────────────────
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

        print(f"[REANALYZE V4.1] Spatial features done")

        # ── 4. DBSCAN CLUSTERING ──────────────────────────────────────
        print(f"[REANALYZE V4.1] Running DBSCAN...")
        clustering = DBSCAN(eps=0.0018, min_samples=3).fit(coordinates)
        df['cluster_id']    = clustering.labels_
        df['isolated_area'] = (df['cluster_id'] == -1).astype(int)
        cluster_count = len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        print(f"[REANALYZE V4.1] Clusters: {cluster_count}, Isolated: {df['isolated_area'].sum()}")

        # ── 5. KECAMATAN ANALYSIS ─────────────────────────────────────
        print(f"[REANALYZE V4.1] Analyzing kecamatan...")
        kecamatan_stats = df.groupby('KECAMATAN').agg({
            'latitude':  ['min', 'max'],
            'longitude': ['min', 'max'],
            'kepadatan': 'mean'
        }).reset_index()

        # FIX: flatten MultiIndex columns dulu, LALU rename
        # Setelah groupby+agg+reset_index, columns jadi MultiIndex:
        # [('KECAMATAN',''), ('latitude','min'), ('latitude','max'), ...]
        # Harus di-flatten dulu sebelum diberi nama baru
        kecamatan_stats.columns = [
            'kecamatan', 'lat_min', 'lat_max', 'lng_min', 'lng_max', 'avg_kepadatan'
        ]

        # FIX: rename kecamatan_counts ke lowercase SEBELUM merge
        # karena kecamatan_stats sudah pakai 'kecamatan' (lowercase)
        kecamatan_counts = df.groupby('KECAMATAN').size().reset_index(name='total_pju')
        kecamatan_counts = kecamatan_counts.rename(columns={'KECAMATAN': 'kecamatan'})
        kecamatan_stats = kecamatan_stats.merge(kecamatan_counts, on='kecamatan', how='left')

        kecamatan_stats['luas_estimasi_km2'] = (
            (kecamatan_stats['lat_max'] - kecamatan_stats['lat_min']) * 111 *
            (kecamatan_stats['lng_max'] - kecamatan_stats['lng_min']) * 111 *
            np.cos(np.radians(kecamatan_stats['lat_min']))
        )
        kecamatan_stats['luas_estimasi_km2'] = kecamatan_stats['luas_estimasi_km2'].replace(0, 0.01)
        kecamatan_stats['pju_per_km2'] = (
            kecamatan_stats['total_pju'] / kecamatan_stats['luas_estimasi_km2']
        )

        median_density = kecamatan_stats['pju_per_km2'].median()
        kecamatan_stats['underserved'] = (
            (kecamatan_stats['pju_per_km2'] < 10) |
            (kecamatan_stats['pju_per_km2'] < median_density * 0.5)
        )
        underserved_kec = kecamatan_stats[kecamatan_stats['underserved']]['kecamatan'].tolist()
        df['underserved_area'] = df['KECAMATAN'].isin(underserved_kec).astype(int)
        print(f"[REANALYZE V4.1] Underserved: {len(underserved_kec)} dari {len(kecamatan_stats)}")

        # ── 6. DOMAIN FEATURES ────────────────────────────────────────
        df['is_mati']     = (df['KETERANGAN'] == 0).astype(int)
        df['is_old_lamp'] = ((df['JENIS LAMPU'] == 1) | (df['JENIS LAMPU'] == 3)).astype(int)
        df['is_low_power'] = (
            ((df['JENIS LAMPU'] == 2) & (df['CLASS DAYA (WATT)'] < 50)) |
            ((df['JENIS LAMPU'] == 1) & (df['CLASS DAYA (WATT)'] < 60)) |
            ((df['JENIS LAMPU'] == 4) & (df['CLASS DAYA (WATT)'] < 40)) |
            ((df['JENIS LAMPU'] == 3) & (df['CLASS DAYA (WATT)'] < 80))
        ).astype(int)

        df['perlu_perbaikan']        = df['is_mati']
        df['perlu_upgrade']          = df['is_old_lamp']
        df['perlu_peningkatan_daya'] = df['is_low_power']

        # ── 7. EXPERT LABELING ────────────────────────────────────────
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

        print(f"[REANALYZE V4.1] Spatial Risk: {df['spatial_risk'].min():.1f}~{df['spatial_risk'].max():.1f} (mean={df['spatial_risk'].mean():.1f})")
        print(f"[REANALYZE V4.1] Total Risk:   {df['total_risk'].min():.1f}~{df['total_risk'].max():.1f} (mean={df['total_risk'].mean():.1f})")

        threshold_high_raw   = df['total_risk'].quantile(EXPERT_LABELING_QUANTILE_HIGH)
        threshold_medium_raw = df['total_risk'].quantile(EXPERT_LABELING_QUANTILE_MEDIUM)
        threshold_high   = round(threshold_high_raw   * 2) / 2
        threshold_medium = round(threshold_medium_raw * 2) / 2
        spatial_threshold = EXPERT_LABELING_SPATIAL_THRESHOLD

        print(f"[REANALYZE V4.1] Thresholds: High={threshold_high:.1f}, Med={threshold_medium:.1f}, Spatial={spatial_threshold:.1f}")

        df['expert_label'] = (
            (df['total_risk'] >= threshold_high) |
            ((df['total_risk'] >= threshold_medium) & (df['spatial_risk'] >= spatial_threshold))
        ).astype(int)

        if df['expert_label'].nunique() < 2:
            threshold_fallback = df['total_risk'].quantile(0.80)
            df['expert_label'] = (df['total_risk'] >= threshold_fallback).astype(int)
            print(f"[REANALYZE V4.1] WARNING: Single class, adjusted to {threshold_fallback:.1f}")

        expert_pos = df['expert_label'].sum()
        print(f"[REANALYZE V4.1] Expert labels: {expert_pos} positive ({expert_pos/len(df)*100:.1f}%)")

        # ── 8. PRIORITY SCORE ────────────────────────────────────────
        df['priority_score'] = 0.0
        df.loc[df['gap_category']     == 3, 'priority_score'] += 8.0
        df.loc[df['kepadatan']         < 2,  'priority_score'] += 6.0
        df.loc[df['isolated_area']    == 1,  'priority_score'] += 7.0
        df.loc[df['underserved_area'] == 1,  'priority_score'] += 5.0
        df.loc[df['gap_category']     == 2,  'priority_score'] += 4.0
        df.loc[df['is_mati']          == 1,  'priority_score'] += 3.0
        df.loc[df['is_old_lamp']      == 1,  'priority_score'] += 2.0
        df.loc[df['is_low_power']     == 1,  'priority_score'] += 1.5
        df.loc[df['hotspot_score']    >= 7,  'priority_score'] += 2.0
        df.loc[df['buffer_prioritas'] == True, 'priority_score'] += 3.0

        max_score = df['priority_score'].max()
        if max_score > 10:
            df['priority_score'] = (df['priority_score'] / max_score * 10).round(1)
        else:
            df['priority_score'] = df['priority_score'].clip(0, 10).round(1)

        # ── 9. DECISION TREE ─────────────────────────────────────────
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

        print(f"[REANALYZE V4.1] Training: {len(X)} samples, {y.sum()} positive ({y.mean()*100:.1f}%)")

        if len(df) >= 10 and y.nunique() > 1:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            print(f"[REANALYZE V4.1] Train: {len(X_train)}, Test: {len(X_test)}")

            model = DecisionTreeClassifier(
                max_depth=8,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight='balanced',
                random_state=42
            )
            model.fit(X_train, y_train)

            y_pred_test = model.predict(X_test)
            accuracy = float(accuracy_score(y_test, y_pred_test))
            print(f"[REANALYZE V4.1] Test Accuracy: {accuracy:.4f}")

            df['predicted_need'] = model.predict(X)
        else:
            accuracy = 1.0
            df['predicted_need'] = df['expert_label']
            model = None

        pred_count = df['predicted_need'].sum()
        print(f"[REANALYZE V4.1] Predictions: {pred_count} positive ({pred_count/len(df)*100:.1f}%)")

        # ── 10. UPDATE DATABASE ───────────────────────────────────────
        print(f"[REANALYZE V4.1] Updating database...")

        # Mapping db_id → posisi array untuk update yang aman
        db_id_to_idx = {int(row['db_id']): idx for idx, row in df.iterrows()}

        for pju in pju_data_list:
            if pju.id not in db_id_to_idx:
                continue
            idx = db_id_to_idx[pju.id]
            row = df.iloc[idx]

            pju.kepadatan              = int(row['kepadatan'])
            pju.daya_rata_rata         = float(row['daya_rata_rata'])
            pju.prop_pelepas_gas       = float(row['prop_pelepas_gas'])
            pju.prop_tidak_nyala       = float(row['prop_tidak_nyala'])
            pju.rasio_pencahayaan      = float(row['rasio_pencahayaan'])
            pju.predicted_need         = int(row['predicted_need'])
            pju.priority_score         = int(row['priority_score'])
            pju.gap_prioritas          = bool(row['gap_prioritas'])
            pju.buffer_prioritas       = bool(row['buffer_prioritas'])
            pju.hotspot_score          = float(row['hotspot_score'])
            pju.perlu_perbaikan        = bool(row['perlu_perbaikan'])
            pju.perlu_upgrade          = bool(row['perlu_upgrade'])
            pju.perlu_peningkatan_daya = bool(row['perlu_peningkatan_daya'])
            pju.isolated_area          = bool(row['isolated_area'])
            pju.underserved_area       = bool(row['underserved_area'])
            pju.cluster_id             = int(row['cluster_id'])

        # Update analysis stats
        analysis.total_pju     = len(df)
        analysis.accuracy      = accuracy
        analysis.total_need    = int(df['predicted_need'].sum())
        analysis.total_no_need = int((df['predicted_need'] == 0).sum())
        analysis.priority_high   = int((df['priority_score'] >= 8).sum())
        analysis.priority_medium = int(((df['priority_score'] >= 5) & (df['priority_score'] < 8)).sum())
        analysis.priority_low    = int((df['priority_score'] < 5).sum())

        # Update priority areas
        PriorityArea.query.filter_by(analysis_id=analysis_id).delete()
        priority_df = df[
            (df['predicted_need'] == 1) &
            (df['priority_score'] >= 7)
        ].sort_values(by='priority_score', ascending=False)

        for rank, (idx, row) in enumerate(priority_df.iterrows(), 1):
            pju_obj = PJUData.query.get(int(row['db_id']))
            if pju_obj:
                db.session.add(PriorityArea(
                    analysis_id=analysis_id,
                    rank=rank,
                    latitude=pju_obj.latitude,
                    longitude=pju_obj.longitude,
                    alamat=pju_obj.alamat,
                    kode_pju=pju_obj.kode_pju,
                    priority_score=int(row['priority_score']),
                    kepadatan=int(row['kepadatan']),
                    prop_tidak_nyala=float(row['prop_tidak_nyala'])
                ))

        # Update feature importance
        FeatureImportance.query.filter_by(analysis_id=analysis_id).delete()
        if model is not None:
            fi_df = pd.DataFrame({
                'feature': available_features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)

            for rank, (_, fi_row) in enumerate(fi_df.iterrows(), 1):
                db.session.add(FeatureImportance(
                    analysis_id=analysis_id,
                    feature_name=fi_row['feature'],
                    importance_score=float(fi_row['importance']),
                    rank=rank
                ))

        # Update kecamatan stats
        KecamatanStats.query.filter_by(analysis_id=analysis_id).delete()
        for _, kec_row in kecamatan_stats.iterrows():
            # Filter df pakai kolom 'KECAMATAN' (uppercase) di df,
            # cocokkan dengan nilai 'kecamatan' (lowercase column name) di kecamatan_stats
            kec_data = df[df['KECAMATAN'] == kec_row['kecamatan']]
            db.session.add(KecamatanStats(
                analysis_id=analysis_id,
                kecamatan=kec_row['kecamatan'],
                total_pju=int(kec_row['total_pju']),
                avg_kepadatan=float(kec_row['avg_kepadatan']),
                need_tambah=int(kec_data['predicted_need'].sum()),
                need_perbaikan=int(kec_data['perlu_perbaikan'].sum()),
                need_upgrade=int(kec_data['perlu_upgrade'].sum()),
                luas_estimasi_km2=float(kec_row['luas_estimasi_km2']),
                pju_per_km2=float(kec_row['pju_per_km2']),
                is_underserved=bool(kec_row['underserved']),
                lat_min=float(kec_row['lat_min']),
                lat_max=float(kec_row['lat_max']),
                lng_min=float(kec_row['lng_min']),
                lng_max=float(kec_row['lng_max'])
            ))

        # Update processing time
        processing_time = time_module.time() - start_time
        analysis.processing_time = processing_time

        # Commit dengan retry
        import time
        max_retries = 5
        for attempt in range(max_retries):
            try:
                db.session.commit()
                print(f"[REANALYZE V4.1] ✅ Committed - Analysis ID: {analysis_id}")
                break
            except Exception as e:
                if 'locked' in str(e).lower() and attempt < max_retries - 1:
                    print(f"[REANALYZE V4.1] ⚠️ DB locked, retrying ({attempt+1}/{max_retries})...")
                    time.sleep(2)
                    db.session.rollback()
                else:
                    db.session.rollback()
                    raise e

        return jsonify({
            'success': True,
            'message': f'Analisis berhasil diperbarui dalam {processing_time:.2f} detik!',
            'stats': {
                'total_pju':       analysis.total_pju,
                'accuracy':        f"{accuracy * 100:.1f}%",
                'total_need':      analysis.total_need,
                'total_no_need':   analysis.total_no_need,
                'priority_high':   analysis.priority_high,
                'priority_medium': analysis.priority_medium,
                'priority_low':    analysis.priority_low
            }
        })

    except Exception as e:
        db.session.rollback()
        print(f"[REANALYZE ERROR] {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error saat analisis ulang: {str(e)}'}), 500

# ========== API ROUTES ==========

@app.route('/api/analysis/<int:analysis_id>')
@login_required
@no_cache
def api_analysis(analysis_id):
    """Get analysis data as JSON"""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    return jsonify(analysis.to_dict())

@app.route('/api/pju-data/<int:analysis_id>')
@login_required
@no_cache
def api_pju_data(analysis_id):
    """Get PJU data as GeoJSON"""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    pju_data = PJUData.query.filter_by(analysis_id=analysis_id).all()
    
    return jsonify([p.to_dict() for p in pju_data])

@app.route('/api/feature-importance/<int:analysis_id>')
@login_required
@no_cache
def api_feature_importance(analysis_id):
    """Get feature importance data"""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    features = FeatureImportance.query.filter_by(analysis_id=analysis_id)\
        .order_by(FeatureImportance.rank).all()
    
    return jsonify({
        'total_features': len(features),
        'features': [f.to_dict() for f in features],
        'optimization_note': analysis.optimization
    })

@app.route('/api/delete/<int:analysis_id>', methods=['POST'])
@login_required
@no_cache
def api_delete_analysis(analysis_id):
    """Delete analysis"""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    db.session.delete(analysis)
    db.session.commit()
    
    flash('Analisis berhasil dihapus', 'success')
    return jsonify({'success': True})

@app.route('/download-excel/<int:analysis_id>')
@login_required
@no_cache
def download_excel(analysis_id):
    """Download analysis results as Excel file"""
    from io import BytesIO
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    
    analysis = Analysis.query.get_or_404(analysis_id)
    
    # Check access
    if analysis.user_id != current_user.id and current_user.role != 'admin':
        flash('Anda tidak memiliki akses ke analisis ini!', 'error')
        return redirect(url_for('history'))
    
    # Get data
    pju_data = PJUData.query.filter_by(analysis_id=analysis_id).all()
    priority_areas = PriorityArea.query.filter_by(analysis_id=analysis_id)\
        .order_by(PriorityArea.rank).all()
    
    # Create workbook
    wb = openpyxl.Workbook()
    
    # === SHEET 1: RINGKASAN ===
    ws1 = wb.active
    ws1.title = "Ringkasan"
    
    # Styling
    header_fill = PatternFill(start_color="00BCD4", end_color="00BCD4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=12)
    title_font = Font(bold=True, size=14)
    
    # Title
    ws1['A1'] = "LAPORAN ANALISIS REKOMENDASI PJU"
    ws1['A1'].font = Font(bold=True, size=16)
    ws1.merge_cells('A1:D1')
    ws1['A1'].alignment = Alignment(horizontal='center')
    
    # Info Analisis
    row = 3
    ws1[f'A{row}'] = "INFORMASI ANALISIS"
    ws1[f'A{row}'].font = title_font
    ws1.merge_cells(f'A{row}:D{row}')
    
    row += 1
    info_data = [
        ['Nama File:', analysis.original_filename],
        ['Tanggal Analisis:', local_datetime_filter(analysis.created_at)],  # ✅ FIX INI
        ['Dianalisis oleh:', analysis.user.username],
        ['Algoritma:', analysis.algorithm],
        ['Jumlah Fitur:', str(analysis.features_used)],
        ['Waktu Proses:', f"{analysis.processing_time:.2f} detik"],
    ]
    
    for label, value in info_data:
        ws1[f'A{row}'] = label
        ws1[f'A{row}'].font = Font(bold=True)
        ws1[f'B{row}'] = value
        row += 1
    
    # Hasil Analisis
    row += 1
    ws1[f'A{row}'] = "HASIL ANALISIS"
    ws1[f'A{row}'].font = title_font
    ws1.merge_cells(f'A{row}:D{row}')
    
    row += 1
    result_data = [
        ['Total PJU:', analysis.total_pju],
        ['Akurasi Model:', f"{analysis.accuracy * 100:.1f}%"],
        ['Perlu Penambahan:', analysis.total_need],
        ['Tidak Perlu:', analysis.total_no_need],
    ]
    
    for label, value in result_data:
        ws1[f'A{row}'] = label
        ws1[f'A{row}'].font = Font(bold=True)
        ws1[f'B{row}'] = value
        row += 1
    
    # Distribusi Prioritas
    row += 1
    ws1[f'A{row}'] = "DISTRIBUSI PRIORITAS"
    ws1[f'A{row}'].font = title_font
    ws1.merge_cells(f'A{row}:D{row}')
    
    row += 1
    priority_data = [
        ['Prioritas Tinggi:', analysis.priority_high],
        ['Prioritas Sedang:', analysis.priority_medium],
        ['Prioritas Rendah:', analysis.priority_low],
    ]
    
    for label, value in priority_data:
        ws1[f'A{row}'] = label
        ws1[f'A{row}'].font = Font(bold=True)
        ws1[f'B{row}'] = value
        row += 1
    
    # Adjust column width
    ws1.column_dimensions['A'].width = 25
    ws1.column_dimensions['B'].width = 40
    
    # === SHEET 2: DATA LENGKAP ===
    ws2 = wb.create_sheet("Data Lengkap")
    
    # Headers
    headers = [
        'No', 'Kode PJU', 'Alamat', 'Kecamatan', 'Latitude', 'Longitude',
        'Jenis Lampu', 'Daya (W)', 'Status', 'Kepadatan',
        'Daya Rata-rata', 'Prop. Mati (%)', 'Rasio Pencahayaan',
        'Priority Score', 'Prediksi'
    ]
    
    for col, header in enumerate(headers, 1):
        cell = ws2.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')
    
    # Data
    jenis_lampu_map = {0: 'UNKNOWN', 1: 'MERKURI', 2: 'LED', 3: 'PIJAR', 4: 'SPIRAL'}
    
    for idx, pju in enumerate(pju_data, 2):
        ws2.cell(row=idx, column=1, value=pju.no)
        ws2.cell(row=idx, column=2, value=pju.kode_pju)
        ws2.cell(row=idx, column=3, value=pju.alamat)
        ws2.cell(row=idx, column=4, value=pju.kecamatan)
        ws2.cell(row=idx, column=5, value=pju.latitude)
        ws2.cell(row=idx, column=6, value=pju.longitude)
        ws2.cell(row=idx, column=7, value=jenis_lampu_map.get(pju.jenis_lampu, 'UNKNOWN'))
        ws2.cell(row=idx, column=8, value=pju.daya_watt)
        ws2.cell(row=idx, column=9, value='NYALA' if pju.keterangan == 1 else 'TIDAK NYALA')
        ws2.cell(row=idx, column=10, value=pju.kepadatan)
        ws2.cell(row=idx, column=11, value=round(pju.daya_rata_rata, 1))
        ws2.cell(row=idx, column=12, value=round(pju.prop_tidak_nyala, 1))
        ws2.cell(row=idx, column=13, value=round(pju.rasio_pencahayaan, 1))
        ws2.cell(row=idx, column=14, value=pju.priority_score)
        ws2.cell(row=idx, column=15, value='PERLU' if pju.predicted_need == 1 else 'TIDAK PERLU')
        
        # Color code prediction
        pred_cell = ws2.cell(row=idx, column=15)
        if pju.predicted_need == 1:
            pred_cell.fill = PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid")
        else:
            pred_cell.fill = PatternFill(start_color="CCFFCC", end_color="CCFFCC", fill_type="solid")
    
    # Adjust column widths
    for col in range(1, 16):
        ws2.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 15
    ws2.column_dimensions['C'].width = 30  # Alamat
    
    # === SHEET 3: AREA PRIORITAS ===
    ws3 = wb.create_sheet("Area Prioritas")
    
    # Headers
    headers3 = [
        'Rank', 'Kode PJU', 'Alamat', 'Kecamatan', 'Latitude', 'Longitude',
        'Priority Score', 'Kepadatan', 'Lampu Mati (%)'
    ]
    
    for col, header in enumerate(headers3, 1):
        cell = ws3.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')
    
    # Data
    for idx, area in enumerate(priority_areas, 2):
        ws3.cell(row=idx, column=1, value=area.rank)
        ws3.cell(row=idx, column=2, value=area.kode_pju)
        ws3.cell(row=idx, column=3, value=area.alamat)
        ws3.cell(row=idx, column=4, value=area.kecamatan if hasattr(area, 'kecamatan') else '-')
        ws3.cell(row=idx, column=5, value=area.latitude)
        ws3.cell(row=idx, column=6, value=area.longitude)
        ws3.cell(row=idx, column=7, value=area.priority_score)
        ws3.cell(row=idx, column=8, value=area.kepadatan)
        ws3.cell(row=idx, column=9, value=round(area.prop_tidak_nyala, 1))
        
        # Highlight top 3
        if area.rank <= 3:
            for col in range(1, 10):
                ws3.cell(row=idx, column=col).fill = PatternFill(
                    start_color="FFE6E6", end_color="FFE6E6", fill_type="solid"
                )
    
    # Adjust column widths
    for col in range(1, 10):
        ws3.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 15
    ws3.column_dimensions['C'].width = 30  # Alamat
    
    # Save to BytesIO
    excel_file = BytesIO()
    wb.save(excel_file)
    excel_file.seek(0)
    
    # Generate filename dengan timezone lokal
    filename = f"Analisis_PJU_{local_date_filter(analysis.created_at).replace(' ', '_')}.xlsx"  # ✅ FIX INI JUGA
    
    return send_file(
        excel_file,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=filename
    )

@app.route('/download-template')
def download_template():
    """Download template Excel untuk upload dataset PJU"""
    from io import BytesIO
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    
    # Create workbook
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Template Dataset PJU"
    
    # Styling
    header_fill = PatternFill(start_color="00BCD4", end_color="00BCD4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    
    # Headers (sesuai format yang dibutuhkan sistem)
    headers = [
        'NO',
        'KODE PJU',
        'ALAMAT/DESA',
        'KECAMATAN',
        'TANGGAL',
        'TITIK KOORDINAT',
        'JENIS LAMPU',
        'KATEGORI LAMPU',
        'DAYA (WATT)',
        'CLASS DAYA (WATT)',
        'PERHITUNGAN DAYA (WATT)',
        'PERHITUNGAN KWH',
        'KETERANGAN',
        'JENIS SAMBUNGAN PJU'
    ]
    
    # Write headers
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center')
    
    # Add example data (3 rows)
    example_data = [
        [1, 'TDO01-0001', 'REREWOKAN', 'TONDANO BARAT', '2023-03-06', '1.304357 124.909374', 
         'MERKURI', 'PELEPAS GAS', 50, 50, 100, 37.5, 'NYALA', 'ABONEMEN'],
        [2, 'TDO01-0002', 'REREWOKAN', 'TONDANO BARAT', '2023-03-06', '1.305245 124.909686', 
         'LED', 'PELEPAS GAS', 60, 60, 120, 45, 'NYALA', 'ABONEMEN'],
        [3, 'TDO01-0003', 'REREWOKAN', 'TONDANO BARAT', '2023-03-06', '1.307192 124.910219', 
         'PIJAR', 'NON PELEPAS GAS', 30, 50, 50, 18.75, 'TIDAK NYALA', 'METERISASI'],
    ]
    
    for row_idx, row_data in enumerate(example_data, 2):
        for col_idx, value in enumerate(row_data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.alignment = Alignment(horizontal='left', vertical='center')
    
    # Add instructions sheet
    ws2 = wb.create_sheet("Petunjuk Pengisian")
    ws2['A1'] = "PETUNJUK PENGISIAN TEMPLATE DATASET PJU"
    ws2['A1'].font = Font(bold=True, size=14, color="00BCD4")
    ws2.merge_cells('A1:D1')
    
    instructions = [
        "",
        "Kolom Wajib Diisi:",
        "1. NO - Nomor urut data",
        "2. KODE PJU - Kode unik PJU (contoh: TDO01-0001)",
        "3. ALAMAT/DESA - Alamat lokasi PJU",
        "4. KECAMATAN - Nama kecamatan",
        "5. TITIK KOORDINAT - Format: latitude longitude (pisahkan dengan spasi atau koma)",
        "   Contoh: 1.304357 124.909374 atau 1.304357,124.909374",
        "6. JENIS LAMPU - Pilihan: MERKURI, LED, PIJAR, SPIRAL",
        "7. CLASS DAYA (WATT) - Daya lampu dalam watt (angka bulat)",
        "8. KETERANGAN - Pilihan: NYALA atau TIDAK NYALA",
        "",
        "Kolom Opsional:",
        "- KATEGORI LAMPU: PELEPAS GAS atau NON PELEPAS GAS",
        "- JENIS SAMBUNGAN PJU: ABONEMEN atau METERISASI",
        "- DAYA (WATT), PERHITUNGAN DAYA (WATT), PERHITUNGAN KWH",
        "",
        "Catatan:",
        "✅ Sheet 'Template Dataset PJU' sudah berisi 3 contoh data",
        "✅ Anda bisa menghapus contoh data dan mengisi data Anda sendiri",
        "✅ Pastikan format koordinat benar (latitude longitude)",
        "✅ Minimal upload 10 data untuk analisis yang akurat",
        "✅ Maksimal ukuran file: 200MB",
        "",
        "Format File:",
        "- Ekstensi: .xlsx, .xls, atau .csv",
        "- Encoding (untuk CSV): UTF-8",
        "",
        "Contoh Koordinat:",
        "- Manado: 1.4748 124.8421",
        "- Tondano: 1.3048 124.9093",
    ]
    
    for idx, instruction in enumerate(instructions, 3):
        ws2[f'A{idx}'] = instruction
        if instruction.startswith(("Kolom", "Catatan:", "Format")):
            ws2[f'A{idx}'].font = Font(bold=True, size=11)
        if instruction.startswith("✅"):
            ws2[f'A{idx}'].font = Font(color="27ae60")
    
    # Adjust column widths
    ws.column_dimensions['A'].width = 8
    ws.column_dimensions['B'].width = 15
    ws.column_dimensions['C'].width = 20
    ws.column_dimensions['D'].width = 18
    ws.column_dimensions['E'].width = 12
    ws.column_dimensions['F'].width = 22
    ws.column_dimensions['G'].width = 15
    ws.column_dimensions['H'].width = 18
    ws.column_dimensions['I'].width = 12
    ws.column_dimensions['J'].width = 18
    ws.column_dimensions['K'].width = 22
    ws.column_dimensions['L'].width = 18
    ws.column_dimensions['M'].width = 15
    ws.column_dimensions['N'].width = 22
    
    ws2.column_dimensions['A'].width = 80
    
    # Save to BytesIO
    excel_file = BytesIO()
    wb.save(excel_file)
    excel_file.seek(0)
    
    filename = "Template_Dataset_PJU.xlsx"
    
    return send_file(
        excel_file,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=filename
    )

# ========== DECISION EXPLAINER API ==========

@app.route('/api/explain/<int:analysis_id>/<kode_pju>')
@login_required
def explain_pju_decision(analysis_id, kode_pju):
    """
    API endpoint untuk mendapatkan penjelasan keputusan ML untuk satu titik PJU
    
    Returns JSON dengan:
    - rules_met: List kondisi/rule yang terpenuhi
    - feature_values: Nilai aktual vs threshold
    - feature_contributions: Kontribusi tiap fitur
    - confidence: Probability prediksi
    - recommendation: Text rekomendasi
    """
    try:
        # Get analysis
        analysis = Analysis.query.get_or_404(analysis_id)
        
        # Security check
        if analysis.user_id != current_user.id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        # Get PJU data
        pju = PJUData.query.filter_by(
            analysis_id=analysis_id,
            kode_pju=kode_pju
        ).first()
        
        if not pju:
            return jsonify({'error': 'PJU not found'}), 404
        
        # Get feature importance for this analysis
        feature_importances = FeatureImportance.query.filter_by(
            analysis_id=analysis_id
        ).order_by(FeatureImportance.importance_score.desc()).all()
        
        # Build explanation
        explanation = build_decision_explanation(pju, feature_importances, analysis)
        
        return jsonify({
            'success': True,
            'kode_pju': kode_pju,
            'prediction': 'PERLU TAMBAHAN' if pju.predicted_need == 1 else 'TIDAK PERLU',
            'priority_score': float(pju.priority_score),
            'explanation': explanation
        })
        
    except Exception as e:
        print(f"[ERROR] explain_pju_decision: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

def build_decision_explanation(pju, feature_importances, analysis):
    """
    Build detailed explanation untuk keputusan ML
    
    Args:
        pju: PJUData object
        feature_importances: List of FeatureImportance objects  
        analysis: Analysis object
    
    Returns:
        dict dengan rules_met, feature_values, contributions, recommendation
    """
    
    # ========== DEFINE THRESHOLDS ==========
    # Threshold yang digunakan dalam expert labeling dan ML
    THRESHOLDS = {
        'kepadatan_low': 2,
        'kepadatan_very_low': 1,
        'distance_far': 50,           # meter
        'hotspot_high': 7,
        'hotspot_medium': 4,
        'prop_mati_high': 50,
        'prop_mati_medium': 20,
        'rasio_low': 30,
    }
    
    # ========== EXTRACT RULES MET ==========
    rules_met = []
    
    # 1. KEPADATAN
    if pju.kepadatan == 0:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Kepadatan Sangat Rendah',
            'description': f'Tidak ada PJU lain dalam radius 100m',
            'current_value': f'{pju.kepadatan} PJU',
            'threshold': f'≥ {THRESHOLDS["kepadatan_very_low"]} PJU',
            'severity': 'critical',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('kepadatan', feature_importances)
        })
    elif pju.kepadatan < THRESHOLDS['kepadatan_low']:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Kepadatan Rendah',
            'description': f'Hanya {pju.kepadatan} PJU dalam radius 100m',
            'current_value': f'{pju.kepadatan} PJU',
            'threshold': f'≥ {THRESHOLDS["kepadatan_low"]} PJU',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('kepadatan', feature_importances)
        })
    
    # 2. AREA TERISOLASI
    if pju.isolated_area:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Area Terisolasi',
            'description': 'Tidak termasuk dalam cluster PJU manapun',
            'current_value': 'Terisolasi',
            'threshold': 'Bagian dari cluster',
            'severity': 'critical',
            'impact': 'Sangat Tinggi',
            'contribution_pct': get_feature_contribution('isolated_area', feature_importances)
        })
    
    # 3. KECAMATAN UNDERSERVED
    if pju.underserved_area:
        rules_met.append({
            'category': 'Regional',
            'rule': 'Kecamatan Underserved',
            'description': 'Kecamatan ini memiliki kepadatan PJU di bawah rata-rata',
            'current_value': 'Underserved',
            'threshold': 'Kepadatan normal',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('underserved_area', feature_importances)
        })
    
    # 4. GAP PRIORITAS
    if pju.gap_prioritas:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Gap Priority',
            'description': 'Teridentifikasi sebagai gap prioritas untuk penambahan',
            'current_value': 'Ya',
            'threshold': 'Tidak',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('gap_prioritas', feature_importances)
        })
    
    # 5. HOTSPOT SCORE
    if pju.hotspot_score >= THRESHOLDS['hotspot_high']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Hotspot Score Tinggi',
            'description': f'Area dengan banyak lampu mati ({pju.hotspot_score:.1f}/10)',
            'current_value': f'{pju.hotspot_score:.1f}/10',
            'threshold': f'< {THRESHOLDS["hotspot_high"]}/10',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('hotspot_score', feature_importances)
        })
    elif pju.hotspot_score >= THRESHOLDS['hotspot_medium']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Hotspot Score Sedang',
            'description': f'Area dengan cukup banyak lampu mati ({pju.hotspot_score:.1f}/10)',
            'current_value': f'{pju.hotspot_score:.1f}/10',
            'threshold': f'< {THRESHOLDS["hotspot_medium"]}/10',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('hotspot_score', feature_importances)
        })
    
    # 6. PROPORSI TIDAK NYALA
    if pju.prop_tidak_nyala >= THRESHOLDS['prop_mati_high']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Proporsi Lampu Mati Tinggi',
            'description': f'{pju.prop_tidak_nyala:.1f}% lampu mati dalam radius 100m',
            'current_value': f'{pju.prop_tidak_nyala:.1f}%',
            'threshold': f'< {THRESHOLDS["prop_mati_high"]}%',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('prop_tidak_nyala', feature_importances)
        })
    elif pju.prop_tidak_nyala >= THRESHOLDS['prop_mati_medium']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Proporsi Lampu Mati Sedang',
            'description': f'{pju.prop_tidak_nyala:.1f}% lampu mati dalam radius 100m',
            'current_value': f'{pju.prop_tidak_nyala:.1f}%',
            'threshold': f'< {THRESHOLDS["prop_mati_medium"]}%',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('prop_tidak_nyala', feature_importances)
        })
    
    # 7. BUFFER PRIORITAS
    if pju.buffer_prioritas:
        rules_met.append({
            'category': 'Critical',
            'rule': 'Buffer Critical',
            'description': 'Lampu mati DAN kepadatan sangat rendah',
            'current_value': 'Ya',
            'threshold': 'Tidak',
            'severity': 'critical',
            'impact': 'Sangat Tinggi',
            'contribution_pct': get_feature_contribution('buffer_prioritas', feature_importances)
        })
    
    # 8. RASIO PENCAHAYAAN
    if pju.rasio_pencahayaan < THRESHOLDS['rasio_low']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Rasio Pencahayaan Rendah',
            'description': f'Total daya area rendah ({pju.rasio_pencahayaan:.1f})',
            'current_value': f'{pju.rasio_pencahayaan:.1f}',
            'threshold': f'≥ {THRESHOLDS["rasio_low"]}',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('rasio_pencahayaan', feature_importances)
        })
    
    # 9. LAMPU PERLU PERBAIKAN (Mati)
    if pju.perlu_perbaikan:
        rules_met.append({
            'category': 'Maintenance',
            'rule': 'Lampu Tidak Menyala',
            'description': 'Lampu PJU ini dalam kondisi mati',
            'current_value': 'Mati',
            'threshold': 'Nyala',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('is_mati', feature_importances)
        })
    
    # 10. LAMPU PERLU UPGRADE (Tua)
    if pju.perlu_upgrade:
        rules_met.append({
            'category': 'Maintenance',
            'rule': 'Lampu Teknologi Lama',
            'description': 'Menggunakan lampu merkuri atau pijar yang perlu upgrade',
            'current_value': 'Lampu Tua',
            'threshold': 'LED/Modern',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('is_old_lamp', feature_importances)
        })
    
    # Sort rules by severity and contribution
    severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
    rules_met.sort(key=lambda x: (severity_order.get(x['severity'], 99), -x['contribution_pct']))
    
    # ========== GET TOP FEATURES ==========
    top_features = []
    for fi in feature_importances[:5]:  # Top 5
        feature_value = get_pju_feature_value(pju, fi.feature_name)
        top_features.append({
            'name': fi.feature_name,
            'name_display': format_feature_name(fi.feature_name),
            'value': feature_value,
            'importance': float(fi.importance_score),
            'importance_pct': float(fi.importance_score * 100)
        })
    
    # ========== GENERATE RECOMMENDATION ==========
    recommendation = generate_recommendation(pju, rules_met, analysis)
    
    # ========== CALCULATE CONFIDENCE ==========
    # Simple confidence based on number of critical/high rules
    critical_count = sum(1 for r in rules_met if r['severity'] == 'critical')
    high_count = sum(1 for r in rules_met if r['severity'] == 'high')
    
    if pju.predicted_need == 1:
        confidence = min(95, 60 + critical_count * 15 + high_count * 8)
    else:
        confidence = min(95, 60 + (5 - len(rules_met)) * 7)
    
    return {
        'rules_met': rules_met,
        'rules_count': len(rules_met),
        'top_features': top_features,
        'recommendation': recommendation,
        'confidence': round(confidence, 1),
        'thresholds': THRESHOLDS
    }
    """
    Build detailed explanation untuk keputusan ML
    
    Args:
        pju: PJUData object
        feature_importances: List of FeatureImportance objects  
        analysis: Analysis object
    
    Returns:
        dict dengan rules_met, feature_values, contributions, recommendation
    """
    
    # ========== DEFINE THRESHOLDS ==========
    # Threshold yang digunakan dalam expert labeling dan ML
    THRESHOLDS = {
        'kepadatan_low': 2,
        'kepadatan_very_low': 1,
        'gap_large': 3,
        'gap_medium': 2,
        'distance_far': 50,  # meter (dikonversi dari km)
        'hotspot_high': 7,
        'hotspot_medium': 4,
        'prop_mati_high': 50,
        'prop_mati_medium': 20,
        'rasio_low': 30,
    }
    
    # ========== EXTRACT RULES MET ==========
    rules_met = []
    
    # 1. KEPADATAN
    if pju.kepadatan == 0:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Kepadatan Sangat Rendah',
            'description': f'Tidak ada PJU lain dalam radius 100m',
            'current_value': f'{pju.kepadatan} PJU',
            'threshold': f'≥ {THRESHOLDS["kepadatan_very_low"]} PJU',
            'severity': 'critical',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('kepadatan', feature_importances)
        })
    elif pju.kepadatan < THRESHOLDS['kepadatan_low']:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Kepadatan Rendah',
            'description': f'Hanya {pju.kepadatan} PJU dalam radius 100m',
            'current_value': f'{pju.kepadatan} PJU',
            'threshold': f'≥ {THRESHOLDS["kepadatan_low"]} PJU',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('kepadatan', feature_importances)
        })
    
    # 2. GAP CATEGORY
    if pju.gap_category == THRESHOLDS['gap_large']:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Gap Pencahayaan Besar',
            'description': 'Jarak antar PJU terlalu jauh, area gelap signifikan',
            'current_value': 'Gap Kategori 3',
            'threshold': 'Gap ≤ Kategori 1',
            'severity': 'critical',
            'impact': 'Sangat Tinggi',
            'contribution_pct': get_feature_contribution('gap_category', feature_importances)
        })
    elif pju.gap_category == THRESHOLDS['gap_medium']:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Gap Pencahayaan Sedang',
            'description': 'Jarak antar PJU cukup jauh',
            'current_value': 'Gap Kategori 2',
            'threshold': 'Gap ≤ Kategori 1',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('gap_category', feature_importances)
        })
    
    # 3. JARAK TETANGGA TERDEKAT
    distance_m = pju.nearest_distance_km * 1000  # Convert to meters
    if distance_m > THRESHOLDS['distance_far']:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Jarak Tetangga Jauh',
            'description': f'PJU terdekat berjarak {distance_m:.0f}m',
            'current_value': f'{distance_m:.0f}m',
            'threshold': f'≤ {THRESHOLDS["distance_far"]}m',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('nearest_distance_km', feature_importances)
        })
    
    # 4. AREA TERISOLASI
    if pju.isolated_area == 1:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Area Terisolasi',
            'description': 'Tidak termasuk dalam cluster PJU manapun',
            'current_value': 'Terisolasi',
            'threshold': 'Bagian dari cluster',
            'severity': 'critical',
            'impact': 'Sangat Tinggi',
            'contribution_pct': get_feature_contribution('isolated_area', feature_importances)
        })
    
    # 5. KECAMATAN UNDERSERVED
    if pju.underserved_area == 1:
        rules_met.append({
            'category': 'Regional',
            'rule': 'Kecamatan Underserved',
            'description': 'Kecamatan ini memiliki kepadatan PJU di bawah rata-rata',
            'current_value': 'Underserved',
            'threshold': 'Kepadatan normal',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('underserved_area', feature_importances)
        })
    
    # 6. GAP PRIORITAS
    if pju.gap_prioritas:
        rules_met.append({
            'category': 'Spatial',
            'rule': 'Gap Priority',
            'description': 'Teridentifikasi sebagai gap prioritas untuk penambahan',
            'current_value': 'Ya',
            'threshold': 'Tidak',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('gap_prioritas', feature_importances)
        })
    
    # 7. HOTSPOT SCORE
    if pju.hotspot_score >= THRESHOLDS['hotspot_high']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Hotspot Score Tinggi',
            'description': f'Area dengan banyak lampu mati ({pju.hotspot_score:.1f}/10)',
            'current_value': f'{pju.hotspot_score:.1f}/10',
            'threshold': f'< {THRESHOLDS["hotspot_high"]}/10',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('hotspot_score', feature_importances)
        })
    elif pju.hotspot_score >= THRESHOLDS['hotspot_medium']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Hotspot Score Sedang',
            'description': f'Area dengan cukup banyak lampu mati ({pju.hotspot_score:.1f}/10)',
            'current_value': f'{pju.hotspot_score:.1f}/10',
            'threshold': f'< {THRESHOLDS["hotspot_medium"]}/10',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('hotspot_score', feature_importances)
        })
    
    # 8. PROPORSI TIDAK NYALA
    if pju.prop_tidak_nyala >= THRESHOLDS['prop_mati_high']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Proporsi Lampu Mati Tinggi',
            'description': f'{pju.prop_tidak_nyala:.1f}% lampu mati dalam radius 100m',
            'current_value': f'{pju.prop_tidak_nyala:.1f}%',
            'threshold': f'< {THRESHOLDS["prop_mati_high"]}%',
            'severity': 'high',
            'impact': 'Tinggi',
            'contribution_pct': get_feature_contribution('prop_tidak_nyala', feature_importances)
        })
    elif pju.prop_tidak_nyala >= THRESHOLDS['prop_mati_medium']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Proporsi Lampu Mati Sedang',
            'description': f'{pju.prop_tidak_nyala:.1f}% lampu mati dalam radius 100m',
            'current_value': f'{pju.prop_tidak_nyala:.1f}%',
            'threshold': f'< {THRESHOLDS["prop_mati_medium"]}%',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('prop_tidak_nyala', feature_importances)
        })
    
    # 9. BUFFER PRIORITAS
    if pju.buffer_prioritas:
        rules_met.append({
            'category': 'Critical',
            'rule': 'Buffer Critical',
            'description': 'Lampu mati DAN kepadatan sangat rendah',
            'current_value': 'Ya',
            'threshold': 'Tidak',
            'severity': 'critical',
            'impact': 'Sangat Tinggi',
            'contribution_pct': get_feature_contribution('buffer_prioritas', feature_importances)
        })
    
    # 10. RASIO PENCAHAYAAN
    if pju.rasio_pencahayaan < THRESHOLDS['rasio_low']:
        rules_met.append({
            'category': 'Condition',
            'rule': 'Rasio Pencahayaan Rendah',
            'description': f'Total daya area rendah ({pju.rasio_pencahayaan:.1f})',
            'current_value': f'{pju.rasio_pencahayaan:.1f}',
            'threshold': f'≥ {THRESHOLDS["rasio_low"]}',
            'severity': 'medium',
            'impact': 'Sedang',
            'contribution_pct': get_feature_contribution('rasio_pencahayaan', feature_importances)
        })
    
    # Sort rules by severity and contribution
    severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
    rules_met.sort(key=lambda x: (severity_order.get(x['severity'], 99), -x['contribution_pct']))
    
    # ========== GET TOP FEATURES ==========
    top_features = []
    for fi in feature_importances[:5]:  # Top 5
        feature_value = get_pju_feature_value(pju, fi.feature_name)
        top_features.append({
            'name': fi.feature_name,
            'name_display': format_feature_name(fi.feature_name),
            'value': feature_value,
            'importance': float(fi.importance_score),
            'importance_pct': float(fi.importance_score * 100)
        })
    
    # ========== GENERATE RECOMMENDATION ==========
    recommendation = generate_recommendation(pju, rules_met, analysis)
    
    # ========== CALCULATE CONFIDENCE ==========
    # Simple confidence based on number of critical/high rules
    critical_count = sum(1 for r in rules_met if r['severity'] == 'critical')
    high_count = sum(1 for r in rules_met if r['severity'] == 'high')
    
    if pju.predicted_need == 1:
        confidence = min(95, 60 + critical_count * 15 + high_count * 8)
    else:
        confidence = min(95, 60 + (5 - len(rules_met)) * 7)
    
    return {
        'rules_met': rules_met,
        'rules_count': len(rules_met),
        'top_features': top_features,
        'recommendation': recommendation,
        'confidence': round(confidence, 1),
        'thresholds': THRESHOLDS
    }

def get_feature_contribution(feature_name, feature_importances):
    """Get contribution percentage for a feature"""
    for fi in feature_importances:
        if fi.feature_name == feature_name:
            return round(fi.importance_score * 100, 1)
    return 0.0

def get_pju_feature_value(pju, feature_name):
    """Get value of a feature from PJU object"""
    feature_map = {
        'kepadatan': pju.kepadatan,
        'isolated_area': 'Ya' if pju.isolated_area else 'Tidak',
        'underserved_area': 'Ya' if pju.underserved_area else 'Tidak',
        'gap_prioritas': 'Ya' if pju.gap_prioritas else 'Tidak',
        'hotspot_score': f'{pju.hotspot_score:.1f}/10',
        'prop_tidak_nyala': f'{pju.prop_tidak_nyala:.1f}%',
        'buffer_prioritas': 'Ya' if pju.buffer_prioritas else 'Tidak',
        'rasio_pencahayaan': f'{pju.rasio_pencahayaan:.1f}',
        'daya_rata_rata': f'{pju.daya_rata_rata:.0f}W',
        'prop_pelepas_gas': f'{pju.prop_pelepas_gas:.1f}%',
        'latitude': f'{pju.latitude:.6f}',
        'longitude': f'{pju.longitude:.6f}',
        'JENIS LAMPU': ['', 'MERKURI', 'LED', 'PIJAR', 'SPIRAL'][pju.jenis_lampu] if pju.jenis_lampu <= 4 else 'UNKNOWN',
        'CLASS DAYA (WATT)': f'{pju.daya_watt}W',
        'daya_watt': f'{pju.daya_watt}W',
        'is_mati': 'Ya' if pju.keterangan == 0 else 'Tidak',
        'is_old_lamp': 'Ya' if pju.jenis_lampu in [1, 3] else 'Tidak',
        'perlu_perbaikan': 'Ya' if pju.perlu_perbaikan else 'Tidak',
        'perlu_upgrade': 'Ya' if pju.perlu_upgrade else 'Tidak',
        'perlu_peningkatan_daya': 'Ya' if pju.perlu_peningkatan_daya else 'Tidak',
        'cluster_id': pju.cluster_id,
    }
    return feature_map.get(feature_name, 'N/A')

def format_feature_name(feature_name):
    """Format feature name untuk display"""
    name_map = {
        'kepadatan': 'Kepadatan PJU',
        'gap_category': 'Kategori Gap',
        'nearest_distance_km': 'Jarak Tetangga',
        'isolated_area': 'Area Terisolasi',
        'underserved_area': 'Kecamatan Underserved',
        'gap_prioritas': 'Gap Prioritas',
        'hotspot_score': 'Hotspot Score',
        'prop_tidak_nyala': 'Proporsi Mati',
        'buffer_prioritas': 'Buffer Critical',
        'rasio_pencahayaan': 'Rasio Pencahayaan',
        'daya_rata_rata': 'Daya Rata-rata',
        'latitude': 'Latitude',
        'longitude': 'Longitude',
        'JENIS LAMPU': 'Jenis Lampu',
        'CLASS DAYA (WATT)': 'Daya Lampu',
        'is_mati': 'Status Mati',
        'is_old_lamp': 'Lampu Tua',
        'prop_old_lamps': 'Proporsi Lampu Tua',
        'is_low_power': 'Daya Rendah',
    }
    return name_map.get(feature_name, feature_name)

def generate_recommendation(pju, rules_met, analysis):
    """Generate actionable recommendation based on rules"""
    
    if pju.predicted_need == 0:
        return {
            'action': 'no_action',
            'title': 'Tidak Perlu Penambahan PJU',
            'description': 'Area ini sudah memiliki coverage pencahayaan yang memadai.',
            'details': [],
            'estimated_pju': 0
        }
    
    # Hitung estimasi PJU yang dibutuhkan
    estimated_pju = 0
    details = []
    
    # Check kepadatan
    if pju.kepadatan == 0:
        estimated_pju = 3
        details.append('Tambahkan 3 PJU untuk menciptakan cluster minimal')
    elif pju.kepadatan < 2:
        estimated_pju = 2
        details.append('Tambahkan 2 PJU untuk meningkatkan kepadatan')
    else:
        estimated_pju = 1
        details.append('Tambahkan 1 PJU untuk menutup gap')
    
    # Check gap prioritas
    if pju.gap_prioritas:
        details.append('Fokus pada area gap yang teridentifikasi')
    
    # General recommendation
    details.append('Posisikan PJU baru dalam radius 25-50m dari titik ini')
    
    # Check isolated
    if pju.isolated_area:
        details.append('Prioritas tinggi: area terisolasi membutuhkan perhatian khusus')
    
    # Check condition
    if pju.buffer_prioritas:
        details.append('⚠️ CRITICAL: Lampu mati DAN kepadatan rendah - segera tangani!')
    
    # Check perlu perbaikan
    if pju.perlu_perbaikan:
        details.append('🔧 Perbaiki lampu yang mati terlebih dahulu')
    
    # Check perlu upgrade
    if pju.perlu_upgrade:
        details.append('💡 Pertimbangkan upgrade ke lampu LED yang lebih efisien')
    
    return {
        'action': 'add_pju',
        'title': f'Direkomendasikan Menambahkan {estimated_pju} PJU',
        'description': f'Berdasarkan {len(rules_met)} kondisi yang teridentifikasi, area ini membutuhkan penambahan PJU.',
        'details': details,
        'estimated_pju': estimated_pju,
        'priority_level': 'TINGGI' if pju.priority_score >= 7 else 'SEDANG' if pju.priority_score >= 4 else 'RENDAH'
    }

# ========== ERROR HANDLERS ==========

@app.errorhandler(404)
def not_found(error):
    return render_template('errors/404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return render_template('errors/500.html'), 500

@app.errorhandler(403)
def forbidden(error):
    return render_template('errors/403.html'), 403

# ========== CONTEXT PROCESSORS ==========

@app.context_processor
def utility_processor():
    """Make utility functions available in templates"""
    return dict(
        now=datetime.utcnow,
        len=len
    )

# ========== RUN APPLICATION ==========

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        print("✅ Database tables ready!")
    
    app.run(debug=True)