"""
Database Models for PJU System V3.0
Using SQLAlchemy ORM with SQLite/PostgreSQL

CHANGES IN V3.0:
- Added fields to Analysis model (total_need_new_pju, total_need_repair, etc.)
- Added fields to PJUData model (perlu_perbaikan, perlu_upgrade, etc.)
- Added new KecamatanStats model
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy.orm import relationship
from datetime import datetime

db = SQLAlchemy()

# ==================== USER MODEL ====================

class User(UserMixin, db.Model):
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(120))
    
    # Role & Access Control
    role = db.Column(db.String(20), default='operator')  # super_admin, manager, operator, viewer
    is_active = db.Column(db.Boolean, default=True)
    created_by = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    
    # Relationships
    analyses = db.relationship('Analysis', backref='user', lazy=True, cascade='all, delete-orphan')
    created_users = db.relationship('User', backref=db.backref('creator', remote_side=[id]))
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def has_role(self, *roles):
        """Check if user has one of the specified roles"""
        return self.role in roles
    
    def can_view_analysis(self, analysis):
        """Check if user can view specific analysis"""
        # Super Admin bisa lihat semua
        if self.role == 'super_admin':
            return True
        
        # Manager bisa lihat analisis sendiri dan analisis dari operator yang dia buat
        elif self.role == 'manager':
            # Analisis milik sendiri
            if analysis.user_id == self.id:
                return True
            
            # Analisis dari operator yang dibuat manager ini
            operator = User.query.get(analysis.user_id)
            if operator and operator.created_by == self.id:
                return True
        
        # Operator/viewer hanya bisa lihat milik sendiri
        return analysis.user_id == self.id
    
    def __repr__(self):
        return f'<User {self.username} - Role: {self.role}>'

# ==================== ANALYSIS MODEL (V3.0 UPDATED) ====================

class Analysis(db.Model):
    __tablename__ = 'analyses'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255))
    
    algorithm = db.Column(db.String(50), default='Decision Tree')
    features_used = db.Column(db.Integer)
    optimization = db.Column(db.String(255))
    
    total_pju = db.Column(db.Integer)
    accuracy = db.Column(db.Float)
    total_need = db.Column(db.Integer)
    total_no_need = db.Column(db.Integer)
    priority_high = db.Column(db.Integer)
    priority_medium = db.Column(db.Integer)
    priority_low = db.Column(db.Integer)
    
    status = db.Column(db.String(20), default='pending')
    processing_time = db.Column(db.Float)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # ✅ V3.0 NEW FIELDS - Stats per Kategori
    total_need_new_pju = db.Column(db.Integer, default=0)      # Perlu penambahan PJU baru
    total_need_repair = db.Column(db.Integer, default=0)       # Perlu perbaikan (lampu mati)
    total_need_upgrade = db.Column(db.Integer, default=0)      # Perlu upgrade (Merkuri/Pijar → LED)
    total_clusters = db.Column(db.Integer, default=0)          # Jumlah cluster terdeteksi
    total_isolated = db.Column(db.Integer, default=0)          # Jumlah titik terisolir
    
    # Relationships
    pju_data = db.relationship('PJUData', backref='analysis', lazy=True, cascade='all, delete-orphan')
    priority_areas = db.relationship('PriorityArea', backref='analysis', lazy=True, cascade='all, delete-orphan')
    feature_importance = db.relationship('FeatureImportance', backref='analysis', lazy=True, cascade='all, delete-orphan')
    kecamatan_stats = db.relationship(
        'KecamatanStats',
        backref='analysis',
        lazy=True,
        cascade='all, delete-orphan'
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'filename': self.filename,
            'original_filename': self.original_filename,
            'algorithm': self.algorithm,
            'features_used': self.features_used,
            'optimization': self.optimization,
            'total_pju': self.total_pju,
            'accuracy': float(self.accuracy) if self.accuracy else 0.0,
            'total_need': self.total_need,
            'total_no_need': self.total_no_need,
            'priority_high': self.priority_high,
            'priority_medium': self.priority_medium,
            'priority_low': self.priority_low,
            'status': self.status,
            'processing_time': float(self.processing_time) if self.processing_time else 0.0,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'user_id': self.user_id,
            # V3.0 fields
            'total_need_new_pju': self.total_need_new_pju,
            'total_need_repair': self.total_need_repair,
            'total_need_upgrade': self.total_need_upgrade,
            'total_clusters': self.total_clusters,
            'total_isolated': self.total_isolated
        }
    
    def __repr__(self):
        return f'<Analysis {self.filename} - Status: {self.status}>'

# ==================== PJU DATA MODEL (V3.0 UPDATED) ====================

class PJUData(db.Model):
    __tablename__ = 'pju_data'
    
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analyses.id'), nullable=False)
    
    no = db.Column(db.String(20))
    kode_pju = db.Column(db.String(50))
    alamat = db.Column(db.String(255))
    kecamatan = db.Column(db.String(100))
    
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    
    jenis_lampu = db.Column(db.Integer)
    daya_watt = db.Column(db.Integer)
    keterangan = db.Column(db.Integer)
    
    kepadatan = db.Column(db.Integer)
    daya_rata_rata = db.Column(db.Float)
    prop_pelepas_gas = db.Column(db.Float)
    prop_tidak_nyala = db.Column(db.Float)
    rasio_pencahayaan = db.Column(db.Float)
    
    predicted_need = db.Column(db.Integer)
    priority_score = db.Column(db.Integer)
    
    # Kolom analisis spatial (sudah ada sebelumnya)
    gap_prioritas = db.Column(db.Boolean, default=False)
    buffer_prioritas = db.Column(db.Boolean, default=False)
    hotspot_score = db.Column(db.Float, default=0.0)
    
    # ✅ V3.0 NEW FIELDS - Kategori Analisis
    perlu_perbaikan = db.Column(db.Boolean, default=False)           # Lampu mati perlu diperbaiki
    perlu_upgrade = db.Column(db.Boolean, default=False)             # Lampu tua perlu upgrade ke LED
    perlu_peningkatan_daya = db.Column(db.Boolean, default=False)    # Daya rendah perlu dinaikkan
    
    # ✅ V3.0 NEW FIELDS - Spatial Analysis
    isolated_area = db.Column(db.Boolean, default=False)             # Area terisolir (DBSCAN outlier)
    underserved_area = db.Column(db.Boolean, default=False)          # Kecamatan underserved
    cluster_id = db.Column(db.Integer, default=-1)                   # ID cluster dari DBSCAN
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'no': self.no,
            'kode_pju': self.kode_pju,
            'alamat': self.alamat,
            'kecamatan': self.kecamatan,
            'latitude': float(self.latitude),
            'longitude': float(self.longitude),
            'jenis_lampu': self.jenis_lampu,
            'daya_watt': self.daya_watt,
            'keterangan': self.keterangan,
            'kepadatan': self.kepadatan,
            'daya_rata_rata': float(self.daya_rata_rata) if self.daya_rata_rata else 0.0,
            'prop_pelepas_gas': float(self.prop_pelepas_gas) if self.prop_pelepas_gas else 0.0,
            'prop_tidak_nyala': float(self.prop_tidak_nyala) if self.prop_tidak_nyala else 0.0,
            'rasio_pencahayaan': float(self.rasio_pencahayaan) if self.rasio_pencahayaan else 0.0,
            'predicted_need': self.predicted_need,
            'priority_score': self.priority_score,
            # Spatial fields
            'gap_prioritas': self.gap_prioritas,
            'buffer_prioritas': self.buffer_prioritas,
            'hotspot_score': float(self.hotspot_score) if self.hotspot_score else 0.0,
            # V3.0 new fields
            'perlu_perbaikan': self.perlu_perbaikan,
            'perlu_upgrade': self.perlu_upgrade,
            'perlu_peningkatan_daya': self.perlu_peningkatan_daya,
            'isolated_area': self.isolated_area,
            'underserved_area': self.underserved_area,
            'cluster_id': self.cluster_id
        }
    
    def __repr__(self):
        return f'<PJUData {self.kode_pju} - Need: {self.predicted_need}>'

# ==================== PRIORITY AREA MODEL ====================

class PriorityArea(db.Model):
    __tablename__ = 'priority_areas'
    
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analyses.id'), nullable=False)
    
    rank = db.Column(db.Integer)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    alamat = db.Column(db.String(255))
    kode_pju = db.Column(db.String(50))
    
    priority_score = db.Column(db.Integer)
    kepadatan = db.Column(db.Integer)
    prop_tidak_nyala = db.Column(db.Float)
    
    def to_dict(self):
        return {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'rank': self.rank,
            'latitude': float(self.latitude),
            'longitude': float(self.longitude),
            'alamat': self.alamat,
            'kode_pju': self.kode_pju,
            'priority_score': self.priority_score,
            'kepadatan': self.kepadatan,
            'prop_tidak_nyala': float(self.prop_tidak_nyala) if self.prop_tidak_nyala else 0.0
        }
    
    def __repr__(self):
        return f'<PriorityArea Rank {self.rank} - Score: {self.priority_score}>'

# ==================== FEATURE IMPORTANCE MODEL ====================

class FeatureImportance(db.Model):
    __tablename__ = 'feature_importance'
    
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analyses.id'), nullable=False)
    
    feature_name = db.Column(db.String(100))
    importance_score = db.Column(db.Float)
    rank = db.Column(db.Integer)
    
    def to_dict(self):
        return {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'feature_name': self.feature_name,
            'importance_score': float(self.importance_score) if self.importance_score else 0.0,
            'rank': self.rank
        }
    
    def __repr__(self):
        return f'<FeatureImportance {self.feature_name}: {self.importance_score:.4f}>'

# ==================== KECAMATAN STATS MODEL (V3.0 NEW) ====================

class KecamatanStats(db.Model):
    __tablename__ = 'kecamatan_stats'
    
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analyses.id'), nullable=False)
    
    # Info Kecamatan
    kecamatan = db.Column(db.String(100), nullable=False)
    
    # Statistik PJU
    total_pju = db.Column(db.Integer, default=0)
    avg_kepadatan = db.Column(db.Float, default=0.0)
    
    # Kebutuhan per Kategori
    need_tambah = db.Column(db.Integer, default=0)      # Perlu penambahan
    need_perbaikan = db.Column(db.Integer, default=0)   # Perlu perbaikan
    need_upgrade = db.Column(db.Integer, default=0)     # Perlu upgrade
    
    # Analisis Spasial
    luas_estimasi_km2 = db.Column(db.Float, default=0.0)
    pju_per_km2 = db.Column(db.Float, default=0.0)
    is_underserved = db.Column(db.Boolean, default=False)
    
    # Bounding Box (untuk visualisasi peta)
    lat_min = db.Column(db.Float)
    lat_max = db.Column(db.Float)
    lng_min = db.Column(db.Float)
    lng_max = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    def to_dict(self):
        return {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'kecamatan': self.kecamatan,
            'total_pju': self.total_pju,
            'avg_kepadatan': float(self.avg_kepadatan) if self.avg_kepadatan else 0.0,
            'need_tambah': self.need_tambah,
            'need_perbaikan': self.need_perbaikan,
            'need_upgrade': self.need_upgrade,
            'luas_estimasi_km2': float(self.luas_estimasi_km2) if self.luas_estimasi_km2 else 0.0,
            'pju_per_km2': float(self.pju_per_km2) if self.pju_per_km2 else 0.0,
            'is_underserved': self.is_underserved,
            'lat_min': float(self.lat_min) if self.lat_min else None,
            'lat_max': float(self.lat_max) if self.lat_max else None,
            'lng_min': float(self.lng_min) if self.lng_min else None,
            'lng_max': float(self.lng_max) if self.lng_max else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f'<KecamatanStats {self.kecamatan}: {self.total_pju} PJU>'

# ==================== HELPER FUNCTIONS ====================

def init_db(app):
    """Initialize database with app context"""
    db.init_app(app)
    with app.app_context():
        db.create_all()
        print("✅ Database tables created successfully!")

def create_admin_user(username='admin', email='admin@pju.com', password='admin123', full_name='Administrator'):
    """Create default admin user"""
    existing_user = User.query.filter_by(username=username).first()
    if not existing_user:
        admin = User(
            username=username,
            email=email,
            full_name=full_name,
            role='admin'
        )
        admin.set_password(password)
        db.session.add(admin)
        db.session.commit()
        print(f"✅ Admin user created: {username}")
        print(f"   Email: {email}")
        print(f"   Password: {password}")
        print(f"   ⚠️  Please change the password after first login!")
        return admin
    else:
        print(f"ℹ️  Admin user already exists: {username}")
        return existing_user

def drop_all_tables(app):
    """Drop all database tables - USE WITH CAUTION!"""
    with app.app_context():
        print("⚠️  WARNING: Dropping all database tables...")
        db.drop_all()
        print("✅ All tables dropped!")

def reset_database(app):
    """Reset database - drop all tables and recreate"""
    with app.app_context():
        print("=" * 50)
        print("DATABASE RESET")
        print("=" * 50)
        print("⚠️  Dropping all tables...")
        db.drop_all()
        print("🔨 Creating new tables...")
        db.create_all()
        print("✅ Database reset complete!")
        print("=" * 50)