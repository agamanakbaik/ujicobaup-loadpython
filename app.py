from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from functools import wraps
import pandas as pd
import numpy as np
import io
import base64
import sqlite3
import json
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# --- TAMBAHAN UNTUK FITUR LOGIN ---
app.secret_key = 'marhaban_rahasia_banget' # Kunci untuk session (wajib ada)

@app.after_request
def add_header(response):
    """
    Memaksa browser untuk tidak menyimpan cache halaman.
    Jadi saat tombol 'Back' ditekan, browser wajib ngecek ulang ke server.
    """
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# Atur Username & Password Admin di sini
ADMIN_USER = 'admin'
ADMIN_PASS = 'marhaban123'

# Fungsi untuk "mengunci" halaman jika belum login
def login_wajib(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'sudah_login' not in session:
            return redirect(url_for('halaman_login'))
        return f(*args, **kwargs)
    return decorated_function
# ----------------------------------

@app.route('/login', methods=['GET', 'POST'])
def halaman_login():
    if 'sudah_login' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        user = request.form.get('username')
        pwd = request.form.get('password')
        if user == ADMIN_USER and pwd == ADMIN_PASS:
            session['sudah_login'] = True # Beri tiket masuk
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Username atau Password salah!')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear() # Cabut tiket masuk
    return redirect(url_for('halaman_login'))

# ==========================================
# FUNGSI HELPER
# ==========================================
def tentukan_pekan(tanggal):
    if pd.isna(tanggal): return 'Tidak Diketahui'
    day = tanggal.day
    if day <= 7: return 'Pekan 1'
    elif day <= 14: return 'Pekan 2'
    elif day <= 21: return 'Pekan 3'
    else: return 'Pekan 4'

@app.route('/')
@login_wajib
def index():
    return render_template('index.html')

# ==========================================
# LANGKAH 1: GABUNG LAPORAN (SUPER SCANNER)
# ==========================================
@app.route('/proses', methods=['POST'])
def proses_data():
    files = request.files.getlist('fileExcel')
    if not files or files[0].filename == '': return {"status": "error", "pesan": "Tidak ada file."}, 400

    try:
        list_data_master = []
        list_keran = [] # UNTUK MENYIMPAN NAMA DARI KERAN PENDAPATAN

        for file in files:
            file.seek(0)
            df = pd.read_excel(file, sheet_name='Lap. Penjualan', skiprows=3)
            df = df.dropna(how='all') 
            df.columns = df.columns.astype(str).str.strip()
            df['Sumber_File'] = file.filename
            list_data_master.append(df)
            
            file.seek(0)
            try:
                df_k = pd.read_excel(file, sheet_name='Keran Pendapatan', header=None)
                
                for col in df_k.columns:
                    col_data = df_k[col].astype(str).str.strip().str.lower()
                    
                    for idx, val in col_data.items():
                        if val in ['mitra online', 'nama mitra', 'daftar mitra', 'mitra']:
                            raw_names = df_k[col].iloc[idx+1:]
                            
                            for n in raw_names:
                                if pd.isna(n) or str(n).strip() == '' or str(n).lower() == 'nan':
                                    continue
                                
                                n_clean = str(n).strip().title()
                                n_lower = n_clean.lower()
                                
                                if 'total' in n_lower or 'jumlah' in n_lower:
                                    break 
                                    
                                kata_sampah = [
                                    'non mitra', 'leads', 'belanja', 'agent', 'reseller', 
                                    'paket bisnis', 'pertama x', 'customer reguler', 
                                    'marketplace', 'shopee', 'lazada'
                                ]
                                if any(sampah in n_lower for sampah in kata_sampah):
                                    continue
                                
                                if len(n_clean) > 2 and not n_clean.replace('.','').replace(',','').isnumeric():
                                    temp_df = pd.DataFrame({'Nama Mitra': [n_clean], 'Kategori': ['Mitra Online']})
                                    list_keran.append(temp_df)
                                    
                            break 
            except Exception as e:
                pass 
            
        all_df = pd.concat(list_data_master, ignore_index=True)
        all_df.columns = all_df.columns.str.strip()

        df_semua_mitra = pd.DataFrame()
        if list_keran:
            df_semua_mitra = pd.concat(list_keran, ignore_index=True)
            df_semua_mitra['Nama Mitra'] = df_semua_mitra['Nama Mitra'].astype(str).str.strip().str.title()
            df_semua_mitra = df_semua_mitra.drop_duplicates(subset=['Nama Mitra'], keep='last')
            df_semua_mitra = df_semua_mitra[df_semua_mitra['Nama Mitra'].str.lower() != 'nan']

        if 'Nama Customer' in all_df.columns:
            all_df = all_df.dropna(subset=['Nama Customer'])
            all_df['Nama Customer'] = all_df['Nama Customer'].astype(str).str.strip().str.title()
            all_df = all_df[all_df['Nama Customer'].str.lower() != 'nan']

        if 'Kategori' in all_df.columns:
            all_df['Kategori'] = all_df['Kategori'].fillna('Tidak Diketahui')
            is_agent_reseller = all_df['Kategori'].str.contains('Agent|Reseller', na=False, case=False)
            is_mitra_murni = all_df['Kategori'].str.contains('Mitra', na=False, case=False) & ~all_df['Kategori'].str.contains('Non', na=False, case=False)
            final_df = all_df[all_df['Nama Customer'].isin(all_df[is_agent_reseller | is_mitra_murni]['Nama Customer'].unique())].copy()
        else:
            final_df = all_df.copy()

        if 'Tgl. Pesanan' in final_df.columns:
            final_df['Tgl. Pesanan'] = pd.to_datetime(final_df['Tgl. Pesanan'], errors='coerce')
            final_df = final_df.dropna(subset=['Tgl. Pesanan']) 
            final_df['Pekan'] = final_df['Tgl. Pesanan'].apply(tentukan_pekan)
            
            if final_df['Total Transaksi'].dtype == object:
                final_df['Total Transaksi'] = final_df['Total Transaksi'].astype(str).str.replace(r'[^\d]', '', regex=True)
            final_df['Total Transaksi'] = pd.to_numeric(final_df['Total Transaksi'], errors='coerce').fillna(0)

            pivot_rekap = pd.pivot_table(final_df, values='Total Transaksi', index='Nama Customer', columns=['Sumber_File', 'Pekan'], aggfunc='sum', fill_value=0)
            db_df = final_df.groupby('Nama Customer').agg(Frequency=('Total Transaksi', 'count'), Monetary=('Total Transaksi', 'sum')).reset_index()
            
            conn = sqlite3.connect('marhaban_parfum.db')
            db_df.to_sql('tb_master_mitra', conn, if_exists='replace', index=False)
            conn.close()
            data_master_dict = db_df.to_dict(orient='records')
        else:
            pivot_rekap, data_master_dict, db_df = pd.DataFrame(), [], pd.DataFrame()

        buffer_lengkap, buffer_ringkasan = io.BytesIO(), io.BytesIO()
        with pd.ExcelWriter(buffer_lengkap, engine='openpyxl') as writer:
            final_df.to_excel(writer, sheet_name='Detail_Transaksi', index=False)
            if 'Tgl. Pesanan' in final_df.columns: pivot_rekap.to_excel(writer, sheet_name='Rekap_Mingguan')
            if not df_semua_mitra.empty:
                df_semua_mitra.to_excel(writer, sheet_name='Master_Mitra', index=False)
                
        buffer_lengkap.seek(0)
        
        db_df_summary = db_df.rename(columns={'Nama Customer': 'Nama Mitra', 'Frequency': 'Total Nota (Freq)', 'Monetary': 'Total Belanja (Monetary)'}) if not db_df.empty else pd.DataFrame()
        with pd.ExcelWriter(buffer_ringkasan, engine='openpyxl') as writer:
            db_df_summary.to_excel(writer, sheet_name='Ringkasan_Mitra', index=False)
        buffer_ringkasan.seek(0)
        
        return jsonify({
            "status": "success", "file_b64": base64.b64encode(buffer_lengkap.read()).decode('utf-8'),
            "file_summary_b64": base64.b64encode(buffer_ringkasan.read()).decode('utf-8'), "data_master": data_master_dict
        })
    except Exception as e: return {"status": "error", "pesan": str(e)}, 500


# ==========================================
# LANGKAH 2: K-MEANS + MITRA GUGUR (DENGAN MODE TOGGLE AI MURNI)
# ==========================================
@app.route('/kmeans', methods=['POST'])
def proses_kmeans():
    file = request.files.get('fileMaster')
    if not file: return {"status": "error", "pesan": "File kosong"}, 400

    try:
        # Menangkap parameter dasar
        jumlah_k = int(request.form.get('k', 3))
        fitur_terpilih = json.loads(request.form.get('fitur', '[]'))
        
        # Menangkap parameter Rule-Based dinamis dari UI Pengaturan
        mode_monetary = request.form.get('mode_monetary', 'kpi') # 'kpi' atau 'murni'
        batas_hari = int(request.form.get('batas_hari', 90))
        target_omzet = float(request.form.get('target_omzet', 2000000))
        target_freq = float(request.form.get('target_freq', 1.0))
        bobot_r = float(request.form.get('bobot_r', 20)) / 100.0
        bobot_f = float(request.form.get('bobot_f', 40)) / 100.0
        bobot_m = float(request.form.get('bobot_m', 40)) / 100.0

        try: df = pd.read_excel(file, sheet_name='Detail_Transaksi')
        except: df = pd.read_excel(file)

        df = df.dropna(how='all')
        df.columns = df.columns.str.strip()
        
        if 'Nama Customer' in df.columns: 
            df = df.dropna(subset=['Nama Customer'])
            df['Nama Customer'] = df['Nama Customer'].astype(str).str.strip().str.title()
        elif 'Nama Mitra' in df.columns: 
            df = df.dropna(subset=['Nama Mitra'])
            df.rename(columns={'Nama Mitra': 'Nama Customer'}, inplace=True)
            df['Nama Customer'] = df['Nama Customer'].astype(str).str.strip().str.title()

        kategori_dict = {}
        semua_mitra_raw = []

        try:
            file.seek(0)
            df_master = pd.read_excel(file, sheet_name='Master_Mitra')
            df_master['Nama Mitra'] = df_master['Nama Mitra'].astype(str).str.strip().str.title()
            semua_mitra_raw = df_master['Nama Mitra'].unique().tolist()
            kategori_dict = df_master.set_index('Nama Mitra')['Kategori'].to_dict()
        except:
            semua_mitra_raw = df['Nama Customer'].unique().tolist()

        df['Tgl. Pesanan'] = pd.to_datetime(df['Tgl. Pesanan'], errors='coerce')
        df_valid = df.dropna(subset=['Tgl. Pesanan']).copy()

        tanggal_akhir = df_valid['Tgl. Pesanan'].max()
        jumlah_bulan = max(1.0, max(1, (tanggal_akhir - df_valid['Tgl. Pesanan'].min()).days) / 30.0)

        # Merekam Tanggal Terakhir Pesanan (Last_Order)
        rfm_full = df_valid.groupby('Nama Customer').agg(
            Last_Order=('Tgl. Pesanan', 'max'),
            Recency=('Tgl. Pesanan', lambda x: (tanggal_akhir - x.max()).days),
            Frequency=('Sumber_File', 'count'),
            Monetary=('Total Transaksi', 'sum')
        ).reset_index()

        # Filter Aktif berdasarkan parameter batas_hari dinamis
        rfm_aktif = rfm_full[rfm_full['Recency'] <= batas_hari].copy()
        daftar_mitra_aktif = rfm_aktif['Nama Customer'].tolist()
        
        mitra_gugur_list = []
        recency_dict = rfm_full.set_index('Nama Customer')['Recency'].to_dict()
        
        for nama in semua_mitra_raw:
            if nama not in daftar_mitra_aktif:
                rec_val = recency_dict.get(nama, None)
                if pd.isna(rec_val) or rec_val is None:
                    teks_rec = "Belum Ada Transaksi"
                    sort_idx = 9999
                else:
                    teks_rec = f"{int(rec_val)} Hari"
                    sort_idx = int(rec_val)
                    
                mitra_gugur_list.append({
                    "nama": nama,
                    "kategori": kategori_dict.get(nama, 'Tidak Diketahui'),
                    "recency_teks": teks_rec,
                    "sort_val": sort_idx
                })
        
        mitra_gugur_list = sorted(mitra_gugur_list, key=lambda x: x['sort_val'], reverse=True)

        if len(rfm_aktif) < 2:
            return {"status": "error", "pesan": f"Mitra aktif terlalu sedikit untuk diklastering dengan batas pasif {batas_hari} hari."}, 400

        # Normalisasi Skor Frequency tetap
        rfm_aktif['Score_Freq'] = (rfm_aktif['Frequency'] / jumlah_bulan).apply(lambda x: 1.0 if x >= target_freq else x / target_freq)
        
        # LOGIKA DINAMIS IDE AGAM: Cek Pilihan Mode Monetary
        if mode_monetary == 'murni':
            # Mode Bebaskan AI: Nilai omzet bulanan asli dikirim apa adanya, tanpa pemotongan plafon (capping)
            rfm_aktif['Score_Monetary'] = rfm_aktif['Monetary'] / jumlah_bulan
        else:
            # Mode KPI Bisnis: Membatasi nilai omzet maksimal di angka target_omzet (skor mentok 1.0) untuk menahan outlier
            rfm_aktif['Score_Monetary'] = (rfm_aktif['Monetary'] / jumlah_bulan).apply(lambda x: 1.0 if x >= target_omzet else x / target_omzet)
        
        # Logika Recency
        batas_aman = 30
        rfm_aktif['Score_Recency'] = rfm_aktif['Recency'].apply(lambda x: 1.0 if x <= batas_aman else max(0, (batas_hari - x) / (batas_hari - batas_aman)))

        X_base = rfm_aktif[['Score_Recency', 'Score_Freq', 'Score_Monetary']].copy()

        fitur_valid = [f for f in fitur_terpilih if f in df.columns and f not in ['Nama Customer', 'Tgl. Pesanan', 'Total Transaksi']]
        
        if fitur_valid:
            df_valid[fitur_valid] = df_valid[fitur_valid].fillna('Tidak Diketahui')
            df_tambahan = df_valid.groupby('Nama Customer')[fitur_valid].agg(lambda x: pd.Series.mode(x)[0] if not x.mode().empty else 'Tidak Diketahui').reset_index()
            
            rfm_aktif = pd.merge(rfm_aktif, df_tambahan, on='Nama Customer', how='left')
            
            encoded = pd.get_dummies(rfm_aktif[fitur_valid])
            X_clustering = pd.concat([X_base, encoded], axis=1)
        else:
            X_clustering = X_base

        X_clustering = X_clustering.fillna(0)
        X_scaled = StandardScaler().fit_transform(X_clustering)

        actual_k = min(jumlah_k, len(X_scaled))

        inertias = []
        k_range = list(range(1, min(10, len(X_scaled)) + 1))
        for k in k_range: inertias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_)

        kmeans = KMeans(n_clusters=actual_k, random_state=42, n_init=10)
        rfm_aktif['Cluster'] = kmeans.fit_predict(X_scaled)
        nilai_silhouette = silhouette_score(X_scaled, rfm_aktif['Cluster'])

        # Perhitungan Final Score untuk perankingan otomatis nama kelompok
        rfm_aktif['Final_Score'] = (rfm_aktif['Score_Monetary'] * bobot_m) + (rfm_aktif['Score_Freq'] * bobot_f) + (rfm_aktif['Score_Recency'] * bobot_r)
        cluster_rank = rfm_aktif.groupby('Cluster')['Final_Score'].mean().sort_values(ascending=False).index
        
        if actual_k == 3:
            label_mapping = {cluster_rank[0]: 'Mitra Bintang', cluster_rank[1]: 'Mitra Potensial', cluster_rank[2]: 'Mitra Rawan Gugur'}
        else:
            label_mapping = {cluster_rank[i]: f'Segmen {i+1}' for i in range(actual_k)}
            
        rfm_aktif['Kategori_Behavior'] = rfm_aktif['Cluster'].map(label_mapping)
        
        pca_res = PCA(n_components=2).fit_transform(X_scaled)
        rfm_aktif['PCA_X'], rfm_aktif['PCA_Y'] = pca_res[:, 0], pca_res[:, 1]

        total_omzet = rfm_aktif['Monetary'].sum()
        centroids = rfm_aktif.groupby('Kategori_Behavior')[['Recency', 'Frequency', 'Monetary']].mean().round(1).reset_index()
        centroids['Monetary_Str'] = centroids['Monetary'].apply(lambda x: f"Rp {x:,.0f}".replace(',', '.'))
        rfm_aktif['Monetary_Str'] = rfm_aktif['Monetary'].apply(lambda x: f"Rp {x:,.0f}".replace(',', '.'))
        
        # --- FORMAT KETERANGAN PROFIL INDONESIA ---
        bulan_indo = {1:'Januari', 2:'Februari', 3:'Maret', 4:'April', 5:'Mei', 6:'Juni', 7:'Juli', 8:'Agustus', 9:'September', 10:'Oktober', 11:'November', 12:'Desember'}
        rfm_aktif['Tanggal_Format'] = rfm_aktif['Last_Order'].dt.day.astype(str) + " " + rfm_aktif['Last_Order'].dt.month.map(bulan_indo) + " " + rfm_aktif['Last_Order'].dt.year.astype(str)
        rfm_aktif['Keterangan'] = rfm_aktif.apply(lambda r: f"{r['Recency']} hari tidak order (terakhir tgl {r['Tanggal_Format']}), {r['Frequency']} nota dengan total omzet {r['Monetary_Str']}", axis=1)

        rfm_aktif = rfm_aktif.replace({np.nan: None})
        centroids = centroids.replace({np.nan: None})

        # --- PERSIAPAN PENGIRIMAN DATA KE FRONTEND ---
        kolom_utama = ['Nama Customer', 'Kategori_Behavior', 'Recency', 'Frequency', 'Monetary_Str', 'PCA_X', 'PCA_Y', 'Keterangan']
        kolom_kirim = kolom_utama + fitur_valid

        buffer = io.BytesIO()
        kolom_buang = ['Freq_Per_Month', 'Monetary_Per_Month', 'Score_Freq', 'Score_Monetary', 'Score_Recency', 'Final_Score', 'PCA_X', 'PCA_Y', 'Last_Order', 'Tanggal_Format']
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            rfm_aktif.drop(columns=[c for c in kolom_buang if c in rfm_aktif.columns]).to_excel(writer, index=False, sheet_name='Hasil_KMeans_Aktif')
            if mitra_gugur_list:
                pd.DataFrame(mitra_gugur_list).to_excel(writer, index=False, sheet_name='Daftar_Mitra_Gugur')
        buffer.seek(0)
        
        return {
            "status": "success", 
            "total_mitra": len(rfm_aktif), 
            "total_omzet": f"Rp {total_omzet:,.0f}".replace(',', '.'),
            "mitra_gugur": mitra_gugur_list,
            "fitur_terpilih": fitur_valid, 
            "data": rfm_aktif[kolom_kirim].to_dict(orient='records'),
            "grafik_elbow": {"labels": k_range, "data": inertias}, 
            "transparansi": centroids.to_dict(orient='records'),
            "evaluasi_model": {"iterasi": int(kmeans.n_iter_), "silhouette": round(float(nilai_silhouette), 3)},
            "file_b64": base64.b64encode(buffer.read()).decode('utf-8')
        }
    except Exception as e:
        return {"status": "error", "pesan": str(e)}, 500


# ==========================================
# LANGKAH 3: PREDIKSI NEXT BEST OFFER (RANDOM FOREST)
# ==========================================
@app.route('/prediksi_rf')
@login_wajib
def page_prediksi_rf():
    return render_template('prediksi_rf.html')

@app.route('/proses_rf', methods=['POST'])
def proses_rf():
    file = request.files.get('fileDataset')
    if not file: return {"status": "error", "pesan": "File kosong"}, 400

    n_trees = int(request.form.get('n_trees', 100))
    max_depth_input = request.form.get('max_depth', '')
    max_depth = int(max_depth_input) if max_depth_input.isdigit() else None

    try:
        try: df = pd.read_excel(file, skiprows=3) 
        except: df = pd.read_excel(file)
            
        df = df.dropna(how='all') 
        df.columns = df.columns.astype(str).str.strip()
        
        if 'Nama Customer' in df.columns: df.rename(columns={'Nama Customer': 'Nama Pelanggan'}, inplace=True)
        elif 'Nama Mitra' in df.columns: df.rename(columns={'Nama Mitra': 'Nama Pelanggan'}, inplace=True)
        
        cols_needed = ['Nama Pelanggan', 'Produk', 'Tanggal', 'Kwantitas']
        for c in cols_needed:
            if c not in df.columns: 
                file.seek(0)
                df = pd.read_excel(file)
                df.columns = df.columns.astype(str).str.strip()
                if 'Nama Customer' in df.columns: df.rename(columns={'Nama Customer': 'Nama Pelanggan'}, inplace=True)
                elif 'Nama Mitra' in df.columns: df.rename(columns={'Nama Mitra': 'Nama Pelanggan'}, inplace=True)
                if c not in df.columns: return {"status": "error", "pesan": f"Kolom wajib '{c}' tidak ditemukan di Excel Anda."}, 400

        df['Tanggal'] = pd.to_datetime(df['Tanggal'], errors='coerce', dayfirst=True)
        df = df.dropna(subset=['Nama Pelanggan', 'Produk', 'Tanggal'])
        
        if len(df) == 0:
            return {"status": "error", "pesan": "Semua data gagal dibaca. Pastikan kolom 'Tanggal' memiliki format yang benar."}, 400
            
        df['Bulan'] = df['Tanggal'].dt.month
        df['Kwantitas'] = df['Kwantitas'].astype(str).str.replace(r'[^\d]', '', regex=True)
        df['Kwantitas'] = pd.to_numeric(df['Kwantitas'], errors='coerce').fillna(0)
        
        le_user = LabelEncoder()
        le_prod = LabelEncoder()
        df['user_id'] = le_user.fit_transform(df['Nama Pelanggan'])
        df['prod_id'] = le_prod.fit_transform(df['Produk'])
        
        agg_df = df.groupby(['user_id', 'prod_id', 'Bulan'])['Kwantitas'].sum().reset_index()
        historical_user_prods = df[['user_id', 'prod_id']].drop_duplicates()
        months = sorted(df['Bulan'].unique())
        
        if len(months) < 2:
            return {"status": "error", "pesan": "Dataset Anda hanya berisi riwayat 1 bulan. Algoritma Random Forest butuh riwayat minimal 2 bulan berbeda."}, 400
        
        grid_list = []
        for m in months:
            temp = historical_user_prods.copy()
            temp['Bulan'] = m
            grid_list.append(temp)
        grid_df = pd.concat(grid_list, ignore_index=True)
        
        merged_df = pd.merge(grid_df, agg_df, on=['user_id', 'prod_id', 'Bulan'], how='left').fillna(0)
        merged_df = merged_df.sort_values(by=['user_id', 'prod_id', 'Bulan'])
        
        merged_df['Qty_Bulan_Lalu'] = merged_df.groupby(['user_id', 'prod_id'])['Kwantitas'].shift(1).fillna(0)
        merged_df['Target_Beli'] = (merged_df['Kwantitas'] > 0).astype(int)
        
        X = merged_df[['user_id', 'prod_id', 'Bulan', 'Qty_Bulan_Lalu']]
        y = merged_df['Target_Beli']

        if len(y.unique()) < 2:
            return {"status": "error", "pesan": "Pola data terlalu seragam. AI tidak bisa membedakan kondisi 'Beli' dan 'Tidak Beli'."}, 400

        model_rf = RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth, random_state=42)
        model_rf.fit(X, y)
        
        y_pred = model_rf.predict(X)
        from sklearn.metrics import accuracy_score, precision_score, recall_score
        acc = accuracy_score(y, y_pred)
        prec = precision_score(y, y_pred, zero_division=0)
        rec = recall_score(y, y_pred, zero_division=0)
        
        next_month = (df['Tanggal'].max().month % 12) + 1
        recent_month = df['Bulan'].max()
        recent_qty = agg_df[agg_df['Bulan'] == recent_month]
        
        pred_df = historical_user_prods.copy()
        pred_df['Bulan'] = next_month
        pred_df = pd.merge(pred_df, recent_qty[['user_id', 'prod_id', 'Kwantitas']], on=['user_id', 'prod_id'], how='left').fillna(0)
        pred_df.rename(columns={'Kwantitas': 'Qty_Bulan_Lalu'}, inplace=True)
        
        class_1_index = list(model_rf.classes_).index(1)
        probs = model_rf.predict_proba(pred_df[['user_id', 'prod_id', 'Bulan', 'Qty_Bulan_Lalu']])
        pred_df['Skor'] = probs[:, class_1_index]
        
        list_rekomendasi = []
        unique_users = df['user_id'].unique()
        
        for uid in unique_users:
            user_preds = pred_df[pred_df['user_id'] == uid].sort_values(by='Skor', ascending=False).head(3)
            nama_pelanggan = le_user.inverse_transform([uid])[0]
            prediksi_list = []
            
            for _, row in user_preds.iterrows():
                nama_produk = le_prod.inverse_transform([int(row['prod_id'])])[0]
                skor = round(row['Skor'] * 100, 1)
                prediksi_list.append({"produk": nama_produk, "skor": skor})
                
            list_rekomendasi.append({
                "pelanggan": nama_pelanggan,
                "prediksi": prediksi_list
            })

        return jsonify({
            "status": "success",
            "data": list_rekomendasi,
            "total_pelanggan": len(unique_users),
            "metrik": {
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2)
            }
        })

    except Exception as e:
        return {"status": "error", "pesan": str(e)}, 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)