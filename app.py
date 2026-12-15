from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve

BASE = Path(__file__).resolve().parent
TEAM = pd.DataFrame({'Nama': ['Azili Hamdani Putra', 'Maulfi Mirza Maulana', 'Syaeful Anwar'], 'NIM': ['241011401717', '241011401714', '231011400675']})
TITLE = 'BreastCare Analytics'
IDENTITY = '05TPLE011 | Teknik Informatika | Universitas Pamulang'
st.set_page_config(page_title=TITLE, layout='wide')

def apply_css():
    # Gradasi menandai pengantar; kartu biru muda mengelompokkan angka penelitian.
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    .stApp {font-family: Inter, Arial, sans-serif; background:#f5f8fc; color:#0F172A;}
    [data-testid="stHeader"] {background:#0B3C7D;}
    [data-testid="stHeader"] button {color:white;}
    [data-testid="stSidebar"] {background:#0B3C7D;}
    [data-testid="stSidebar"] :is(p,h1,h2,h3,label,small,span) {color:#fff;}
    [data-testid="stSidebar"] [role="radiogroup"] label {padding:6px 0;}
    [data-testid="stMetric"] {background:#E8F1FC; border:1px solid #cbdcf0; border-radius:12px; padding:16px;}
    .bc-hero {background:linear-gradient(125deg,#0B3C7D,#1E6FD9); color:white; padding:clamp(20px,4vw,44px); border-radius:18px; border-left:6px solid #38BDF8; box-shadow:0 5px 18px #0b3c7d18;}
    .bc-hero h1,.bc-hero p {color:white; margin:0 0 12px; overflow-wrap:anywhere;}
    .bc-hero h1 {font-size:clamp(1.8rem,4vw,3rem);}
    .bc-card {background:white; border:1px solid #d5e2f2; border-radius:12px; padding:20px; margin:12px 0; box-shadow:0 3px 10px #0b3c7d0a; overflow-wrap:anywhere;}
    .bc-flow {list-style:none; padding-left:16px; border-left:3px solid #1E6FD9;}
    .bc-flow li {padding:8px 0;}
    button:focus-visible, input:focus-visible {outline:3px solid #38BDF8; outline-offset:2px;}
    @media(max-width:640px){.bc-card{padding:14px;} .bc-hero{padding:20px;} }
    </style>""", unsafe_allow_html=True)

apply_css()
@st.cache_resource
def load():
    return joblib.load(BASE/'models.pkl'), json.loads((BASE/'metrics.json').read_text()), pd.read_csv(BASE/'breast_cancer.csv'), pd.read_csv(BASE/'test_data.csv')
try:
    with st.spinner('Memuat data penelitian...'):
        models, info, df, test = load()
        model = models['SVM']
except Exception as exc:
    st.error(f'File penelitian gagal dimuat: {exc}. Ekspor ulang dari notebook.')
    st.stop()
features = list(model.feature_names_in_)
labels = {0:'Benign (B)', 1:'Malignant (M)'}

def predict(frame, model):
    if frame.empty:
        raise ValueError('CSV tidak memiliki baris data.')
    missing = set(features)-set(frame.columns)
    if missing:
        raise ValueError('Kolom belum lengkap: '+', '.join(sorted(missing)))
    x = frame[features].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(x.to_numpy()).all() or (x<0).any().any():
        raise ValueError('Semua fitur harus berupa angka terbatas dan tidak negatif.')
    return frame.assign(prediksi=pd.Series(model.predict(x), index=frame.index).map(labels))

st.sidebar.title(TITLE)
st.sidebar.caption('UAS Machine Learning | Kelompok 2')
menu = {'Pengantar': ['Home','Dataset','EDA'], 'Pengolahan & Model': ['Preprocessing','PCA','Optimasi SVM','Evaluasi'], 'Penerapan': ['Prediksi tunggal','Prediksi massal','About']}
names = {'Home':'Beranda','Dataset':'Tentang Dataset','EDA':'Eksplorasi Data (EDA)','Preprocessing':'Preprocessing','PCA':'Reduksi Dimensi (PCA)','Optimasi SVM':'Teknik Optimasi (SVM)','Evaluasi':'Pemodelan & Evaluasi','Prediksi tunggal':'Prediksi Satu Sampel','Prediksi massal':'Prediksi Massal (CSV)','About':'Kesimpulan & Saran'}
group = st.sidebar.radio('Bagian', list(menu))
page = st.sidebar.radio('Halaman', menu[group], format_func=lambda p:names[p])
st.sidebar.divider()
st.sidebar.caption(IDENTITY)
for row in TEAM.itertuples(index=False):
    st.sidebar.caption(f'{row.Nama} | {row.NIM}')
if page != 'Home':
    st.title(names[page])
if page=='Home':
    st.markdown('<section class="bc-hero"><h1>BreastCare Analytics</h1><p>Analisis Komparatif Empat Algoritma Machine Learning untuk Klasifikasi Tumor Payudara</p><p>Kanker payudara terjadi ketika sel tumbuh tidak terkendali. Studi ini mempelajari klasifikasi karakteristik tumor jinak (Benign) dan ganas (Malignant) berdasarkan dataset WDBC.</p></section>', unsafe_allow_html=True)
    st.subheader('01. Tim penyusun')
    st.table(TEAM)
    st.caption(IDENTITY)
    st.subheader('02. Ringkasan dataset')
    a,b,c=st.columns(3)
    a.metric('Jumlah sampel',len(df)); b.metric('Jumlah fitur',len(features)); c.metric('Jumlah kelas',df.diagnosis.nunique())
    counts=df.diagnosis.value_counts()
    a,b=st.columns(2)
    a.metric('Jinak (Benign)',int(counts.get('B',0))); b.metric('Ganas (Malignant)',int(counts.get('M',0)))
    st.bar_chart(counts.rename(index={'B':'Jinak','M':'Ganas'}),color='#1E6FD9')
    st.markdown('<div class="bc-card"><b>Jenis fitur</b><p>Mean: rata-rata pengukuran; standard error: galat baku; worst: ringkasan tiga nilai terbesar dari setiap karakteristik inti sel.</p></div>',unsafe_allow_html=True)
    st.subheader('03. Tentang proyek')
    st.write('Tujuan penelitian adalah membandingkan Logistic Regression, SVM, Decision Tree, dan Random Forest pada data WDBC. SVM menggunakan optimasi GridSearchCV dan PCA sebagai kandidat transformasi. Ruang lingkup terbatas pada data penelitian dan simulasi klasifikasi.')
    st.subheader('04. Masalah utama')
    st.write('Membedakan karakteristik tumor jinak dan ganas merupakan bagian penting dari penelitian deteksi dini. Deteksi dini dapat mendukung penanganan tepat waktu, tetapi hasil aplikasi ini bukan diagnosis medis.')
    st.subheader('05. Alur website')
    st.markdown('<ol class="bc-flow"><li>1. Beranda dan dataset</li><li>2. Eksplorasi data</li><li>3. Preprocessing</li><li>4. PCA dan optimasi SVM</li><li>5. Pemodelan dan evaluasi</li><li>6. Simulasi prediksi tunggal atau massal</li></ol>',unsafe_allow_html=True)
    st.subheader('06. Hasil utama')
    comparison=pd.DataFrame(info['comparison']).T
    st.dataframe(comparison.style.format('{:.2%}'))
    st.bar_chart(comparison['Accuracy'].rename('Akurasi'),color='#1E6FD9')
    best=comparison['Accuracy'].idxmax()
    st.info(f"Akurasi data uji tertinggi: {best}, {comparison.loc[best,'Accuracy']:.2%}. Perbandingan ini bersifat deskriptif pada data uji; model dapat dipilih pada halaman prediksi.")
    st.caption('Proyek akademik, bukan alat diagnosis medis.')
elif page=='Dataset':
    st.dataframe(df)
    st.download_button('Unduh dataset CSV', df.to_csv(index=False), 'breast_cancer.csv')
elif page=='EDA':
    st.write('Nilai kosong:', int(df.isna().sum().sum()), '| Duplikat:', int(df.duplicated().sum()))
    st.dataframe(df.describe())
    feature = st.selectbox('Fitur', features)
    st.bar_chart(pd.cut(df[feature], bins=15).value_counts(sort=False).rename_axis('Interval').reset_index(name='Jumlah').assign(Interval=lambda x:x.Interval.astype(str)).set_index('Interval'))
    st.dataframe(df[features].corr())
elif page=='Preprocessing':
    st.write('Pembagian stratifikasi 70:30, imputasi median, StandardScaler. Transformasi dipelajari hanya dari data training.')
    st.write('Training:',info['train_size'],'Testing:',info['test_size'])
    st.code(str(model))
elif page=='PCA':
    st.metric('Komponen untuk 95% variansi', info['pca_95_components'])
    st.line_chart(pd.DataFrame({'Variansi kumulatif':np.cumsum(info['variance'])},index=range(1,len(info['variance'])+1)))
    pca=pd.read_csv(BASE/'pca_data.csv'); st.scatter_chart(pca,x='PC1',y='PC2',color='diagnosis')
elif page=='Optimasi SVM':
    st.write(info['best_params']); st.metric('F1 cross-validation terbaik',f"{info['best_cv_f1']:.2%}")
    st.dataframe(pd.read_csv(BASE/'cv_results.csv'))
elif page=='Evaluasi':
    comparison = pd.DataFrame(info['comparison']).T
    st.dataframe(comparison.style.format('{:.2%}'))
    st.bar_chart(comparison['Accuracy'], color='#1E6FD9')
    model = models[st.selectbox('Algoritma untuk evaluasi detail', list(models))]
    y=test.diagnosis; x=test[features]; pred=model.predict(x)
    st.subheader('Confusion matrix'); st.table(pd.DataFrame(confusion_matrix(y,pred,labels=[0,1]),index=['Aktual B','Aktual M'],columns=['Prediksi B','Prediksi M']))
    fpr,tpr,_=roc_curve(y,model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:,1]); st.line_chart(pd.DataFrame({'TPR':tpr},index=fpr))
elif page=='Prediksi tunggal':
    st.caption('Contoh penelitian, bukan alat diagnosis medis.')
    model = models[st.selectbox('Algoritma', list(models))]
    sample=st.selectbox('Contoh data uji',range(len(test)))
    with st.form(f'prediksi_{sample}'):
        values={f:st.number_input(f,min_value=0.0,value=float(test.iloc[sample][f]),format='%.6f') for f in features}
        if st.form_submit_button('Jalankan prediksi'):
            st.write(predict(pd.DataFrame([values]), model).prediksi.iloc[0])
elif page=='Prediksi massal':
    st.caption('Gunakan data penelitian tanpa identitas pasien. Hasil bukan diagnosis medis.')
    st.download_button('Unduh contoh format CSV',test[features].head(5).to_csv(index=False),'contoh.csv')
    model = models[st.selectbox('Algoritma', list(models))]
    upload=st.file_uploader('Unggah CSV dengan 30 fitur',type='csv')
    if upload is None:
        st.info('Unggah CSV untuk memulai prediksi.')
    else:
        try:
            with st.spinner('Memproses CSV...'):
                result=predict(pd.read_csv(upload), model)
            st.dataframe(result); st.download_button('Unduh hasil prediksi',result.to_csv(index=False),'hasil_prediksi.csv')
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            st.error(str(exc))
else:
    st.subheader('Disusun oleh Kelompok 2'); st.table(TEAM); st.caption(IDENTITY)
    comparison = pd.DataFrame(info['comparison']).T
    best = comparison['Accuracy'].idxmax()
    st.write(f'Kesimpulan: {best} memiliki akurasi data uji tertinggi ({comparison.loc[best, "Accuracy"]:.2%}). Saran: evaluasi pada data independen yang lebih beragam.')
    st.write('Proyek UAS Machine Learning. Dataset: Breast Cancer Wisconsin Diagnostic (UCI).')
    st.markdown('[Sumber dataset UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)')
    st.caption('Aplikasi untuk pembelajaran, bukan diagnosis medis.')
