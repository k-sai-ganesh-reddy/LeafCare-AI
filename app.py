import json, sqlite3, hashlib, secrets, hmac, io
from pathlib import Path
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
from PIL import Image, ImageOps
import requests
from severity import estimate
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='LeafCare AI',page_icon='🌿',layout='wide')
def db():
    c=sqlite3.connect(ROOT/'leafcare.db'); c.execute('CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, salt TEXT, password TEXT)'); c.execute('CREATE TABLE IF NOT EXISTS history (user TEXT, disease TEXT, confidence REAL, created TEXT DEFAULT CURRENT_TIMESTAMP)'); return c
def digest(p,s): return hashlib.pbkdf2_hmac('sha256',p.encode(),bytes.fromhex(s),600000).hex()
@st.cache_resource
def model_data(): return tf.keras.models.load_model(ROOT/'models/leafcare.keras'),json.loads((ROOT/'models/classes.json').read_text())
def heatmap(model,x):
    base=next(l for l in model.layers if isinstance(l,tf.keras.Model) and 'efficientnet' in l.name)
    probe=tf.keras.Model(base.input,base.output)
    with tf.GradientTape() as tape:
        f=probe(x,training=False); tape.watch(f); z=f
        for layer in model.layers[model.layers.index(base)+1:]: z=layer(z,training=False)
        score=z[:,tf.argmax(z[0])]
    g=tape.gradient(score,f); h=tf.reduce_sum(f[0]*tf.reduce_mean(g,axis=(0,1,2)),axis=-1); h=tf.maximum(h,0); return (h/(tf.reduce_max(h)+1e-8)).numpy()
st.title('🌿 LeafCare AI')
if 'user' not in st.session_state:
    mode=st.radio('Account',['Login','Register']); name=st.text_input('Username'); pw=st.text_input('Password',type='password')
    if st.button(mode):
        with db() as c:
            if mode=='Register':
                if not name.strip() or len(pw)<8: st.error('Enter a username and at least 8 password characters.')
                else:
                    s=secrets.token_hex(16)
                    try: c.execute('INSERT INTO users VALUES (?,?,?)',(name,s,digest(pw,s))); st.success('Account created. Select Login.')
                    except sqlite3.IntegrityError: st.error('Username already exists.')
            else:
                r=c.execute('SELECT salt,password FROM users WHERE name=?',(name,)).fetchone()
                if r and hmac.compare_digest(digest(pw,r[0]),r[1]): st.session_state.user=name; st.rerun()
                else: st.error('Invalid credentials')
    st.stop()
if st.sidebar.button('Logout'): st.session_state.clear(); st.rerun()
page=st.sidebar.radio('Navigation',['Detection','History & analytics','AI assistant'])
if page=='Detection':
    source=st.radio('Image source',['Upload','Camera']); file=st.file_uploader('Leaf image',type=['jpg','jpeg','png']) if source=='Upload' else st.camera_input('Capture leaf')
    if file:
        try: img=ImageOps.exif_transpose(Image.open(file)).convert('RGB'); img.thumbnail((1600,1600))
        except Exception: st.error('Invalid image'); st.stop()
        st.image(img,width=350)
        if st.button('Analyze leaf'):
            if not (ROOT/'models/leafcare.keras').exists(): st.error('Train the model first: python train.py'); st.stop()
            model,classes=model_data(); rgb=np.asarray(img); x=cv2.resize(rgb,(224,224)).astype('float32')[None]; p=model.predict(x,verbose=0)[0]; i=int(p.argmax()); label=classes[i]; confidence=float(p[i]); st.subheader(label.replace('___',' — ').replace('_',' ')); st.metric('Model confidence',f'{confidence:.1%}')
            if confidence<.75: st.warning('Uncertain prediction. Obtain a clearer image or expert assessment.')
            h=heatmap(model,x); h=cv2.resize(h,(rgb.shape[1],rgb.shape[0])); colored=cv2.cvtColor(cv2.applyColorMap(np.uint8(h*255),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB); st.image(cv2.addWeighted(rgb,.65,colored,.35,0),caption='Grad-CAM: influential regions, not measured disease severity')
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); mask=cv2.inRange(hsv,np.array([10,40,30]),np.array([90,255,255])); st.image(mask,caption='Illustrative color segmentation (not a validated lesion mask)')
            percent, lesion = estimate(rgb)
            if percent is not None:
                st.metric('Estimated yellow/brown area',f'{percent:.1f}%')
                st.image(lesion,caption='Candidate discolored pixels')
                st.caption('Experimental color proxy only; use a single leaf on a plain background. Not validated disease severity.')
            advice='Monitor the plant and maintain suitable growing conditions.' if 'healthy' in label.lower() else 'Inspect nearby plants, avoid spreading contaminated material, and consult a local agricultural expert before treatment.'
            st.info(advice); report=f'Prediction: {label}\nConfidence: {confidence:.1%}\nGuidance: {advice}\nNot a confirmed diagnosis.'; st.download_button('Download report',report,'leaf-report.txt')
            with db() as c: c.execute('INSERT INTO history(user,disease,confidence) VALUES (?,?,?)',(st.session_state.user,label,confidence))
elif page=='History & analytics':
    with db() as c: d=pd.read_sql_query('SELECT disease,confidence,created FROM history WHERE user=? ORDER BY created DESC',c,params=(st.session_state.user,))
    st.dataframe(d); st.download_button('Export CSV',d.to_csv(index=False),'history.csv');
    if not d.empty: st.bar_chart(d.disease.value_counts())
else:
    q=st.text_area('Ask about plant care'); m=st.text_input('Installed Ollama model','gemma3:4b')
    if st.button('Ask AI') and q:
        try:
            r=requests.post('http://localhost:11434/api/generate',json={'model':m,'prompt':'Give cautious general plant care guidance. Do not prescribe pesticide doses. Question: '+q,'stream':False},timeout=120); r.raise_for_status(); st.write(r.json()['response'])
        except requests.RequestException: st.error('Start Ollama locally and install the selected model.')
