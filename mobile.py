import io,json,base64,os
from pathlib import Path
from functools import lru_cache
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image,ImageOps
import numpy as np
import cv2
from severity import estimate
from guidance import describe
from threading import Lock
import time
LOCK = Lock()
ROOT=Path(__file__).resolve().parent
app=FastAPI(title='LeafCare Mobile')
@lru_cache(maxsize=1)
def load():
    import tensorflow as tf
    return tf.keras.models.load_model(ROOT/'models/leafcare.keras',compile=False),json.loads((ROOT/'models/classes.json').read_text())
@app.get('/api/health')
def health():
    return {'version':'5','model_present':all((ROOT/'models'/p).is_file() for p in ['leafcare.keras','classes.json'])}
@app.post('/api/predict')
def predict(file:UploadFile=File(...)):
    raw=file.file.read(8*1024*1024+1)
    if len(raw)>8*1024*1024: raise HTTPException(413,'Maximum image size is 8 MB')
    try:
        im=Image.open(io.BytesIO(raw))
        if im.width*im.height>24000000: raise ValueError()
        im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((768,768))
    except Exception: raise HTTPException(400,'Invalid or oversized image')
    if not health()['model_present']: raise HTTPException(503,'Model not trained. Run train.py first.')
    start=time.monotonic()
    rgb=np.asarray(im); x=cv2.resize(rgb,(224,224)).astype('float32')[None]
    with LOCK:
        model,classes=load()
        p=np.asarray(model(x,training=False))[0]
    if len(p)!=len(classes) or not np.isfinite(p).all():
        raise HTTPException(500,'Invalid model output or class mapping')
    i=int(p.argmax()); confidence=float(p[i]); label=classes[i]
    percent,_=estimate(rgb)
    return {'version':'5', 'label':label, 'candidate':label, 'uncertain':confidence<.75, **describe(label), 'analysis_seconds':round(time.monotonic()-start,2), 'confidence':confidence,'discolored_area':percent,'guidance':'Monitor growing conditions and inspect nearby plants. Consult an agricultural expert before treatment.','warning':'Experimental prediction; unsupported crops and non-leaf images may be misclassified. Color estimate is not validated severity.'}
app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='mobile')
