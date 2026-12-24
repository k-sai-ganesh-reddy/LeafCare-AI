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
from analytics import record, snapshot
from fastapi import Request
LOCK = Lock()
ROOT=Path(__file__).resolve().parent
app=FastAPI(title='LeafCare Mobile')
@app.middleware('http')
async def measure(request: Request, call_next):
    if request.url.path != '/api/predict' or request.method != 'POST':
        return await call_next(request)
    start = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers['X-Analysis-Seconds'] = str(round(time.monotonic()-start,3))
        return response
    finally:
        record(status, time.monotonic()-start)

@app.get('/api/metrics')
def metrics():
    return snapshot()

@lru_cache(maxsize=1)
def load():
    import tensorflow as tf
    classes = json.loads((ROOT/'models/classes.json').read_text())
    if os.getenv('LEAFCARE_TFLITE') == '1':
        interpreter = tf.lite.Interpreter(model_path=str(ROOT/'models/leafcare.tflite'), num_threads=1)
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
        if inp['dtype'] != np.float32 or out['dtype'] != np.float32:
            raise ValueError('Expected float32 input and output')
        def infer(x, training=False):
            interpreter.set_tensor(inp['index'], x)
            interpreter.invoke()
            return interpreter.get_tensor(out['index'])
        return infer, classes
    return tf.keras.models.load_model(ROOT/'models/leafcare.keras',compile=False), classes
@app.get('/api/health')
def health():
    return {'version':'9','model_present':all((ROOT/'models'/p).is_file() for p in ['leafcare.tflite' if os.getenv('LEAFCARE_TFLITE')=='1' else 'leafcare.keras','classes.json'])}
@app.post('/api/predict')
def predict(request:Request,file:UploadFile=File(...)):
    origin(request)
    email=identity(request)
    limit('scan:'+ (email or str(request.client.host)),20)
    limit('scan-global',60)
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
    result = {'version':'9', 'label':label, 'candidate':label, 'uncertain':confidence<.75, **describe(label), 'analysis_seconds':round(time.monotonic()-start,2), 'confidence':confidence,'discolored_area':percent,'guidance':'Monitor growing conditions and inspect nearby plants. Consult an agricultural expert before treatment.','warning':'Experimental prediction; unsupported crops and non-leaf images may be misclassified. Color estimate is not validated severity.'}
    if email: save_scan(email,result)
    return result
from accounts import router, init_db, identity, origin, limit, save_scan
app.router.add_event_handler("startup", init_db)
app.include_router(router)
app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='mobile')

