import argparse,json,time
from pathlib import Path
import numpy as np, cv2, tensorflow as tf
from PIL import Image,ImageOps
p=argparse.ArgumentParser(); p.add_argument('images',type=Path); a=p.parse_args(); root=Path(__file__).resolve().parent/'models'
classes=json.loads((root/'classes.json').read_text()); model=tf.keras.models.load_model(root/'leafcare.keras',compile=False); lite=tf.lite.Interpreter(model_path=str(root/'leafcare.tflite'),num_threads=1); lite.allocate_tensors(); inp=lite.get_input_details()[0]; out=lite.get_output_details()[0]; rows=[]
for path in sorted(a.images.rglob('*')):
    if path.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}: continue
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((768,768)); x=cv2.resize(np.asarray(im),(224,224)).astype('float32')[None]
    t=time.perf_counter(); y=np.asarray(model(x,training=False))[0]; kt=time.perf_counter()-t
    t=time.perf_counter(); lite.set_tensor(inp['index'],x); lite.invoke(); z=lite.get_tensor(out['index'])[0]; lt=time.perf_counter()-t
    rows.append({'image':str(path),'keras':classes[int(y.argmax())],'tflite':classes[int(z.argmax())],'keras_seconds':kt,'tflite_seconds':lt,'max_score_difference':float(np.max(np.abs(y-z)))})
if not rows: raise SystemExit('No images found')
report={'agreement':sum(r['keras']==r['tflite'] for r in rows)/len(rows),'rows':rows}; Path('model-comparison.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
