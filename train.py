import json
from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dataset'
OUT=ROOT/'models'; OUT.mkdir(exist_ok=True)
classes=sorted(p.name for p in DATA.iterdir() if p.is_dir())
paths=[]; labels=[]
for i,c in enumerate(classes):
    for p in (DATA/c).rglob('*'):
        if p.suffix.lower() in {'.jpg','.jpeg','.png'}: paths.append(str(p)); labels.append(i)
if len(classes)<2: raise ValueError('Provide at least two class folders')
a,b,y,z=train_test_split(paths,labels,test_size=.3,stratify=labels,random_state=42)
v,t,yv,yt=train_test_split(b,z,test_size=.5,stratify=z,random_state=42)
def load(p,y):
    x=tf.io.decode_image(tf.io.read_file(p),channels=3,expand_animations=False)
    return tf.image.resize(x,[224,224]),y
def ds(p,y,shuffle=False):
    d=tf.data.Dataset.from_tensor_slices((p,y))
    if shuffle: d=d.shuffle(len(p),seed=42)
    return d.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
base=tf.keras.applications.EfficientNetB0(include_top=False,weights='imagenet',input_shape=(224,224,3)); base.trainable=False
inp=tf.keras.Input((224,224,3)); x=tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal'),tf.keras.layers.RandomRotation(.1),tf.keras.layers.RandomZoom(.1)])(inp)
x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dropout(.3)(x); out=tf.keras.layers.Dense(len(classes),activation='softmax')(x)
model=tf.keras.Model(inp,out); model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(ds(a,y,True),validation_data=ds(v,yv),epochs=15,callbacks=[tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)])
base.trainable=True
for layer in base.layers[:-20]: layer.trainable=False
for layer in base.layers:
    if isinstance(layer,tf.keras.layers.BatchNormalization): layer.trainable=False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(ds(a,y,True),validation_data=ds(v,yv),epochs=5,callbacks=[tf.keras.callbacks.EarlyStopping(patience=2,restore_best_weights=True)])
model.save(OUT/'leafcare.keras'); (OUT/'classes.json').write_text(json.dumps(classes))
pred=model.predict(ds(t,yt)).argmax(axis=1)
(OUT/'evaluation.json').write_text(json.dumps({'report':classification_report(yt,pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(yt,pred,labels=list(range(len(classes)))).tolist()},indent=2))
