"""Train and evaluate a binary MobileNetV2 classifier on Cats vs Dogs."""
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--fine-epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    out = ROOT/'models'; out.mkdir(exist_ok=True)
    reports = ROOT/'reports'; reports.mkdir(exist_ok=True)
    sets, info = tfds.load('cats_vs_dogs:4.0.1', split=['train[:80%]','train[80%:90%]','train[90%:]'], as_supervised=True, with_info=True)
    assert info.features['label'].names == ['cat','dog'], 'Unexpected label order'
    def resize(x,y): return tf.image.resize(x,(224,224)), tf.cast(y,tf.float32)
    def pipeline(ds, training=False):
        if training: ds=ds.shuffle(2048,seed=42)
        return ds.map(resize,num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    train, val, test = [pipeline(ds,i==0) for i,ds in enumerate(sets)]
    base = tf.keras.applications.MobileNetV2(include_top=False,weights='imagenet',input_shape=(224,224,3))
    base.trainable=False
    inputs=tf.keras.Input((224,224,3))
    x=tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal'),tf.keras.layers.RandomRotation(.08),tf.keras.layers.RandomZoom(.1)])(inputs)
    x=tf.keras.layers.Rescaling(1/127.5,offset=-1)(x)
    x=base(x,training=False)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(.25)(x)
    outputs=tf.keras.layers.Dense(1,activation='sigmoid')(x)
    model=tf.keras.Model(inputs,outputs)
    def fit(epochs, lr):
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),loss='binary_crossentropy',metrics=['accuracy',tf.keras.metrics.AUC(name='auc')])
        return model.fit(train,validation_data=val,epochs=epochs,callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=2,restore_best_weights=True)]).history
    h1=fit(args.epochs,1e-3)
    best=model.get_weights(); best_loss=model.evaluate(val,verbose=0)[0]
    h2={}
    if args.fine_epochs:
        base.trainable=True
        for layer in base.layers[:-30]: layer.trainable=False
        for layer in base.layers:
            if isinstance(layer,tf.keras.layers.BatchNormalization): layer.trainable=False
        h2=fit(args.fine_epochs,1e-5)
        if model.evaluate(val,verbose=0)[0] > best_loss: model.set_weights(best)
    model.save(out/'pet_classifier.keras')
    y=np.concatenate([labels.numpy() for _,labels in test]).astype(int)
    p=model.predict(test,verbose=1).ravel(); pred=(p>=.5).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1])
    result={'classification_report':classification_report(y,pred,labels=[0,1],target_names=['Cat','Dog'],output_dict=True,zero_division=0),'confusion_matrix':cm.tolist(),'roc_auc':float(roc_auc_score(y,p)),'test_size':len(y),'history':{'frozen':h1,'fine_tuning':h2}}
    (reports/'metrics.json').write_text(json.dumps(result,indent=2))
    fig,ax=plt.subplots(); im=ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Cat','Dog'],yticklabels=['Cat','Dog'],xlabel='Predicted',ylabel='Actual',title='Held-out test confusion matrix')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.colorbar(im); fig.tight_layout(); fig.savefig(reports/'confusion_matrix.png'); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(h1['loss']+h2.get('loss',[]),label='Training'); ax.plot(h1['val_loss']+h2.get('val_loss',[]),label='Validation'); ax.set(xlabel='Epoch (zero-based)',ylabel='Loss',title='Learning curves'); ax.legend(); fig.tight_layout(); fig.savefig(reports/'learning_curves.png'); plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2))
if __name__=='__main__': main()
