from pathlib import Path
import numpy as np,pandas as pd,streamlit as st
from .data import TASKS,synthetic,imported,audit,fingerprint
from .deep_models import MODELS
from .deep_train import run,calibration
from .deep_export import pack
def panel():
    st.header('Advanced BCI neural network lab')
    st.caption('Offline research with synthetic or authorized public recordings. No clinical or live device use.')
    task=st.selectbox('Advanced BCI task',TASKS,key='deep_task')
    src=st.radio('Advanced EEG source',['Synthetic trials','Authorized grouped NPZ'],key='deep_src')
    seed=int(st.number_input('Advanced seed',0,100000,42,key='deep_seed'))
    try:
        if src=='Synthetic trials':r=synthetic(task,seed,st.slider('Advanced subjects',6,30,12,key='deep_subjects'))
        else:
            f=st.file_uploader('Advanced raw grouped NPZ',type=['npz'],key='deep_file')
            fs=st.number_input('Advanced sampling rate',64.,1024.,128.,key='deep_fs')
            ch=st.text_input('Advanced channel names','C3,Cz,C4,Pz,O1,Oz,O2,Fz',max_chars=512,key='deep_ch')
            url=st.text_input('Advanced public source URL',max_chars=512,key='deep_url')
            lic=st.text_input('Advanced data usage permission',max_chars=512,key='deep_lic')
            yes=st.checkbox('Authorized public nonidentifying recordings with subject groups',key='deep_yes')
            if not f or not yes:st.session_state.pop('deep_result',None);return
            r=imported(f.getvalue(),fs,[v.strip() for v in ch.split(',')],url,lic,task,yes,seed)
        name=st.selectbox('Advanced architecture',MODELS,key='deep_model')
        w=st.selectbox('Advanced width',[8,16,32],index=1,key='deep_width',disabled=name=='Custom CNN')
        layers=None
        if name=='Custom CNN':
            count=st.slider('Custom convolution blocks',1,4,2,key='deep_blocks');layers=[]
            for i in range(count):
                with st.expander(f'Conv block {i+1}',expanded=True):
                    a,b,c,d=st.columns(4)
                    layers.append(dict(width=a.selectbox('Filters',[8,16,32],key=f'dw{i}'),kernel=b.selectbox('Kernel',[3,5,7,9],key=f'dk{i}'),pool=c.selectbox('Avg pooling',[1,2],index=1,key=f'dp{i}'),activation=d.selectbox('Activation',['ReLU','ELU','GELU'],key=f'da{i}')))
        ep=st.slider('Advanced epochs',1,12,6,key='deep_epochs')
        lr=st.selectbox('Advanced learning rate',[.001,.003,.01],index=1,key='deep_lr')
        tune=st.checkbox('Validation-only learning-rate search (3 trials)',key='deep_tune')
        export=st.checkbox('Verify ONNX CPU export',True,key='deep_onnx')
        identity=(fingerprint(r),name,w,ep,lr,tune,export,str(layers),seed)
    except Exception as e:st.session_state.pop('deep_result',None);st.error(str(e));return
    with st.expander('Advanced split audit'):st.json(audit(r))
    if st.button('Train advanced BCI',type='primary',key='deep_train'):
        st.session_state.pop('deep_result',None);st.session_state.pop('deep_calibration',None)
        try:
            with st.spinner('Training and checking model export'):
                z=run(r,name,w,ep,lr,seed,layers,tune);blob,meta=pack(z,r,export)
            st.session_state['deep_result']=(identity,z,blob,meta)
        except Exception as e:st.error(str(e))
    saved=st.session_state.get('deep_result')
    if saved and saved[0]!=identity:
        st.session_state.pop('deep_result',None);st.session_state.pop('deep_calibration',None);saved=None
    if saved:
        _,z,blob,meta=saved
        a,b,c=st.columns(3);a.metric('Advanced test accuracy',f"{z.metrics['accuracy']:.1%}");b.metric('Advanced macro F1',f"{z.metrics['macro_f1']:.3f}");c.metric('Model parameters',meta['parameters'])
        st.line_chart(pd.DataFrame(z.history).set_index('epoch'));st.dataframe(pd.DataFrame(z.trials))
        st.dataframe(pd.DataFrame(z.metrics['confusion'],index=z.config['labels'],columns=z.config['labels']))
        st.json(meta['onnx']);st.download_button('Advanced model and golden data',blob,'advanced_bci.zip',key='deep_export')
        if src=='Synthetic trials' and st.button('Run offline subject calibration demonstration',key='deep_cal'):
            try:st.session_state['deep_calibration']=calibration(r,z)
            except Exception as e:st.error(str(e))
        if 'deep_calibration' in st.session_state:st.json(st.session_state['deep_calibration'])
    with st.expander('Archived synthetic model comparison'):
        base=Path(__file__).resolve().parents[1]/'reports'
        p=base/'deep_bci_experiments.csv'
        if p.exists():
            df=pd.read_csv(p);st.dataframe(df);st.bar_chart(df[df.task==task].set_index('model')['accuracy'])
        p=base/'classical_bci_experiments.csv'
        if p.exists():st.dataframe(pd.read_csv(p))
        st.caption('Historical runs, separate model configurations; synthetic only. Do not tune on test results.')
    if st.button('Clear advanced result',key='deep_clear'):
        st.session_state.pop('deep_result',None);st.session_state.pop('deep_calibration',None);st.rerun()
