import numpy as np,pandas as pd,streamlit as st
from .data import TASKS,synthetic,imported,audit,fingerprint
from .classical import MODELS,run
from .classical_export import pack
def panel():
    st.header('BCI classical signal-processing lab')
    st.caption('Offline model development. Synthetic fixtures or authorized nonidentifying public recordings only.')
    task=st.selectbox('Classical BCI task',TASKS,key='cl_task')
    source=st.radio('Classical dataset source',['Synthetic trials','Authorized grouped NPZ'],key='cl_src')
    seed=int(st.number_input('Classical seed',0,100000,42,key='cl_seed'))
    try:
        if source=='Synthetic trials':
            r=synthetic(task,seed,st.slider('Classical subjects',6,30,12,key='cl_subjects'))
        else:
            f=st.file_uploader('Grouped raw trials (x, y, groups)',type=['npz'],key='cl_file')
            fs=st.number_input('Sample rate',64.,1024.,128.,key='cl_fs')
            ch=st.text_input('Comma-separated channel names','C3,Cz,C4,Pz,O1,Oz,O2,Fz',max_chars=512,key='cl_ch')
            url=st.text_input('Public HTTPS dataset source',max_chars=512,key='cl_url')
            lic=st.text_input('Usage permission',max_chars=512,key='cl_lic')
            yes=st.checkbox('Authorized, nonidentifying public recordings; groups are independent subjects',key='cl_yes')
            if not f or not yes:st.session_state.pop('cl_result',None);return
            r=imported(f.getvalue(),fs,[x.strip() for x in ch.split(',')],url,lic,task,True,seed)
        model=st.selectbox('Classical model',MODELS[task],key='cl_model')
        freq=None
        if model=='Reference CCA' and source!='Synthetic trials':
            labels=np.unique(r.data.y).tolist()
            s=st.text_input('Reference frequencies (Hz), ordered by classes '+', '.join(labels),key='cl_freq',max_chars=256)
            if not s:st.session_state.pop('cl_result',None);return
            freq=[float(x) for x in s.split(',')]
        identity=(fingerprint(r),model,seed,tuple(freq or []))
    except Exception as e:st.session_state.pop('cl_result',None);st.error(str(e));return
    with st.expander('Dataset split audit'):st.json(audit(r))
    if st.button('Fit and evaluate classical model',key='cl_train',type='primary'):
        st.session_state.pop('cl_result',None)
        try:
            z=run(r,model,seed,freq);blob,meta=pack(z,r)
            st.session_state['cl_result']=(identity,z,blob,meta)
        except Exception as e:st.error(str(e))
    saved=st.session_state.get('cl_result')
    if saved and saved[0]!=identity:st.session_state.pop('cl_result',None);saved=None
    if saved:
        _,z,blob,meta=saved
        a,b,c=st.columns(3);a.metric('Classical test accuracy',f"{z.metrics['accuracy']:.1%}");b.metric('Balanced accuracy',f"{z.metrics['balanced_accuracy']:.1%}");c.metric('Macro F1',f"{z.metrics['macro_f1']:.3f}")
        st.caption('Validation configuration selection (test split not used)')
        st.dataframe(pd.DataFrame(z.trials));st.write('Selected setting:',z.config['setting'])
        st.caption('Training-only grouped CV diagnostic; not an independently selected-model estimate')
        st.dataframe(pd.DataFrame(z.cv))
        st.caption('Held-out confusion matrix')
        st.dataframe(pd.DataFrame(z.metrics['confusion'],index=z.config['labels'],columns=z.config['labels']))
        if 'spatial_filters' in z.arrays:
            st.caption('First band spatial filter weights (not anatomical source maps)')
            st.dataframe(pd.DataFrame(z.arrays['spatial_filters'][0],columns=r.channels))
        st.download_button('Export classical model and golden scores',blob,'classical_bci_model.zip',key='cl_export')
        st.caption(f"CPU replay maximum error {meta['replay_max_abs_error']:.3g}. No hardware or clinical validation.")
    if st.button('Clear classical result',key='cl_clear'):st.session_state.pop('cl_result',None);st.rerun()
