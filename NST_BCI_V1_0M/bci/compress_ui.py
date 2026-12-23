import numpy as np,pandas as pd,streamlit as st
from .data import synthetic,imported,TASKS,fingerprint,audit
from .compress import MODES,fit
from .compress_rtl import compile_model,training_bundle
def panel():
    st.header('BCI hardware-aware compression lab')
    st.caption('Offline synthetic or authorized public data. Exported CNN consumes INT8 block means, not live EEG.')
    task=st.selectbox('Compression task',TASKS,key='cmp_task')
    seed=int(st.number_input('Compression seed',0,100000,42,key='cmp_seed'))
    source=st.radio('Compression dataset',['Synthetic trials','Authorized grouped NPZ'],key='cmp_src')
    try:
        if source=='Synthetic trials':r=synthetic(task,seed,st.slider('Compression subjects',6,30,12,key='cmp_subjects'))
        else:
            f=st.file_uploader('Compression EEG NPZ',type=['npz'],key='cmp_file')
            fs=st.number_input('Compression sample rate',64.,1024.,128.,key='cmp_fs')
            ch=st.text_input('Compression channel names','C3,Cz,C4,Pz,O1,Oz,O2,Fz',key='cmp_ch',max_chars=512)
            url=st.text_input('Compression source URL',key='cmp_url',max_chars=512);lic=st.text_input('Compression usage permission',key='cmp_lic',max_chars=512)
            yes=st.checkbox('Authorized nonidentifying public recordings grouped by subject',key='cmp_yes')
            if not yes or not f:st.session_state.pop('cmp_result',None);return
            r=imported(f.getvalue(),fs,[v.strip() for v in ch.split(',')],url,lic,task,yes,seed)
        mode=st.selectbox('Compression method',MODES,key='cmp_mode');epochs=st.slider('Compression training epochs',1,12,10,key='cmp_epochs')
        identity=(fingerprint(r),mode,epochs,seed)
    except Exception as e:st.session_state.pop('cmp_result',None);st.error(str(e));return
    with st.expander('Compression split audit'):st.json(audit(r))
    if st.button('Train and compile BCI CNN',type='primary',key='cmp_train'):
        st.session_state.pop('cmp_result',None)
        try:
            with st.spinner('Training and checking integer reference'):
                z=fit(r,mode,epochs,seed);b,m,s,t=compile_model(z,r)
            st.session_state['cmp_result']=(identity,z,b,m,s,training_bundle(z,r,m,s,t))
        except Exception as e:st.error(str(e))
    v=st.session_state.get('cmp_result')
    if v and v[0]!=identity:st.session_state.pop('cmp_result',None);v=None
    if v:
        _,z,b,m,s,training=v
        a,bcol,c=st.columns(3);a.metric('Compression float accuracy',f"{m['full_float_accuracy']:.1%}");bcol.metric('INT8 accuracy',f"{m['full_fixed_accuracy']:.1%}");c.metric('Class agreement',f"{m['full_agreement']:.1%}")
        st.dataframe(pd.DataFrame(z.history));st.json({k:m[k] for k in ('instructions','ram_words','constants','engine_cycles_after_start','logical_storage_bits','ideal_18k_bram_lower_bound','acc_bound')})
        st.caption('Logical storage estimate only; mapping may use more memory/LUTs. Unstructured pruning does not shrink the dense schedule.')
        st.download_button('Download generated CNN RTL, golden vectors and board demo',b,'bci_cnn_fpga.zip',key='cmp_export')
        st.download_button('Download trained weights and full integer golden',training,'bci_cnn_training.zip',key='cmp_weights')
        st.warning('Run local trusted HDL verification. No FPGA synthesis or physical-device checks in the IDE.')
    if st.button('Clear compression result',key='cmp_clear'):st.session_state.pop('cmp_result',None);st.rerun()
