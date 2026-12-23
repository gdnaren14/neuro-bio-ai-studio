from dataclasses import asdict
import importlib.util
import numpy as np,pandas as pd,streamlit as st
from .snn_lab import Config,fit,forward,integer,LABELS
from .snn_export import export,PROFILES
def panel():
    st.header('EEG spiking neural network designer')
    st.caption('Synthetic research only. Select a supported topology and encoding. No live EEG or vendor device access.')
    a,b,c=st.columns(3)
    with a:
        enc=st.selectbox('Spike encoder',['rate','delta'],key='snn_enc')
        hidden=st.selectbox('LIF neurons',[4,8,16],index=1,key='snn_hidden')
    with b:
        decay=st.slider('Membrane decay',.5,.98,.85,.01,key='snn_decay')
        threshold=st.slider('Firing threshold',.5,2.,1.,.05,key='snn_threshold')
    with c:
        epochs=st.slider('Epochs',1,20,20,key='snn_epochs')
        seed=int(st.number_input('Seed',0,100000,42,key='snn_seed'))
    cfg=Config(hidden,decay,threshold,enc,epochs,seed)
    st.graphviz_chart(f'digraph G {{ rankdir=LR; EEG [label="8 × 128 EEG"]; E [label="{enc} encoding: 16 × 32"]; H [label="{hidden} LIF neurons"]; C [label="3 classes"]; EEG -> E -> H -> C; }}')
    choices=['surrogate','ANN conversion']
    if importlib.util.find_spec('torch'):choices.append('PyTorch surrogate')
    method=st.selectbox('Training algorithm',choices,key='snn_method')
    ident=(cfg,method)
    if st.button('Train SNN',type='primary',key='snn_train'):
        st.session_state.pop('snn_result',None)
        try:
            from studio.cloud import training_slot,memory_check
            with training_slot(),st.spinner('Training on grouped synthetic windows'):
                memory_check();r=fit(cfg,method=method);blob,meta=export(r);memory_check()
                st.session_state['snn_result']=(ident,r,blob,meta)
        except Exception as e:st.error(str(e))
    old=st.session_state.get('snn_result')
    if old and old[0]!=ident:st.session_state.pop('snn_result');old=None
    if old:
        _,r,blob,m=old;te=r['split']['test']
        c1,c2,c3=st.columns(3);c1.metric('Float held-out accuracy',f"{r['metrics']['float_accuracy']:.1%}");c2.metric('Fixed-point accuracy',f"{r['metrics']['integer_accuracy']:.1%}");c3.metric('Prediction agreement',f"{r['metrics']['agreement']:.1%}")
        if r['history']:st.line_chart(pd.DataFrame(r['history']).set_index('epoch')[['train_loss','validation_loss']])
        i=st.selectbox('Held-out synthetic window',te.tolist(),key='snn_trial')
        score,z,mem=integer(r['x'][i:i+1],r['quant'])
        st.image(np.uint8(r['x'][i].T*255),caption='Input event raster (channels × ticks)',width=480)
        st.image(np.uint8(z[0].T*255),caption='Hidden spike raster (neurons × ticks)',width=480)
        st.line_chart(pd.DataFrame(mem[0],columns=[f'LIF {j}' for j in range(hidden)]))
        st.dataframe(pd.DataFrame({'class':LABELS,'integer score':score[0]}),hide_index=True)
        s,_,_=integer(r['x'][te],r['quant']);conf=np.zeros((3,3),int);np.add.at(conf,(r['y'][te],s.argmax(1)),1)
        st.dataframe(pd.DataFrame(conf,index=LABELS,columns=LABELS))
        st.json(m)
        st.download_button('Download SNN model and FPGA package',blob,'bci_snn_model.zip',key='snn_export')
    st.subheader('Neuromorphic hardware handoff profiles')
    st.dataframe(pd.DataFrame(PROFILES,columns=['Target','Workflow','Status']),hide_index=True)
    st.warning('SNN export is a local FPGA candidate. Vendor conversions, hardware synthesis and physical chip execution are not verified.')
