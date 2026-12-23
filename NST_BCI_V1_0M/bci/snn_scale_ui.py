from dataclasses import replace
import numpy as np,pandas as pd,streamlit as st
from .snn_scale import Config,fit,dense,estimate
from .snn_scale_export import export
from .snn_lab import LABELS
def panel():
    st.header('Scalable neuromorphic SNN designer')
    st.caption('Synthetic research only · NumPy surrogate gradient · compile-time FPGA model')
    a,b,c=st.columns(3)
    with a:
        h=st.selectbox('Neurons per layer',[8,16,32],1,key='scale_h')
        l=st.selectbox('Hidden layers',[1,2],1,key='scale_l')
    with b:
        p=st.selectbox('Parallel lanes',[1,2,4,8],2,key='scale_p')
        conn=st.selectbox('Connectivity',['dense','sparse50','block'],1,key='scale_conn')
    with c:
        enc=st.selectbox('Encoding',['rate','delta'],key='scale_enc')
        epochs=st.slider('Training epochs',1,24,16,key='scale_epochs')
    cfg=Config(h,l,p,conn,enc,epochs)
    st.graphviz_chart('digraph G {rankdir=LR; input [label="16 event channels"];'+''.join(f' n{i} [label="{h} LIF / {p} lanes"];' for i in range(l))+' output [label="3 classes"]; input -> '+' -> '.join(f'n{i}' for i in range(l))+' -> output;}')
    if st.button('Train and generate scalable model',key='scale_train',type='primary'):
        st.session_state.pop('scale_result',None)
        try:
            from studio.cloud import training_slot,memory_check
            with training_slot(),st.spinner('Training and checking reference equivalence'):
                memory_check();r=fit(cfg);blob,meta,eq=export(r);memory_check()
            st.session_state['scale_result']=(cfg,r,blob,meta)
        except Exception as e:st.error(str(e))
    result=st.session_state.get('scale_result')
    if result and result[0]!=cfg:st.session_state.pop('scale_result');result=None
    if result:
        _,r,blob,meta=result
        a,b,c=st.columns(3)
        for col,key,label in [(a,'float_accuracy','Float holdout'),(b,'integer_accuracy','Fixed-point holdout'),(c,'agreement','Class agreement')]:col.metric(label,f"{r['metrics'][key]:.1%}")
        st.line_chart(pd.DataFrame(r['history']).set_index('epoch')[['train_loss','validation_loss']])
        te=r['split']['test'];i=st.selectbox('Held-out window',te.tolist(),key='scale_window')
        s,z,m=dense(r['x'][i:i+1],r['q'],cfg)
        for layer in range(l):
            st.image(np.uint8(z[0,:,layer].T*255),caption=f'Layer {layer+1} spike raster',width=480)
            st.line_chart(pd.DataFrame(m[0,:,layer]))
        st.dataframe(pd.DataFrame({'class':LABELS,'score':s[0]}),hide_index=True)
        scores,_,_=dense(r['x'][te],r['q'],cfg);cm=np.zeros((3,3),int);np.add.at(cm,(r['y'][te],scores.argmax(1)),1)
        st.dataframe(pd.DataFrame(cm,index=LABELS,columns=LABELS))
        st.subheader('Analytical resource and latency comparison')
        rows=[estimate(r['q'],replace(cfg,lanes=lane),sparse) for lane in (1,2,4,8) for sparse in (False,True)]
        st.dataframe(pd.DataFrame(rows),hide_index=True)
        st.json(meta);st.download_button('Download FPGA model + golden vectors',blob,'bci_snn_scale.zip',key='scale_dl')
    st.warning('RTL simulator, synthesis, timing and hardware deployment are not verified. No live EEG or medical use.')
