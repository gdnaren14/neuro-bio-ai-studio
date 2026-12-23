import streamlit as st
import pandas as pd
from .snn_sparse import *
from .snn_export import stress
def panel():
    st.header('Sparse programmable neuromorphic inference')
    st.caption('Synthetic research only · NSM1 software loopback; physical FPGA unverified')
    name=st.selectbox('Model',NAMES,key='sparse_model');body=example(name)
    upload=st.file_uploader('Optional V1.0K model ZIP',type=['zip'],key='sparse_upload')
    if upload:
        try:body=load_bundle(upload.getvalue())
        except Exception as e:st.error(str(e));return
    lanes=st.selectbox('Parallel lanes',[1,2,4,8],index=2,key='sparse_lanes')
    q,cfg=unpack_model(body);p=profile(q,cfg,lanes)
    a,b,c=st.columns(3);a.metric('Dense cycles',p['dense_cycles']);b.metric('Sparse cycles',p['sparse_cycles']);c.metric('Estimated speedup',f"{p['dense_cycles']/p['sparse_cycles']:.2f}×")
    st.bar_chart(pd.DataFrame([profile(q,cfg,l) for l in (1,2,4,8)]).set_index('lanes')[['dense_cycles','sparse_cycles']])
    st.json(p)
    if st.button('Load model and run synthetic events',key='sparse_run'):
        try:
            port=SparsePort(lanes);deploy_m(port,body,1)
            for x in stress()[:4]:enqueue(port,x)
            rows=[run_m(port) for _ in range(4)]
            st.session_state['sparse_results']=(body,lanes,rows)
        except Exception as e:st.error(str(e))
    old=st.session_state.get('sparse_results')
    if old and old[:2]==(body,lanes):
        st.dataframe(pd.DataFrame(old[2]),hide_index=True)
        st.bar_chart(pd.DataFrame(old[2])[['slots','edges','adds']])
    st.download_button('Download NSM1 load packet',encode(packet(0,1,body)),'load.nsm1','application/octet-stream',key='sparse_dl')
    st.warning('Logical packed-memory estimates do not represent FPGA utilization. Dense readback and fixed-slot sparse banks coexist. RTL and physical timing unverified.')
