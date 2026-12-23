import streamlit as st
import pandas as pd
from .deployment import Profile,Registry,resources,ROOT
import json
def panel():
    st.header('BCI model deployment manager')
    st.caption('Offline synthetic research. Compatible coefficient updates only; no serial devices opened in Streamlit.')
    p=Profile();key='deployment_registry'
    if key not in st.session_state:st.session_state[key]=Registry(p)
    reg=st.session_state[key]
    st.metric('Compatible coefficient slots',len(p.mutable))
    version=st.number_input('New model version',min_value=1,max_value=4294967295,value=1,step=1,key='deploy_version')
    delta=st.slider('Head bias adjustment (left class)',-3000,3000,500,key='deploy_delta')
    if st.button('Register modified model',key='deploy_register'):
        try:
            v=list(p.factory);v[101]+=delta;reg.add(p.bundle(int(version),v));st.success('Model registered; not deployed.')
        except ValueError as e:st.error(str(e))
    selected=st.selectbox('Registered model version',sorted(reg.versions),key='deploy_selected')
    b=reg.get(selected);st.json({k:v for k,v in b.items() if k!='coefficients'})
    st.download_button('Download verified model JSON',json.dumps(b,indent=2),f'model_{selected}.json',key='deploy_json')
    from .runtime import encode
    st.download_button('Download model upload packet',encode(p.load_packet(0,b)),f'model_{selected}.bin',key='deploy_packet')
    st.subheader('Recorded software benchmark')
    st.dataframe(pd.read_csv(ROOT/'examples/bci_deployment/benchmarks.csv'),hide_index=True)
    st.caption('Fixed-point interpreter vs independent NumPy convolution. Modified weights are demonstrations, not trained improvements.')
    st.json(resources())
    st.warning('RTL synthesis, timing, real serial transfer and FPGA equivalence are pending local verification.')
