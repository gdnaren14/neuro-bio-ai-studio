import pandas as pd,numpy as np,streamlit as st
from .snn_fast import *
from tools.snn_fast_vectors import MockPort
def panel():
    st.header('High-speed neuromorphic batch runtime')
    st.caption('Software protocol only; no browser serial access or live sensors.')
    name=st.selectbox('SNN model',NAMES,key='fast_model')
    n=st.slider('Batch windows',1,4,4,key='fast_n')
    baud=st.selectbox('Target baud',list(BAUDS),key='fast_baud')
    flags=st.selectbox('Retain diagnostics',[0,1,2,3],format_func=lambda n:['Compact only','Spikes','Membranes','Both'][n],key='fast_flags')
    fetch=st.checkbox('Fetch retained pages',value=bool(flags),key='fast_fetch')
    p=estimate(n,baud,flags,fetch);a,b,c=st.columns(3);a.metric('Wire bytes',p['wire_bytes']);b.metric('Lower bound ms',f"{p['minimum_ms']:.2f}");c.metric('Upper bound windows/s',f"{p['windows_per_s_upper']:.1f}")
    st.bar_chart(pd.DataFrame([{'mode':'V1.0I full','ms':n*(1177*10000/baud+.04414)},{'mode':'V1.0J selected','ms':p['minimum_ms']}]).set_index('mode'))
    with np.load(ROOT/'examples/bci_snn'/name/'golden.npz',allow_pickle=False) as g:xs=g['events'][:n]
    c=Client(MockPort());c.deploy(1,load_example(name));r=c.batch(xs,flags)
    st.dataframe(pd.DataFrame(r['rows']),hide_index=True)
    if flags and fetch:
        ix=st.selectbox('Window',list(range(n)),key='fast_window')
        if flags&1:
            z=np.concatenate([c.page(r['generation'],ix,1,t,8) for t in range(0,32,8)]);st.image((z.T*255).astype(np.uint8),caption='Software spike pages',width=480)
        if flags&2:
            m=np.concatenate([c.page(r['generation'],ix,2,t,8) for t in range(0,32,8)]);st.line_chart(pd.DataFrame(m))
    st.warning('Baud profiles are build-time candidates. Wire/compute calculations are not physical measurements. Detailed pages add overhead; compact mode improves throughput.')
