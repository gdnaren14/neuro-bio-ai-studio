import pandas as pd,numpy as np,streamlit as st
from .snn_runtime import *
def panel():
    st.header('SNN runtime and model deployment')
    st.caption('Offline software protocol demonstration. No serial ports or human sensors accessed from the browser.')
    name=st.selectbox('Trained model',NAMES,key='snnrt_model')
    version=int(st.number_input('Model version',1,4294967295,1,step=1,key='snnrt_version'))
    q=load_example(name);q['decay']=st.slider('Decay Q8',128,251,int(q['decay']),key='snnrt_decay');q['threshold']=st.slider('Threshold Q6',32,128,int(q['threshold']),key='snnrt_threshold')
    idx=st.slider('Synthetic encoded window',0,59,0,key='snnrt_window')
    with np.load(ROOT/'examples/bci_snn'/name/'golden.npz',allow_pickle=False) as g:x=g['events'][idx]
    wire=Wire(load_example('rate_snn'))
    request=model_packet(0,version,q)
    assert decode(wire.feed(encode(request))).payload[0]==0
    assert decode(wire.feed(encode(event_packet(1,x)))).payload[0]==0
    reply=wire.feed(encode(Packet(RUN,2)));a=result(decode(reply).payload)
    c1,c2,c3=st.columns(3);c1.metric('Class ID',a['class_id']);c2.metric('Expected compute cycles',a['cycles']);c3.metric('Result packet bytes',len(reply))
    st.bar_chart(pd.DataFrame({'score':a['scores']},index=['left','rest','right']))
    st.image((a['spikes'].T*255).astype(np.uint8),caption='Hidden spike raster (software response)',width=480)
    st.line_chart(pd.DataFrame(a['membrane'],columns=[f'LIF {i}' for i in range(8)]))
    st.download_button('Download model packet',encode(request),'snn_model.bin',key='snnrt_export')
    st.download_button('Download event packet',encode(event_packet(1,x)),'snn_events.bin',key='snnrt_event')
    st.download_button('Download expected telemetry',reply,'snn_result.bin',key='snnrt_reply')
    st.json(budget());st.warning('Software reference, not measured FPGA telemetry. Local HDL, Vivado and physical serial verification required.')
