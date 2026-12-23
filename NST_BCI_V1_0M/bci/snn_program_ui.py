import streamlit as st
import numpy as np,pandas as pd
from .snn_program import *
from .snn_export import stress
def panel():
    st.header('Programmable neuromorphic deployment manager')
    st.caption('NSL1 · synthetic offline events · software loopback; hardware serial CLI is local-only')
    name=st.selectbox('Trained model',NAMES,key='program_model')
    b=example(name)
    file=st.file_uploader('Optional V1.0K model bundle',type=['zip'],key='program_bundle')
    if file:
        try:b=load_bundle(file.getvalue())
        except Exception as e:st.error(str(e));return
    q,c=unpack_model(b)
    st.json(dict(width=c.width,layers=c.layers,lanes=LANES,bytes=len(b),model_crc=crc(b),cycles_estimate=cycles(c.width,c.layers)))
    version=int(st.number_input('Model version',1,4294967295,1,key='program_version'))
    if st.button('Validate and deploy to software runtime',key='program_load'):
        try:
            port=st.session_state.get('program_port') or MockPort()
            deploy(port,b,version);st.session_state['program_port']=port;st.success('Software runtime model active')
        except Exception as e:st.error(str(e))
    port=st.session_state.get('program_port')
    if port:
        info=exchange(port,Packet(INFO,0)).payload
        active_version,active_crc,h,l,queued,depth=struct.unpack('<IHBBBB',info[5:])
        st.write(dict(active_version=active_version,active_crc=active_crc,active_width=h,active_layers=l,queued=queued))
    if st.button('Run four synthetic event windows',key='program_run',disabled=port is None):
        try:
            port=st.session_state['program_port'];rows=[]
            for x in stress()[:4]:enqueue(port,x)
            for _ in range(4):rows.append(run(port))
            st.dataframe(pd.DataFrame(rows),hide_index=True)
            count=struct.unpack('<5I',exchange(port,Packet(COUNTERS,0)).payload[1:])
            st.json(dict(zip(['loads','accepted','runs','rejected_commands','estimated_cycles'],count)))
        except Exception as e:st.error(str(e))
    if st.button('Reset software runtime',key='program_reset'):st.session_state.pop('program_port',None)
    st.download_button('Download validated model image',b,'model.nsl1','application/octet-stream',key='program_image')
    st.download_button('Download framed load packet',encode(load_packet(0,version,b)),'load.nsl1','application/octet-stream',key='program_packet')
    st.warning('No physical FPGA was tested. CRC detects accidental corruption, not authenticity. Model reload is volatile and requires an empty FIFO.')
