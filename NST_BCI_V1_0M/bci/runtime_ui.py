from pathlib import Path
import pandas as pd,numpy as np,streamlit as st
from .runtime import upload,encode,decode
def panel():
    st.header('BCI FPGA runtime — prerecorded communication')
    st.caption('Reference protocol dashboard. No live acquisition, serial device access or clinical use from the web app.')
    p=Path(__file__).resolve().parents[1]/'examples'
    cases=pd.read_csv(p/'bci_runtime/experiments.csv')
    a,b,c=st.columns(3)
    a.metric('Protocol cases',len(cases));b.metric('Golden inference replies',int(cases.class_id.notna().sum()));c.metric('Preload banks',2)
    st.dataframe(cases,hide_index=True)
    idx=st.slider('Synthetic recorded window',0,59,0,key='runtime_idx')
    bank=st.radio('Bank',[0,1],horizontal=True,key='runtime_bank')
    with np.load(p/'bci_soc/soc_golden.npz',allow_pickle=False) as g:
        raw=g['adc'][idx];st.line_chart(pd.DataFrame(raw.T))
        packet=encode(upload(0,bank,raw))
    st.code(packet[:24].hex(' ')+' ... '+packet[-2:].hex(' '),language=None)
    st.download_button('Download upload request',packet,'upload_request.bin')
    st.download_button('Download expected protocol responses',(p/'bci_runtime/expected_responses.bin').read_bytes(),'expected_responses.bin')
    st.info('Expected outputs are generated from the inherited frozen synthetic golden model. V1.0F RTL simulation requires local HDL tools; not a hardware capture.')
