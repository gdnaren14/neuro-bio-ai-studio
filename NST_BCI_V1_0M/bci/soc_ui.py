from pathlib import Path
import json
import numpy as np,pandas as pd,streamlit as st
from .soc import decode
def panel():
    st.header('Integrated BCI inference — offline telemetry')
    st.caption('Frozen QAT model, prerecorded synthetic fixtures. No live sensor, stimulation or clinical use.')
    p=Path(__file__).resolve().parents[1]/'examples/bci_soc'
    m=json.loads((p/'soc_manifest.json').read_text());st.json(m)
    choices=['Python expected UART']
    if (p/'uart_capture.bin').exists():choices.insert(0,'RTL simulation capture')
    source=st.radio('Telemetry source',choices,key='soc_source')
    blob=(p/('uart_capture.bin' if source=='RTL simulation capture' else 'expected_uart.bin')).read_bytes()
    rows=decode(blob);df=pd.DataFrame(rows);labels=m['classes'];df['label']=df.class_id.map(dict(enumerate(labels)))
    a,b,c=st.columns(3);a.metric('Decoded telemetry frames',len(rows));b.metric('Cycles after last sample',int(df.cycles.median()));c.metric('Synthetic held-out accuracy',f"{m['accuracy']:.2%}")
    st.dataframe(df,hide_index=True);st.line_chart(df.set_index('vector')[['score0','score1','score2']])
    idx=st.slider('Recorded playback index',0,15,0,key='soc_index')
    with np.load(p/'soc_golden.npz',allow_pickle=False) as g:
        st.line_chart(pd.DataFrame(g['adc'][idx].T,columns=[f'ch{i}' for i in range(8)]))
        st.line_chart(pd.DataFrame(g['input'][idx].T,columns=[f'ch{i}' for i in range(8)]))
        st.caption('INT16 prerecorded window and derived INT8 features')
    st.download_button('Download UART bytes',blob,'bci_uart.bin',key='soc_download')
    st.download_button('Download decoded CSV',df.to_csv(index=False),'bci_uart.csv',key='soc_csv')
    st.warning('The board switch/LED and UART logic were designed for simulation-first use. Physical programming and timing closure require local Vivado verification.')
