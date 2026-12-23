import json,hashlib
import numpy as np
import pandas as pd
import streamlit as st
from .catalog import catalog,csv_bytes,get,workflow,SOURCES
from .engine import generate,load_recorded,fit,annotation
from .data_lab.ui import dataset_lab
from studio.export import export
from studio.fpga_bridge import bundle

def panel():
    st.header("Biological AI workbench")
    st.info("100 research targets. AI is optional external analysis. Synthetic patterns are not physiological simulations. No live tissue or patient/device connection.")
    rows=catalog()
    category=st.selectbox("Biological system",["All",*dict.fromkeys(r["category"] for r in rows)],key="bio_cat")
    selected=[r for r in rows if category=="All" or r["category"]==category]
    oid=st.selectbox("Biological project",[r["id"] for r in selected],format_func=lambda v:f"{v} · {get(v)['target']}",key="bio_id")
    r=get(oid)
    st.download_button("100-organ AI catalog",csv_bytes(rows),"bio_catalog.csv","text/csv",key="bio_catalog_download")
    st.subheader(r["research_endpoint"])
    st.write("Candidate algorithms (research plan): "+r["candidate_algorithms"])
    st.write("Required data: "+r["required_recorded_data"])
    st.caption(r["sensor"]+" · "+r["source_scope"])
    for k in r["source_ids"].split(","):
        name,url,scope=SOURCES[k]; st.markdown(f"- [{name}]({url}) — {scope}")
    with st.expander("Organ-specific training plan",expanded=False):
        for i,step in enumerate(workflow(oid),1): st.write(f"{i}. {step}")
        st.download_button("Download training plan", "\n".join(workflow(oid)),oid+"_workflow.txt",key="bio_plan")
    src=st.radio("Biological dataset",["Artificial demo","Authorized public recorded","Manifest dataset lab"],key="bio_src")
    seed=st.number_input("Biological seed",0,100000,42,key="bio_seed")
    d=None
    try:
        if src=="Artificial demo":
            n=st.slider("Artificial samples",60,600,120,12,key="bio_n")
            d,_=generate(oid,n,int(seed))
        elif src=="Manifest dataset lab":
            d=dataset_lab(oid,int(seed))
        else:
            f=st.file_uploader("Grouped CSV or NPZ",type=["csv","npz"],key="bio_upload")
            url=st.text_input("Public source HTTPS URL",max_chars=512,key="bio_url")
            license_text=st.text_input("Dataset license / permitted use",max_chars=512,key="bio_license")
            ok=st.checkbox("Authorized public recorded data only; no patient identifiers",key="bio_consent")
            if f and ok: d=load_recorded(oid,f.getvalue(),f.name,url,license_text,ok)
    except Exception as e: st.error(str(e))
    if d is None:
        st.session_state.pop("bio_result",None)
        return
    blob=d.to_npz()
    ident=(oid,hashlib.sha256(blob).hexdigest(),d.source,int(seed))
    st.caption(f"{len(d.y)} rows · {len(np.unique(d.groups))} experiment groups · {d.x.shape[1:]} · {d.source}")
    st.download_button("Download grouped dataset",blob,oid+".npz",key="bio_data_download")
    idx=st.slider("Biological preview row",0,len(d.y)-1,0,key="bio_idx")
    st.write("Sample label: "+str(d.y[idx]))
    if r["modality"]=="image":
        a=d.x[idx,0]; st.image(np.clip((a-a.min())/max(float(np.ptp(a)),1e-6),0,1),width=256)
        h,w=a.shape
        if h>1 and w>1:
            x0,x1=st.slider("ROI x bounds (exclusive end)",0,w,(0,w//2),key=f"bio_x_{h}_{w}")
            y0,y1=st.slider("ROI y bounds (exclusive end)",0,h,(0,h//2),key=f"bio_y_{h}_{w}")
            if x1>x0 and y1>y0:
                mask,meta=annotation(oid,d,idx,(x0,y0,x1,y1))
                st.image(mask*255,width=128,caption="Manual ROI mask — not biological ground truth")
                st.download_button("Download ROI annotation",json.dumps(meta),oid+"_roi.json",key="bio_roi")
    elif d.x.ndim==3:
        st.line_chart(pd.DataFrame(d.x[idx].T))
        st.caption("Sample index and arbitrary units for synthetic data; recorded units must be documented separately.")
    else: st.bar_chart(pd.Series(d.x[idx]))
    model=st.selectbox("Implemented biological baseline",["Linear","MLP"],key="bio_model")
    epochs=st.slider("Biological epochs",1,20,8,key="bio_ep")
    config=(ident,model,epochs)
    if st.button("Train biological baseline",key="bio_train",type="primary"):
        st.session_state.pop("bio_result",None)
        try:
            with st.spinner("Fitting CPU baseline on experiment-disjoint split"):
                result,audit=fit(d,model,epochs,int(seed))
            st.session_state["bio_result"]=(config,result,audit)
        except Exception as e: st.error(str(e))
    saved=st.session_state.get("bio_result")
    if saved and saved[0]!=config: st.session_state.pop("bio_result",None); saved=None
    if saved:
        _,result,audit=saved
        a,b,c=st.columns(3); a.metric("Test accuracy",f"{result.accuracy:.1%}"); b.metric("Macro F1",f"{result.f1:.3f}"); c.metric("Validation accuracy",f"{result.validation_accuracy:.1%}")
        st.json(audit); st.line_chart(pd.Series(result.history,name="Loss"))
        st.dataframe(pd.DataFrame(result.confusion,index=result.classes,columns=result.classes))
        st.warning("Demo metrics do not establish biological performance. Candidate organ-specific models are planned, not executed.")
        pack,meta=export(result)
        st.download_button("Download parameters",pack,oid+"_parameters.zip",key="bio_params")
        if model=="Linear":
            st.download_button("Download local linear RTL handoff",bundle(pack),oid+"_rtl.zip",key="bio_rtl")
            st.json({"integer_prediction_agreement":meta["prediction_agreement"],"status":"Host reference only; no new RTL run"})
    if st.button("Clear biological model",key="bio_clear"):
        st.session_state.pop("bio_result",None); st.rerun()
