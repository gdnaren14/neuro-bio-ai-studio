import hashlib
import numpy as np,pandas as pd,streamlit as st
from .data import TASKS,SOURCES,synthetic,imported,audit,fingerprint
from .dsp import preprocess,spectrum
from .train import fit
from .models import MODELS
from .export import package
def panel():
    st.header("BCI model training studio")
    st.caption("Offline research · synthetic or authorized nonidentifying public recordings only. No live EEG, stimulation, clinical diagnosis or device control.")
    task=st.selectbox("BCI task",TASKS,key="bci_task")
    seed=int(st.number_input("BCI split seed",0,100000,42,key="bci_seed"))
    src=st.radio("BCI dataset source",["Synthetic trials","Authorized recorded NPZ"],key="bci_src")
    for name,url,scope in SOURCES:st.markdown(f"- [{name}]({url}) — {scope}")
    try:
        if src=="Synthetic trials":
            n=st.slider("Synthetic subjects",6,30,12,key="bci_subjects");r=synthetic(task,seed,n)
        else:
            f=st.file_uploader("Raw grouped EEG NPZ (x,y,groups)",type=["npz"],key="bci_upload")
            fs=st.number_input("Recorded sample rate (Hz)",64.,1024.,128.,key="bci_fs")
            channels=st.text_input("Ordered channel names, comma-separated","C3,Cz,C4,Pz,O1,Oz,O2,Fz",key="bci_channels",max_chars=512)
            url=st.text_input("Public dataset HTTPS URL",key="bci_url",max_chars=512)
            lic=st.text_input("License or authorized use statement",key="bci_license",max_chars=512)
            ok=st.checkbox("Authorized public nonidentifying recordings; grouping by subject, not trial",key="bci_consent")
            if not f or not ok:st.session_state.pop("bci_result",None);return
            r=imported(f.getvalue(),fs,[v.strip() for v in channels.split(",")],url,lic,task,ok,seed)
    except Exception as e:st.session_state.pop("bci_result",None);st.error(str(e));return
    a=audit(r);c1,c2,c3=st.columns(3);c1.metric("Trials",a["samples"]);c2.metric("Independent groups",a["groups"]);c3.metric("Group overlap",a["overlap"])
    with st.expander("Dataset and split audit"):st.json(a)
    st.download_button("Download grouped raw NPZ",r.data.to_npz(),"bci_grouped.npz",key="bci_data")
    st.caption("Preview uses training rows only. Units are arbitrary for synthetic data.")
    i=st.selectbox("Training trial",r.split["train"].tolist(),key="bci_trial")
    low=st.number_input("High-pass edge (Hz)",1.,min(15.,r.fs/2-2),4.,key="bci_low")
    high=st.number_input("Low-pass edge (Hz)",2.,r.fs/2-.5,min(40.,r.fs/2-1),key="bci_high")
    notch=st.selectbox("Notch frequency", [0]+[f for f in (50,60) if f<r.fs/2],key="bci_notch")
    try:
        raw=r.data.x[i:i+1];filtered=preprocess(raw,r.fs,low,high,notch)
        t=np.arange(raw.shape[-1])/r.fs
        st.line_chart(pd.DataFrame(filtered[0].T,index=t,columns=r.channels))
        f,p=spectrum(filtered,r.fs);st.line_chart(pd.DataFrame(p[0].T,index=f,columns=r.channels))
    except Exception as e:st.session_state.pop("bci_result",None);st.error(str(e));return
    model=st.selectbox("BCI architecture",MODELS,key="bci_model")
    width=st.selectbox("Model width",[8,16,32],index=1,key="bci_width",disabled=model=="Bandpower linear")
    decay=st.slider("LIF decay",.5,.99,.85,.01,key="bci_decay",disabled=model!="LIF SNN")
    threshold=st.slider("LIF threshold",.25,2.,1.,.05,key="bci_threshold",disabled=model!="LIF SNN")
    epochs=st.slider("BCI training epochs",1,20,8,key="bci_epochs")
    lr=st.selectbox("BCI learning rate",[.001,.003,.01],index=2,key="bci_lr")
    aug=st.checkbox("Training-only noise augmentation",True,key="bci_aug")
    ident=(fingerprint(r),model,width,epochs,lr,seed,low,high,notch,decay,threshold,aug)
    if st.button("Train BCI model",type="primary",key="bci_train"):
        st.session_state.pop("bci_result",None)
        try:
            bar=st.progress(0)
            z=fit(r,model,width,epochs,lr,seed,low,high,notch,decay,threshold,aug,lambda e,n,m:bar.progress(e/n))
            b,m=package(z,r);st.session_state["bci_result"]=(ident,z,b,m)
        except Exception as e:st.error(str(e))
    saved=st.session_state.get("bci_result")
    if saved and saved[0]!=ident:st.session_state.pop("bci_result",None);saved=None
    if saved:
        _,z,b,m=saved
        c1,c2,c3=st.columns(3);c1.metric("BCI test accuracy",f"{z.metrics['accuracy']:.1%}");c2.metric("BCI macro F1",f"{z.metrics['macro_f1']:.3f}");c3.metric("Trainable parameters",m["parameter_count"])
        st.line_chart(pd.DataFrame(z.history).set_index("epoch"));st.dataframe(pd.DataFrame(z.metrics["confusion"],index=z.config["labels"],columns=z.config["labels"]))
        st.caption(f"Best validation checkpoint: {z.best_epoch}; CPU replay maximum error {m['replay_max_abs_error']:.2g}.")
        if "integer" in m:st.json(m["integer"])
        st.download_button("Download BCI model and golden vectors",b,"bci_model.zip",key="bci_export")
        st.warning("Synthetic classification does not establish human BCI performance. Integer export is a host reference only.")
    if st.button("Clear BCI result",key="bci_clear"):st.session_state.pop("bci_result",None);st.rerun()
