import hashlib,io
import numpy as np,pandas as pd,streamlit as st
from bio.catalog import catalog
from bio.data_lab.fixtures import make_fixture
from .data import load,fingerprint,edit_mask,mask_png
from .train import fit
from .export import package,overlay

def panel():
    st.header("Microscopy AI — NST-BIO-V1.0C")
    st.caption("Research-only image analysis: abstract synthetic images or authorized nonidentifying public recordings. No biological validation or clinical use.")
    rows=[r for r in catalog() if r["modality"]=="image"]
    names={r["id"]:r["target"] for r in rows}
    oid=st.selectbox("Microscopy research project",list(names),format_func=lambda k:f"{k} · {names[k]}",index=list(names).index("OOC011"),key="img_organ")
    st.caption("21 primary image projects. Cochlea OOC018 is signal-based in this catalog; its biological waveform model is planned separately.")
    seed=int(st.number_input("Image split seed",0,100000,42,key="img_seed"))
    origin=st.radio("Microscopy source",["Synthetic package","Authorized manifest ZIP"],key="img_source")
    approved=False;blob=None
    if origin=="Synthetic package":blob=make_fixture(oid,seed)
    else:
        approved=st.checkbox("I confirm authorized nonidentifying public or synthetic data",key="img_consent")
        f=st.file_uploader("V1.0B normalized PNG/mask ZIP",type=["zip"],key="img_upload")
        if f and approved:blob=f.getvalue()
    if blob is None:
        for k in ("img_data","img_result"):st.session_state.pop(k,None)
        return
    try:
        identity=(oid,seed,hashlib.sha256(blob).hexdigest(),origin)
        cached=st.session_state.get("img_data")
        if not cached or cached[0]!=identity:
            d=load(blob,oid,seed,approved);st.session_state["img_data"]=(identity,d);st.session_state.pop("img_result",None)
        else:d=cached[1]
    except Exception as e:
        for k in ("img_data","img_result"):st.session_state.pop(k,None)
        st.error(str(e));return
    st.caption(f"{len(d.x)} images · {len(d.masks)} masks · {len(set(d.groups))} independent declared groups")
    st.write({k:len(v) for k,v in d.split.items()})
    task=st.radio("Image model",["UNet","CNN"],horizontal=True,key="img_task")
    if task=="UNet":
        with st.expander("Training mask editor"):
            idx=st.selectbox("Training sample",d.split["train"].tolist(),format_func=lambda i:d.ids[i],key="img_row")
            a=d.x[idx,0];m=d.masks.get(idx,np.zeros(a.shape,np.uint8));h,w=a.shape
            c1,c2=st.columns(2);c1.image(a,width=240,caption="Input");c2.image(overlay(a,m),width=240,caption="Current training mask")
            x=st.slider("Rectangle x (end exclusive)",0,w,(0,w//2),key=f"img_x_{w}")
            y=st.slider("Rectangle y (end exclusive)",0,h,(0,h//2),key=f"img_y_{h}")
            op=st.selectbox("Mask operation",["paint","erase","replace"],key="img_op")
            if st.button("Apply training mask edit",key="img_apply"):
                try:edit_mask(d,idx,(x[0],y[0],x[1],y[1]),op);st.session_state.pop("img_result",None);st.rerun()
                except ValueError as e:st.error(str(e))
            if idx in d.masks:st.download_button("Download edited mask PNG",mask_png(d.masks[idx]),d.ids[idx]+".png",key="img_mask")
            st.caption("Validation and test masks are frozen. Manual rectangles are research annotations, not expert ground truth.")
    width=st.selectbox("Base channels",[4,8,16],index=1,key="img_width")
    depth=st.selectbox("U-Net encoder levels",[1,2],key="img_depth",disabled=task=="CNN")
    epochs=st.slider("Image training epochs",1,20,12,key="img_epochs")
    learning=st.selectbox("Learning rate",[.001,.003,.01],index=2,key="img_lr")
    aug=st.checkbox("Training-only augmentation",True,key="img_aug")
    ident=(fingerprint(d),task,width,depth,epochs,learning,seed,aug)
    if st.button("Train image model",key="img_train",type="primary"):
        st.session_state.pop("img_result",None)
        try:
            bar=st.progress(0)
            r=fit(d,task,width,depth,epochs,learning,seed,aug,lambda e,n,m:bar.progress(e/n))
            b,meta=package(r,d);st.session_state["img_result"]=(ident,r,b,meta)
        except Exception as e:st.error(str(e))
    saved=st.session_state.get("img_result")
    if saved and saved[0]!=ident:st.session_state.pop("img_result",None);saved=None
    if saved:
        _,r,b,meta=saved
        st.subheader("Held-out experiment results")
        cols=st.columns(3)
        if task=="UNet":
            cols[0].metric("Test Dice",f"{r.metrics['dice']:.3f}");cols[1].metric("Test IoU",f"{r.metrics['iou']:.3f}");cols[2].metric("Pixel accuracy",f"{r.metrics['pixel_accuracy']:.1%}")
        else:
            cols[0].metric("Image test accuracy",f"{r.metrics['accuracy']:.1%}");cols[1].metric("Image macro F1",f"{r.metrics['macro_f1']:.3f}");cols[2].metric("Parameters",meta["parameter_count"])
            st.dataframe(pd.DataFrame(r.metrics["confusion"],index=d.labels,columns=d.labels))
        st.caption(f"Validation-selected checkpoint: epoch {r.best_epoch}. CPU replay error: {meta['replay_max_abs_error']:.2g}.")
        st.line_chart(pd.DataFrame(r.history).set_index("epoch"))
        k=st.selectbox("Held-out prediction",list(range(len(r.indices))),format_func=lambda j:d.ids[r.indices[j]],key="img_test_row")
        pic=d.x[r.indices[k],0]
        if task=="UNet":
            c1,c2,c3=st.columns(3);c1.image(pic,width=240,caption="Input")
            c2.image((r.truth[k,0]*255).astype(np.uint8),width=240,caption="Supplied mask")
            c3.image(overlay(pic,r.probabilities[k,0]>=.5,r.truth[k,0]),width=240,caption="Prediction green; missed pixels red")
        else:
            st.image(pic,width=240);st.write({"supplied":d.labels[int(r.truth[k])],"predicted":d.labels[int(r.probabilities[k].argmax())]})
            st.bar_chart(pd.Series(r.probabilities[k],index=d.labels))
        st.download_button("Download float model + CPU golden vectors",b,oid+"_"+task+"_model.zip",key="img_export")
        st.warning("Metrics describe only the selected dataset; synthetic results do not establish biological performance. No hardware synthesis or deployment.")
    if st.button("Clear image session",key="img_clear"):
        for k in ("img_data","img_result"):st.session_state.pop(k,None)
        st.rerun()
