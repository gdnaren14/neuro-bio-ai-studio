import streamlit as st
import pandas as pd
import json
from .fixtures import make_fixture
from .prepare import prepare,handoff
from .sources import profiles
def dataset_lab(oid,seed):
    st.markdown("**NST-BIO-V1.0B — recorded data preparation**")
    st.caption("Normalized local exports only. No live collection, native archive downloads, clinical data or patient identifiers. User must confirm permission and tissue/endpoint match.")
    st.dataframe(pd.DataFrame(profiles()),hide_index=True)
    origin=st.radio("Preparation source",["Synthetic package","Upload normalized ZIP"],key="biob_origin")
    blob=None
    if origin=="Synthetic package":
        blob=make_fixture(oid,seed)
        st.download_button("Download raw example ZIP",blob,oid+"_raw.zip",key="biob_raw")
    else:
        approved=st.checkbox("I confirm this package is synthetic or authorized public recorded data; no identifying data",key="biob_consent")
        f=st.file_uploader("Manifest + samples + measurements ZIP",type=["zip"],key="biob_upload")
        if f and approved:blob=f.getvalue()
    if blob is None:return None
    try:
        p=prepare(blob,approved=(origin=="Upload normalized ZIP"),seed=seed)
        if p.manifest["organ"]!=oid:raise ValueError("Package organ does not match selected project")
        a=p.audit
        st.caption("Provenance is user-declared. Exact duplicate groups do not guarantee independence.")
        c1,c2,c3=st.columns(3);c1.metric("Prepared rows",a["samples"]);c2.metric("Independent components",a["groups"]);c3.metric("Cross-split group overlaps",a["group_overlap"])
        st.json(a)
        st.dataframe(pd.DataFrame(p.split_rows),hide_index=True)
        st.download_button("Download prepared dataset and audit",handoff(p),oid+"_prepared.zip",key="biob_prepared")
        if p.masks:st.caption(f"{len(p.masks)} supplied binary masks preserved separately; not used in classification.")
        return p.dataset
    except Exception as e:st.error(f"Preparation failed: {e}");return None
