import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from inference import load_model, predict_full_record

st.title("🫀 ECG Arrhythmia Detection")

model=load_model("g2_resnext_best.pt")

record=st.text_input("Enter record number","101")

if st.button("Predict"):

    path=f"mit-bih-arrhythmia-database-1.0.0/{record}"

    sig, per = predict_full_record(model,path)

    st.success("Prediction complete — CSV saved")

    # majority
    labels=[p["label"] for p in per]
    maj=max(set(labels),key=labels.count)
    st.subheader(f"Majority Class: {maj}")

    # sort top
    per_sorted=sorted(per,key=lambda x:x["prob"],reverse=True)

    st.subheader("Top 5 Slices")

    for i in range(5):
        p=per_sorted[i]
        s,e=p["start"],p["end"]

        fig,ax=plt.subplots()
        ax.plot(sig[s:e])
        ax.set_title(f"{p['label']} ({p['prob']:.3f})")
        st.pyplot(fig)

    st.subheader("Last 5 Slices")

    for p in per[-5:]:
        s,e=p["start"],p["end"]
        fig,ax=plt.subplots()
        ax.plot(sig[s:e])
        ax.set_title(f"{p['label']} ({p['prob']:.3f})")
        st.pyplot(fig)