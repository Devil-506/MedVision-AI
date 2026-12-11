import streamlit as st
import torch
import numpy as np
import pandas as pd
import json
from main import dataset,train,evaluate,gradcam
st.set_page_config(page_title="MedVision AI",page_icon="🔬",layout="wide")
st.title("MedVision AI")
st.caption("COMPUTER VISION / EXPLAINABILITY")
st.warning("Synthetic Gaussian-spot images only. This experiment does not diagnose disease or measure demographic fairness.")
epochs=st.sidebar.slider("Training epochs",2,24,12)
index=st.sidebar.slider("Held-out sample",0,79,1)
if st.button("Train and evaluate CNN",type="primary"):
    with st.spinner("Training synthetic image model"):
        st.session_state["model"]=train(epochs)
        st.session_state["epochs"]=epochs
if "model" in st.session_state:
    st.header("Results")
    m=st.session_state["model"]
    result=evaluate(m)
    a,b,c=st.columns(3)
    a.metric("Overall synthetic accuracy",f"{result['accuracy']:.1%}")
    b.metric("Low-noise group",f"{result['groups']['0']:.1%}")
    c.metric("High-noise group",f"{result['groups']['1']:.1%}")
    x,y,g=dataset(80,19)
    image=x[index:index+1]
    with torch.no_grad(): scores=m(image).softmax(1)[0]
    prediction=int(scores.argmax())
    heat=gradcam(m,image,prediction)
    left,right=st.columns(2)
    with left:
        st.subheader("Generated sample")
        st.image(image[0,0].numpy(),clamp=True,width=256)
    with right:
        st.subheader("Predicted-class Grad-CAM")
        st.image(np.clip(heat,0,1),clamp=True,width=256)
    st.write(f"True synthetic label: {int(y[index])} | Predicted: {prediction} | Noise group: {int(g[index])} | Epochs: {st.session_state['epochs']}")
    st.bar_chart(pd.DataFrame({"score":scores.numpy()},index=["No spot","Spot"]))
    st.download_button("Export evaluation JSON",json.dumps(result,indent=2),"evaluation.json","application/json")
