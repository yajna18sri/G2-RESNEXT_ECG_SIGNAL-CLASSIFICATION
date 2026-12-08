import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
import pywt
import wfdb
import csv
from tqdm import tqdm
import matplotlib.pyplot as plt

device = torch.device("cpu")

aami_classes = ['N','S','V','F']
index_to_label = {i:l for i,l in enumerate(aami_classes)}

WINDOW_SECONDS = 3.0
FS = 360
TARGET_LEN = 1024


# ================= PREPROCESS =================

def wavelet_denoise(x):
    coeffs = pywt.wavedec(x,'db8',level=9)
    sigma = np.median(np.abs(coeffs[-1]))/0.6745 + 1e-12
    uthresh = sigma*np.sqrt(2*np.log(len(x)))
    coeffs[1:] = [pywt.threshold(c,uthresh,'soft') for c in coeffs[1:]]
    rec = pywt.waverec(coeffs,'db8')
    return rec[:len(x)]

def preprocess(win):
    den = wavelet_denoise(win)
    den = (den-den.mean())/(den.std()+1e-8)
    rs = signal.resample(den,TARGET_LEN)
    rs = (rs-rs.mean())/(rs.std()+1e-8)
    return rs.astype(np.float32)


def slice_windows(sig):
    slen=int(WINDOW_SECONDS*FS)
    step=int(slen*0.5)
    out=[]
    for s in range(0,len(sig)-slen+1,step):
        out.append((s,s+slen,sig[s:s+slen]))
    return out


# ================= MODEL =================

class Mish(nn.Module):
    def forward(self,x): return x*torch.tanh(F.softplus(x))

class G2ResNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(1,32,7,2,3)
        self.bn=nn.BatchNorm1d(32)
        self.pool=nn.AdaptiveAvgPool1d(1)
        self.fc=nn.Linear(32,4)

    def forward(self,x):
        x=Mish()(self.bn(self.conv(x)))
        x=self.pool(x).squeeze(-1)
        return self.fc(x)


def load_model(path):
    model=G2ResNeXt().to(device)
    ckpt=torch.load(path,map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"],strict=False)
    model.eval()
    return model


# ================= MAIN FUNCTION =================

def predict_full_record(model, record_path, save_csv="preds.csv"):
    rec=wfdb.rdrecord(record_path)
    sig=rec.p_signal[:,0].astype(np.float32)

    windows=slice_windows(sig)

    per=[]
    for s,e,w in tqdm(windows):
        arr=preprocess(w)
        x=torch.tensor(arr).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            p=F.softmax(model(x),1).numpy()[0]

        idx=int(p.argmax())
        per.append({"start":s,"end":e,"label":index_to_label[idx],
                    "prob":float(p[idx]),"probs":p})

    # save csv
    with open(save_csv,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=per[0].keys())
        writer.writeheader()
        writer.writerows(per)

    return sig, per