import argparse,json,copy,sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,confusion_matrix
from main import Net
def tensors(ds):
    x=torch.tensor(ds.imgs,dtype=torch.float32).unsqueeze(1)/255
    y=torch.tensor(ds.labels.reshape(-1),dtype=torch.long)
    return x,y
def run(root="data/medmnist",epochs=18):
    from medmnist import BreastMNIST,INFO
    Path(root).mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.set_num_threads(1)
    splits={s:tensors(BreastMNIST(split=s,root=root,download=True,size=28)) for s in ("train","val","test")}
    x,y=splits["train"];vx,vy=splits["val"]
    m=Net();opt=torch.optim.Adam(m.parameters(),lr=.003)
    counts=torch.bincount(y,minlength=2);weights=len(y)/(2*counts.float())
    loss=nn.CrossEntropyLoss(weight=weights)
    best=None;best_score=-1.;best_epoch=0
    for epoch in range(1,epochs+1):
        m.train()
        for ids in torch.randperm(len(y)).split(32):
            opt.zero_grad();l=loss(m(x[ids]),y[ids]);l.backward();opt.step()
        m.eval()
        with torch.no_grad():pred=m(vx).argmax(1).numpy()
        score=balanced_accuracy_score(vy.numpy(),pred)
        if score>best_score:best_score=float(score);best=copy.deepcopy(m.state_dict());best_epoch=epoch
    m.load_state_dict(best);m.eval();tx,ty=splits["test"]
    with torch.no_grad():p=m(tx).softmax(1).numpy()
    labels=ty.numpy();pred=p.argmax(1)
    return {"dataset":"BreastMNIST 28x28","labels":INFO["breastmnist"]["label"],"split_sizes":{k:len(v[1]) for k,v in splits.items()},"selected_epoch":best_epoch,"validation_balanced_accuracy":best_score,"test_balanced_accuracy":float(balanced_accuracy_score(labels,pred)),"test_auc_class_0":float(roc_auc_score(labels==0,p[:,0])),"confusion_matrix_labels_0_1":confusion_matrix(labels,pred,labels=[0,1]).tolist(),"limitation":"Published split, small low-resolution benchmark, no independent clinical validation. Test not used for checkpoint selection."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default="data/medmnist");p.add_argument("--epochs",type=int,choices=range(1,41),default=18);a=p.parse_args()
    # Dataset download notices must not corrupt the machine-readable report.
    with redirect_stdout(sys.stderr):
        result=run(a.root,a.epochs)
    print(json.dumps(result,indent=2,allow_nan=False))
