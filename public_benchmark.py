import argparse,json,copy,sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,confusion_matrix
from main import Net

class SpatialNet(nn.Module):
    """Preserve coarse spatial information instead of global mean pooling."""
    def __init__(self):
        super().__init__()
        layers=[]
        channels=1
        for width in (16,32,64):
            layers += [nn.Conv2d(channels,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(),nn.Conv2d(width,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)]
            channels=width
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Dropout(.3),nn.Linear(256,2))
    def forward(self,x):
        return self.head(self.features(x))

def augment(x):
    # Horizontal flips and modest intensity jitter, training partition only.
    mask=torch.rand(len(x))<.5
    x=x.clone()
    x[mask]=x[mask].flip(-1)
    gain=.9+.2*torch.rand(len(x),1,1,1)
    offset=.06*(torch.rand(len(x),1,1,1)-.5)
    return (x*gain+offset).clamp(0,1)
def tensors(ds):
    x=torch.tensor(ds.imgs,dtype=torch.float32).unsqueeze(1)/255
    y=torch.tensor(ds.labels.reshape(-1),dtype=torch.long)
    return x,y
def run(root="data/medmnist",epochs=18,architecture="baseline"):
    from medmnist import BreastMNIST,INFO
    Path(root).mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.set_num_threads(1)
    splits={s:tensors(BreastMNIST(split=s,root=root,download=True,size=28)) for s in ("train","val","test")}
    x,y=splits["train"];vx,vy=splits["val"]
    m=Net() if architecture=="baseline" else SpatialNet()
    opt=torch.optim.Adam(m.parameters(),lr=.003 if architecture=="baseline" else .001,weight_decay=0 if architecture=="baseline" else .0001)
    counts=torch.bincount(y,minlength=2);weights=len(y)/(2*counts.float())
    loss=nn.CrossEntropyLoss(weight=weights)
    best=None;best_score=-1.;best_epoch=0
    for epoch in range(1,epochs+1):
        m.train()
        for ids in torch.randperm(len(y)).split(32):
            batch=x[ids] if architecture=="baseline" else augment(x[ids])
            opt.zero_grad();l=loss(m(batch),y[ids]);l.backward();opt.step()
        m.eval()
        with torch.no_grad():pred=m(vx).argmax(1).numpy()
        score=balanced_accuracy_score(vy.numpy(),pred)
        if score>best_score:best_score=float(score);best=copy.deepcopy(m.state_dict());best_epoch=epoch
    m.load_state_dict(best);m.eval();tx,ty=splits["test"]
    with torch.no_grad():p=m(tx).softmax(1).numpy()
    labels=ty.numpy();pred=p.argmax(1)
    return {"architecture":architecture,"dataset":"BreastMNIST 28x28","labels":INFO["breastmnist"]["label"],"split_sizes":{k:len(v[1]) for k,v in splits.items()},"selected_epoch":best_epoch,"validation_balanced_accuracy":best_score,"test_balanced_accuracy":float(balanced_accuracy_score(labels,pred)),"test_auc_class_0":float(roc_auc_score(labels==0,p[:,0])),"confusion_matrix_labels_0_1":confusion_matrix(labels,pred,labels=[0,1]).tolist(),"limitation":"Published split, small low-resolution benchmark, no independent clinical validation. Test not used for checkpoint selection. Spatial variant is exploratory because previous test results informed development."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default="data/medmnist");p.add_argument("--epochs",type=int,choices=range(1,41),default=18);p.add_argument("--architecture",choices=("baseline","spatial"),default="baseline");a=p.parse_args()
    # Dataset download notices must not corrupt the machine-readable report.
    with redirect_stdout(sys.stderr):
        result=run(a.root,a.epochs,a.architecture)
    print(json.dumps(result,indent=2,allow_nan=False))
