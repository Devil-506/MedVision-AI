import torch,numpy as np,json
from torch import nn
from pathlib import Path
from PIL import Image

def dataset(n,seed):
    r=np.random.default_rng(seed);images=[];labels=[];groups=[];yy,xx=np.mgrid[:32,:32]
    for i in range(n):
        label=i%2;group=(i//2)%2;image=r.normal(.12,.04+.09*group,(32,32));cx,cy=r.integers(10,22,2)
        if label: image+=.65*np.exp(-((xx-cx)**2+(yy-cy)**2)/18)
        images.append(np.clip(image,0,1));labels.append(label);groups.append(group)
    return torch.tensor(np.array(images)[:,None],dtype=torch.float32),torch.tensor(labels),torch.tensor(groups)
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU());self.head=nn.Linear(16,2)
    def forward(self,x): return self.head(self.features(x).mean((2,3)))
def train(epochs=12):
    torch.manual_seed(42);torch.set_num_threads(1);m=Net();x,y,_=dataset(160,1);opt=torch.optim.Adam(m.parameters(),lr=.015)
    for _ in range(epochs):
        for ids in torch.randperm(len(y)).split(32):
            opt.zero_grad();loss=nn.functional.cross_entropy(m(x[ids]),y[ids]);loss.backward();opt.step()
    return m.eval()
def evaluate(m):
    x,y,g=dataset(80,19)
    with torch.no_grad(): pred=m(x).argmax(1)
    return {'accuracy':float((pred==y).float().mean()),'groups':{str(i):float((pred[g==i]==y[g==i]).float().mean()) for i in [0,1]}}
def gradcam(m,x,target=1):
    a=m.features(x);a.retain_grad();m.zero_grad();m.head(a.mean((2,3)))[0,target].backward();heat=(a.grad.mean((2,3),keepdim=True)*a).sum(1).relu();heat=nn.functional.interpolate(heat[:,None],size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0];return (heat/(heat.max()+1e-8)).detach().numpy()
if __name__=='__main__':
    m=train();x,_,_=dataset(4,19);h=gradcam(m,x[1:2]);Path('outputs').mkdir(exist_ok=True);Image.fromarray((h*255).astype('uint8')).save('outputs/gradcam.png');print(json.dumps(evaluate(m),indent=2))
