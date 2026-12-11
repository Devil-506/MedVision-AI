import torch
from main import train,dataset,gradcam

def score(m,seed):
    x,y,g=dataset(120,seed)
    with torch.inference_mode():
        probs=m(x).softmax(1);pred=probs.argmax(1)
    matrix=[[int(((y==i)&(pred==j)).sum()) for j in range(2)] for i in range(2)]
    confidence=probs.max(1).values;correct=(pred==y).float()
    ece=0.
    for i in range(10):
        mask=(confidence>=i/10)&(confidence<((i+1)/10) if i<9 else confidence<=1)
        if mask.any():ece+=float(mask.float().mean()*abs(correct[mask].mean()-confidence[mask].mean()))
    groups={str(i):{'n':int((g==i).sum()),'accuracy':float(correct[g==i].mean())} for i in (0,1)}
    return {'seed':seed,'n':len(y),'accuracy':float(correct.mean()),'confusion_matrix':matrix,'brier_score':float(((probs[:,1]-y.float())**2).mean()),'ece_10_bins':ece,'noise_groups':groups,'noise_group_accuracy_gap':abs(groups['0']['accuracy']-groups['1']['accuracy'])}
def evaluate():
    m=train()
    x,_,_=dataset(4,19);heat=gradcam(m,x[1:2])
    return {'training_seed':1,'held_out':[score(m,s) for s in (19,71,113)],'gradcam':{'shape':list(heat.shape),'min':float(heat.min()),'max':float(heat.max())},'warning':'Artificial noise groups, not demographic fairness. No clinical imaging.'}

if __name__=='__main__':
    import json
    print(json.dumps(evaluate(),indent=2,allow_nan=False))
