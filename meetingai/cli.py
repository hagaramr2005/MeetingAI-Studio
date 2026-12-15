import argparse,json

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['hardware','download','prepare','inventory','train','evaluate']); p.add_argument('--profile',default='smoke_test'); p.add_argument('--budget-minutes',type=float,default=0); p.add_argument('--local-data'); p.add_argument('--device',default='cpu',choices=['cpu','cuda']); a=p.parse_args()
    if a.stage=='hardware': from .hardware import report; print(json.dumps(report(),indent=2))
    elif a.stage=='download': from .dataset.kaggle_data import acquire; acquire()
    elif a.stage=='prepare': from .dataset.prepare import prepare; prepare()
    elif a.stage=='inventory': from .dataset.validation import inventory; print(json.dumps(inventory(),indent=2))
    elif a.stage=='train': from .asr.kaggle_train import fit; print(fit(a.profile,a.budget_minutes))
    elif a.stage=='evaluate': from .evaluation.benchmark import benchmark; benchmark(a.device)
if __name__=='__main__': main()
