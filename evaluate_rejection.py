"""Evaluate the actual deployed decision rule on independent labeled images."""
import argparse,json
from pathlib import Path
from collections import Counter
from PIL import Image
from inference import load_models,predict

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('directory',type=Path); parser.add_argument('--threshold',type=float,default=.55); args=parser.parse_args()
    base,custom=load_models(); counts=Counter(); errors=[]
    for truth in ['Cat','Dog','Unknown']:
        folder=args.directory/truth.lower()
        for p in sorted(folder.glob('*')):
            if not p.is_file(): continue
            try:
                with Image.open(p) as im: label,_,_=predict(im,base,custom,args.threshold)
                counts[(truth,label)]+=1
            except Exception as e: errors.append({'file':str(p),'error':str(e)})
    matrix={t:{p:counts[t,p] for p in ['Cat','Dog','Unknown']} for t in ['Cat','Dog','Unknown']}
    unknown=sum(matrix['Unknown'].values()); pets=sum(sum(matrix[t].values()) for t in ['Cat','Dog'])
    result={'mode':'combined' if custom is not None else 'pretrained','threshold':args.threshold,'matrix':matrix,'unknown_false_acceptance_rate':(matrix['Unknown']['Cat']+matrix['Unknown']['Dog'])/unknown if unknown else None,'pet_rejection_rate':(matrix['Cat']['Unknown']+matrix['Dog']['Unknown'])/pets if pets else None,'errors':errors}
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
