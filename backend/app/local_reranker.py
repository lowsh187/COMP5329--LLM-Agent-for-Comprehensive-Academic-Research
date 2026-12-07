"""Optional CPU CrossEncoder. Only pre-provisioned local weights, never remote code."""
import json
import os
import sys
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'

if __name__=='__main__':
    from sentence_transformers import CrossEncoder
    model=CrossEncoder(sys.argv[1],device='cpu',trust_remote_code=False,local_files_only=True,max_length=512)
    data=json.load(sys.stdin)
    import torch
    scores=model.predict([(data['query'],text) for text in data['passages']],batch_size=8,activation_fn=torch.nn.Sigmoid())
    print(json.dumps([float(value) for value in scores]))
