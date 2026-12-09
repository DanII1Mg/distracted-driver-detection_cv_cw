import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm
from src.config import load_config
from src.constants import NUM_CLASSES
from src.dataset import DriverDataset
from src.engine import train_one_epoch, validate
from src.models import create_model
from src.models.se import SEBlock
from src.predict import Predictor
from src.splits import validate_splits
from src.train import train
from src.transforms import create_transforms

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def original_namespace():
    n = json.loads((ROOT / 'notebooks/main_resnet18_experiments.ipynb').read_text())
    code = ''.join(n['cells'][109]['source'])
    tree = ast.parse(code)
    names = {'SEBlock','AttentionBasicBlock','create_model',
             'train_one_epoch','validate','DriverDataset'}
    definitions = '\n\n'.join(ast.get_source_segment(code,x) for x in tree.body
                              if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names)
    ns = dict(torch=torch, nn=torch.nn, resnet18=resnet18, ResNet18_Weights=ResNet18_Weights,
              NUM_CLASSES=10, np=np, accuracy_score=accuracy_score, f1_score=f1_score,
              tqdm=tqdm, Dataset=torch.utils.data.Dataset, Image=Image)
    exec(definitions, ns)
    return ns


def test_original_checksum():
    manifest = json.loads((ROOT/'docs/source_manifest.json').read_text())
    assert hashlib.sha256((ROOT/'notebooks/main_resnet18_experiments.ipynb').read_bytes()).hexdigest() == manifest['sha256']


@pytest.mark.parametrize('kind',['baseline_resnet18','se_resnet18'])
def test_architecture_and_old_weights_parity(kind):
    ns = original_namespace()
    torch.manual_seed(42)
    old = ns['create_model'](kind,16,0.3,pretrained=False).eval()
    torch.manual_seed(42)
    new = create_model(kind,16,pretrained=False).eval()
    assert old.state_dict().keys() == new.state_dict().keys()
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(2,3,32,32)
    with torch.no_grad():
        torch.testing.assert_close(old(x),new(x),rtol=0,atol=0)
    if kind == 'se_resnet18':
        assert sum(isinstance(m, SEBlock) for m in new.modules()) == 8
    assert all(p.requires_grad for p in new.parameters())


def test_original_epoch_parity():
    ns = original_namespace()
    torch.manual_seed(42)
    old = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12,10))
    new = copy.deepcopy(old)
    x, y = torch.randn(4,3,2,2),torch.tensor([0,1,2,3])
    loader = DataLoader(TensorDataset(x,y),batch_size=2,shuffle=False)
    opt1, opt2 = [torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4) for m in [old,new]]
    a=ns['train_one_epoch'](old,loader,torch.nn.CrossEntropyLoss(),opt1,'cpu')
    b=train_one_epoch(new,loader,torch.nn.CrossEntropyLoss(),opt2,'cpu')
    assert a == b
    for a,b in zip(old.parameters(),new.parameters()): torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert ns['validate'](old,loader,torch.nn.CrossEntropyLoss(),'cpu') == validate(new,loader,torch.nn.CrossEntropyLoss(),'cpu')



def test_baseline_se_conditions():
    a=load_config(ROOT/'configs/baseline.yaml')
    b=load_config(ROOT/'configs/se_resnet18.yaml')
    for c in [a,b]:
        c.pop('experiment')
        c.pop('inference', None)  # Saved weight links do not affect training conditions.
        c['model'].pop('type')
    assert a == b
    assert a['training']['epochs'] == 5
    assert a['training']['learning_rate'] == a['training']['weight_decay'] == 1e-4
    assert a['training']['batch_size'] == 32
    assert a['model']['reduction'] == 16


def test_transforms_original_parity():
    c=load_config(ROOT/'configs/se_resnet18.yaml')['transforms']
    from torchvision import transforms as T
    original=T.Compose([T.Resize((224,224)),T.RandomRotation(degrees=5),
                         T.ColorJitter(brightness=.1,contrast=.1),T.ToTensor(),
                         T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    image=Image.new('RGB',(90,65),(120,80,40))
    new,_=create_transforms(c)
    torch.manual_seed(42);x=original(image)
    torch.manual_seed(42);y=new(image)
    torch.testing.assert_close(x,y,rtol=0,atol=0)


def synthetic_config(tmp):
    c=load_config(ROOT/'configs/se_resnet18.yaml')
    c['model']['pretrained']=False
    c['tracking']['enabled']=False
    c['training'].update(device='cpu',epochs=1,batch_size=2)
    c['transforms'].update(height=32,width=32)
    c['data'].update(root=str(tmp/'data'),splits=str(tmp/'splits'),strict_splits=False,num_workers=0)
    c['output']={'weights':str(tmp/'weights'),'results':str(tmp/'results')}
    (tmp/'splits').mkdir()
    for split in ['train','val','test']:
        rows=[]
        for i in range(2):
            filename=f'{split}_{i}.jpg'
            rows.append(dict(subject=split,classname=f'c{i}',img=filename,label=i))
            # Test image deliberately absent: training must never open it.
            if split != 'test':
                path=tmp/'data/imgs/train'/f'c{i}'/filename
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(36,36),(50+i*100,40,80)).save(path)
        pd.DataFrame(rows).to_csv(tmp/'splits'/f'{split}.csv',index=False)
    return c


def test_leakage_rejected():
    a=pd.DataFrame([dict(subject='p1',classname='c0',img='a.jpg',label=0)])
    b=pd.DataFrame([dict(subject='p1',classname='c1',img='b.jpg',label=1)])
    with pytest.raises(ValueError,match='Leakage'):
        validate_splits({'train':a,'val':b},strict=False)


def test_train_resume_and_prediction(tmp_path):
    c=synthetic_config(tmp_path)
    summary=train(c)
    assert Path(summary['weights']).is_file()
    assert summary['split']=='val'
    with Image.new('RGB',(40,40)) as im:
        output=Predictor(c,summary['weights']).predict(im)
    assert len(output['probabilities'])==10
    assert sum(output['probabilities'])==pytest.approx(1.0,abs=1e-6)
    c['training']['epochs']=2
    resumed=train(c,resume=summary['last_checkpoint'])
    assert resumed['run_id']==summary['run_id']
    history=pd.read_csv(Path(c['output']['results'])/summary['run_id']/'training_history.csv')
    assert history.epoch.tolist()==[1,2]
    # Compare resumed final state against an uninterrupted two-epoch run.
    continuous=copy.deepcopy(c)
    continuous['output']={'weights':str(tmp_path/'other_weights'),'results':str(tmp_path/'other_results')}
    full=train(continuous)
    a=torch.load(resumed['last_checkpoint'],weights_only=False,map_location='cpu')['model']
    b=torch.load(full['last_checkpoint'],weights_only=False,map_location='cpu')['model']
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
    bad=copy.deepcopy(c);bad['training']['learning_rate']=1e-3
    with pytest.raises(ValueError,match='differ'):
        train(bad,resume=summary['last_checkpoint'])


def test_test_evaluation_locked(monkeypatch):
    from src.evaluate import main
    monkeypatch.setattr('sys.argv',['evaluate','--config','irrelevant','--weights','x','--split','test','--output','x'])
    with pytest.raises(SystemExit) as exc:main()
    assert exc.value.code==2
