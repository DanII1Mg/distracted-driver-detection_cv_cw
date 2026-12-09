import sys
from types import SimpleNamespace
import pytest
from src.tracking import Tracker, log_evaluation


class FakeTask:
    def __init__(self):self.calls=[];self.fail=False
    def connect(self,*args,**kwargs):self.calls.append(('connect',kwargs))
    def upload_artifact(self,*args,**kwargs):
        self.calls.append(('artifact',args))
        return not self.fail
    def get_output_log_web_page(self):return "https://example.test/task"
    def get_logger(self):return self
    def report_scalar(self,**kwargs):self.calls.append(('scalar',kwargs))
    def report_confusion_matrix(self,**kwargs):self.calls.append(('matrix',kwargs))
    def report_table(self,**kwargs):self.calls.append(('table',kwargs))
    def flush(self):self.calls.append(('flush',None))
    def close(self):self.calls.append(('close',None))
    def mark_failed(self,**kwargs):self.calls.append(('failed',None))
    def mark_stopped(self,**kwargs):self.calls.append(('stopped',None))


def install(monkeypatch,task):
    fake=SimpleNamespace(Task=SimpleNamespace(init=lambda **kwargs:task,TaskTypes=SimpleNamespace(training='training', testing='testing')))
    monkeypatch.setitem(sys.modules,'clearml',fake)


def test_tracking_contract(monkeypatch,tmp_path):
    task=FakeTask();install(monkeypatch,task)
    tracker=Tracker({'tracking':dict(enabled=True,project='project'),'experiment':dict(name='test'),
                     'data':dict(splits=str(tmp_path))},{'train':{'sha256':'fixture'}})
    tracker.epoch(1,[1,.5,.4],[2,.4,.3])
    assert len([c for c in task.calls if c[0]=='scalar'])==6
    tracker.close()
    assert task.calls[-1][0]=='close'


def test_tracking_upload_failure_closes_task(monkeypatch,tmp_path):
    task=FakeTask();task.fail=True;install(monkeypatch,task)
    with pytest.raises(RuntimeError,match='upload failed'):
        Tracker({'tracking':dict(enabled=True,project='project'),'experiment':dict(name='test'),
                 'data':dict(splits=str(tmp_path))},{'train':{}})
    assert ('failed',None) in task.calls
    assert task.calls[-1][0]=='close'


@pytest.mark.parametrize('split', ['val', 'test'])
def test_saved_evaluation_upload(monkeypatch, tmp_path, split):
    import json
    import numpy as np
    import pandas as pd
    task = FakeTask()
    install(monkeypatch, task)
    weights = tmp_path / 'model_best.pth'
    weights.write_bytes(b'fixture weights')
    output = tmp_path / 'evaluation'
    output.mkdir()
    result = dict(split=split, accuracy=.83, f1_macro=.82, weights=str(weights),
                  config={'tracking': {'project': 'project'}, 'model': {'type': 'se_resnet18'}})
    (output / 'evaluation.json').write_text(json.dumps(result))
    np.save(output / 'confusion_matrix.npy', np.zeros((10, 10), dtype=int))
    for name in ['classification_report', 'driver_metrics']:
        pd.DataFrame({'value': [1]}).to_csv(output / f'{name}.csv', index=False)
    assert log_evaluation(output) == 'https://example.test/task'
    scalars = [value for kind, value in task.calls if kind == 'scalar']
    assert len(scalars) == 2
    assert {v['series'] for v in scalars} == {'Test' if split == 'test' else 'Validation'}
    assert {v['value'] for v in scalars} == {.83, .82}
    assert ('artifact', ('evaluated_weights', str(weights))) in task.calls
    assert task.calls[-1][0] == 'close'
    task.fail = True
    with pytest.raises(RuntimeError, match='upload failed'):
        log_evaluation(output)
    assert ('failed', None) in task.calls
    assert task.calls[-1][0] == 'close'
