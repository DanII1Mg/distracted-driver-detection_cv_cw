"""ClearML is optional for offline smoke tests, enabled in research configurations."""
from pathlib import Path


class Tracker:
    def __init__(self, config, metadata):
        self.task = None
        if config['tracking']['enabled']:
            from clearml import Task
            self.task = Task.init(project_name=config['tracking']['project'],
                                  task_name=config['experiment']['name'],
                                  task_type=Task.TaskTypes.training,
                                  reuse_last_task_id=False, output_uri=True)
            try:
                self.task.connect(config, name='Training configuration')
                self.task.connect(metadata, name='Dataset')
                for name in metadata:
                    self.artifact(f'{name}_split', Path(config['data']['splits']) / f'{name}.csv')
            except BaseException as exc:
                self.close(exc)
                raise

    def artifact(self, name, path):
        if self.task and not self.task.upload_artifact(name, str(path), wait_on_upload=True):
            raise RuntimeError(f'ClearML artifact upload failed: {name}')

    def epoch(self, epoch, train, val):
        if self.task:
            for title, tr, va in zip(('Loss', 'Accuracy', 'F1-macro'), train, val):
                for series, value in [('Train', tr), ('Validation', va)]:
                    self.task.get_logger().report_scalar(title=title, series=series, value=value, iteration=epoch)

    def evaluation(self, report, drivers, cm, epoch):
        if self.task:
            from .constants import CLASS_NAMES
            log = self.task.get_logger()
            log.report_confusion_matrix(title='Confusion Matrix', series='Validation', matrix=cm,
                                        iteration=epoch, xaxis='Predicted class', yaxis='True class',
                                        xlabels=list(CLASS_NAMES), ylabels=list(CLASS_NAMES))
            log.report_table(title='Classification report', series='Validation', iteration=epoch, table_plot=report.reset_index())
            log.report_table(title='Metrics per driver', series='Validation', iteration=epoch, table_plot=drivers)

    def close(self, error=None):
        if self.task:
            if isinstance(error, KeyboardInterrupt):
                self.task.mark_stopped(status_reason='Interrupted by user')
            elif error:
                self.task.mark_failed(status_reason=type(error).__name__)
            self.task.get_logger().flush()
            self.task.close()


def log_evaluation(directory):
    """Upload a saved evaluation; does not load or run the model."""
    import json
    import hashlib
    import numpy as np
    import pandas as pd
    from clearml import Task
    from .constants import CLASS_NAMES

    directory = Path(directory)
    result = json.loads((directory / 'evaluation.json').read_text())
    config = result['config']
    weights = Path(result['weights'])
    weights_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    series = 'Test' if result['split'] == 'test' else 'Validation'
    task = Task.init(project_name=config['tracking']['project'],
                     task_name=f"{config['model']['type']} — {series} evaluation",
                     task_type=Task.TaskTypes.testing,
                     reuse_last_task_id=False, output_uri=True)
    try:
        task.connect(result, name='Evaluation')
        task.connect({'weights_sha256': weights_hash}, name='Evaluated weights')
        logger = task.get_logger()
        for title, key in [('Accuracy', 'accuracy'), ('F1-macro', 'f1_macro')]:
            logger.report_scalar(title=title, series=series, value=result[key], iteration=0)
        logger.report_confusion_matrix(title='Confusion Matrix', series=series,
            matrix=np.load(directory / 'confusion_matrix.npy'), iteration=0,
            xaxis='Predicted class', yaxis='True class',
            xlabels=list(CLASS_NAMES), ylabels=list(CLASS_NAMES))
        for title, filename in [('Classification report', 'classification_report.csv'),
                                ('Metrics per driver', 'driver_metrics.csv')]:
            logger.report_table(title=title, series=series, iteration=0,
                                table_plot=pd.read_csv(directory / filename))
        artifacts = [('evaluated_weights', weights)] + [
            (path.name, path) for path in sorted(directory.iterdir()) if path.is_file()]
        for name, path in artifacts:
            if not task.upload_artifact(name, str(path), wait_on_upload=True):
                raise RuntimeError(f'ClearML artifact upload failed: {path.name}')
        logger.flush()
        return task.get_output_log_web_page()
    except KeyboardInterrupt:
        task.mark_stopped(status_reason='Evaluation upload interrupted')
        raise
    except Exception:
        task.mark_failed(status_reason='Evaluation upload failed')
        raise
    finally:
        task.close()
