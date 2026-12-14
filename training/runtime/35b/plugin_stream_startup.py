# Avoid materializing a 50k shuffle buffer only to print a startup sample.
# Streaming training still uses the original iterator, seed and buffer size.
from swift.pipelines.train.sft import SwiftSft
_original = SwiftSft._show_dataset
def _show(self, train_dataset, val_dataset):
    if self.args.streaming:
        print('[startup] skip display-only streaming sample; actual loader unchanged', flush=True)
        return
    return _original(self, train_dataset, val_dataset)
SwiftSft._show_dataset = _show
