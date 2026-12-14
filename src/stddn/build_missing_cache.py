from pathlib import Path
import sys
from benchmark_refresh import build_config
from st_supervisor import Trainer

for dataset in sys.argv[1:]:
    config = build_config(dataset, 'baseline', 8, False, 2, None, .5, 0.)
    final = Path(config.data_dict_path)
    if final.exists():
        print('Reusing', final, flush=True)
        continue
    temp = final.with_suffix('.partial')
    assert not temp.exists(), temp
    config.data_dict_path = str(temp)
    config.rebuild_dataset = True
    trainer = Trainer(config)
    assert len(trainer.finetune_valid_list) and temp.stat().st_size > 0
    assert not final.exists()
    temp.rename(final)
    print('Ready', dataset, final.stat().st_size, len(trainer.finetune_valid_list), flush=True)
    del trainer
