"""Independently replay each served continuation and verify its durable frontier."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from context_time_travel.store import Store
from context_time_travel.input_spans import history_for_snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('evidence',type=Path)
    args=parser.parse_args()
    config=json.loads(args.profile.read_text())
    store=Store(args.campaign/'store')
    args.evidence.mkdir(mode=0o700)
    root=store.head('warehouse-root')
    prefix=history_for_snapshot(store,root.tip)
    for run in sorted(args.campaign.glob('trial-*.json')):
        for item in json.loads(run.read_text()):
            name=run.stem+'-'+item['agent']
            snapshot=item['snapshot']; history=list(history_for_snapshot(store,snapshot))
            assert history==list(prefix)+item['suffix']+item['output']
            directory=args.campaign/'store'/'checkpoints'
            manifest=json.loads((directory/(snapshot+'.json')).read_bytes())['manifest']
            assert manifest['execution_profile_id']==config['execution_profile_id']
            assert manifest['model_contract_id']==config['model_contract_id']
            assert manifest['consumed']==len(history)
            file=directory/(manifest['payload_sha256']+'.state')
            with file.open('rb') as payload:
                assert hashlib.file_digest(payload,'sha256').hexdigest()==manifest['payload_sha256']
                payload.seek(manifest['state_bytes']); frontier=payload.read()
            assert len(frontier)==248320*4
            command=config['execution']['oracle_command'].copy()
            command.insert(4,str(args.evidence/(name+'.f32')))
            command+=['--last',*map(str,history)]
            started=time.monotonic()
            result=subprocess.run(command,check=True,stdout=subprocess.PIPE,text=True)
            elapsed=time.monotonic()-started
            report=json.loads(result.stdout)
            assert report['forward_tokens']==len(history)
            assert (args.evidence/(name+'.f32')).read_bytes()==frontier
            print(json.dumps(dict(agent=item['agent'],prefix=len(prefix),fresh_forwards=len(history),
                shared_forwards=item['work']['forward_tokens'],fresh_seconds=elapsed,
                shared_seconds=item['elapsed_seconds'],exact_final_logits=True)),flush=True)


if __name__=='__main__':
    main()
