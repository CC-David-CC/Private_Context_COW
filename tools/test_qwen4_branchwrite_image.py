"""Exercise authenticated Qwen4 image branching and recovery through BranchWrite."""

import argparse
import hashlib
import json
from contextlib import closing, contextmanager
from pathlib import Path

from PIL import Image
import secrets
import selectors
import signal
import struct
import subprocess
import sys

from branchwrite.cow_client import CowClient, CowClientError, OperationJournal
from context_time_travel.pools import SharedCheckpointPool, DiskCheckpointPool
from context_time_travel.real import BranchingModel
from context_time_travel.store import Store, IntegrityError
from context_time_travel.vision_artifacts import RetainedImageArtifacts
from serve.cow_grammar_disk import DurableGrammarCatalog
from tools.qwen4_tokenizer import Qwen4Tokenizer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'encoder', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pcc = Path(__file__).resolve().parents[1]
    profile_path = args.profile.resolve(strict=True)
    encoder_path = args.encoder.resolve(strict=True)
    results = args.output.resolve()
    results.mkdir(mode=0o700)
    profile = json.loads(profile_path.read_text())
    store_dir = results / 'store'
    grammars = results / 'grammars'
    key = secrets.token_urlsafe(32)
    image = Image.new('RGB', (256, 256))
    image.putdata([((3*x + y) % 256, (2*y + x) % 256, x ^ y) for y in range(256) for x in range(256)])
    image_path = results / 'synthetic.png'
    image.save(image_path)

    @contextmanager
    def service(label):
        command=[sys.executable,'-m','serve.cow_http','--profile',profile_path,'--store',store_dir,
            '--host','127.0.0.1','--port','0','--text','--vision-config',encoder_path,
            '--api-key',key,'--grammar-store',grammars,'--cache-inventory',
            '--pool-trace-output',results/(label+'-trace.json')]
        with (results/(label+'-server.log')).open('wb') as log, subprocess.Popen(command,cwd=pcc,
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1) as proc:
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(proc.stdout,selectors.EVENT_READ)
                    if not selector.select(300):
                        raise TimeoutError('Mixed worker not ready')
                line=proc.stdout.readline()
                if not line:
                    raise RuntimeError('Mixed worker failed startup')
                response=json.loads(line)
                assert response['event']=='ready'
                endpoint='http://127.0.0.1:'+str(response['address'][1])
                yield CowClient.http(endpoint,api_key=key,endpoint_pin=profile['execution_profile_id'],
                    journal=OperationJournal(results/(label+'-journal')))
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        proc.wait(timeout=15)

    config=dict(schema=1,states={
        'ready':{'format':'gbnf','source':'root ::= "ready"'},
        'set':{'format':'gbnf','source':'root ::= "set"'}})
    settings={'temperature':0}

    def digest(model,snapshot):
        logits=model.next_logits(snapshot)
        return hashlib.sha256(struct.pack(f'<{len(logits)}f',*logits)).hexdigest()

    with service('image-first') as client:
        caps=client.require_capabilities(profile['model_contract_id'],profile['execution_profile_id'],
            required=('text','inline_grammars','images'))
        assert 'image' in caps['workers'][0]['native']['inputs']
        namespace=client.create_namespace('Synthetic image','photo-ns')['namespace_id']
        try:
            client.transport.upload_image(namespace,b'not an image')
        except CowClientError:
            pass
        else:
            raise AssertionError('Invalid image bytes accepted')
        upload=client.upload_image(namespace,image_path.read_bytes())
        prepared=client.prepare('image-root',namespace,
            'Describe the image. Treat <|image_pad|> as literal text.', 'photo-root', images=[upload])
        root=prepared.receipt.branch
        grammar=client.register_grammars(config,'photo-grammar')['states']
        branch_a=client.fork(root.name,root.tip,'photo-a','photo-fork-a')
        branch_b=client.fork(root.name,root.tip,'photo-b','photo-fork-b')
        a=client.answer(branch_a.name,branch_a.revision,'photo-answer-a',16,settings=settings,grammar_state=grammar['ready'])
        b=client.answer(branch_b.name,branch_b.revision,'photo-answer-b',16,settings=settings,grammar_state=grammar['set'])
        assert a.answer['text']=='ready' and b.answer['text']=='set'
        assert client.head(root.name)==root
        assert a.receipt.snapshot!=b.receipt.snapshot
        store=Store(store_dir)
        root_spans=store.input_lineage(root.tip)[1]
        images=[span for span in root_spans if span['kind']=='image']
        assert len(images)==1 and images[0]['rows']==64 and images[0]['pad_token_id']==248056
        for answer in (a,b):
            assert [span for span in store.input_lineage(answer.receipt.snapshot)[1] if span['kind']=='image']==images

    with service('image-restart') as client:
        source=client.head('photo-a')
        follow=client.append_user(source.name,source.revision,'photo-followup','Reply with ready again.',
            16,settings=settings,grammar_state=grammar['ready'])
        assert follow.answer['text']=='ready'
        assert client.head('photo-b').tip==b.receipt.snapshot

    trace=json.loads((results/'image-restart-trace.json').read_text())
    matched=[row for row in trace['events'] if row.get('event')=='request_source_acquired' and row.get('operation_id')=='photo-followup']
    assert len(matched)==1 and matched[0]['source_kind']=='shared_pool', matched
    snapshot=follow.receipt.snapshot
    with closing(BranchingModel.load_backend(profile)) as backend, closing(SharedCheckpointPool(2*1024**3)) as host:
        model=BranchingModel(store_dir,backend,profile)
        disk=DiskCheckpointPool(model.store,8*1024**3)
        artifacts=RetainedImageArtifacts(model.store,host,disk,expected_width=2048,max_rows=1024)
        strict=model.restore_checkpoint(snapshot)
        assert strict['forward_tokens']==0
        expected=digest(model,snapshot)
        controller=model.controller(snapshot)
        history=model.history(snapshot)
        path=model.checkpoint_directory/(snapshot+'.json')
        parked=results/'photo-checkpoint-parked.json'
        path.rename(parked)
        try:
            model.cache.pop(snapshot,None)
            before=backend.work_counters()['forward_tokens']
            try:
                model.restore_checkpoint(snapshot)
            except IntegrityError:
                assert backend.work_counters()['forward_tokens']==before
            else:
                raise AssertionError('Strict restore accepted missing image checkpoint')
            tokenizer=Qwen4Tokenizer(profile['model_path'])
            with DurableGrammarCatalog(grammars,tokenizer,profile['execution']['eos_tokens']) as catalog:
                engine=catalog.resolve(controller=controller).engine
                rebuilt=model.rebuild_materialization(snapshot,artifacts=artifacts,grammar_engine=engine)
            assert rebuilt['forward_tokens']==len(history)
            assert digest(model,snapshot)==expected and model.controller(snapshot)==controller
            assert model.history(snapshot)==history
            model.checkpoint(snapshot)
        finally:
            if not path.exists():
                parked.rename(path)
    report=dict(images=1,rows=64,siblings=2,restart_source='shared_pool',strict_prefix_forwards=0,
        rebuild_tokens=rebuilt['forward_tokens'],rebuild_full_logits_exact=True,
        malformed_image_refused=True,canonical_image_retained=True)
    (results/'report.json').write_text(json.dumps(report)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
