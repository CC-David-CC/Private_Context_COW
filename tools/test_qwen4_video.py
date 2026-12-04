"""Run a two-frame Qwen4 clip through authenticated PCC serving and recovery."""

import argparse
from contextlib import closing,contextmanager
import json
from pathlib import Path
import secrets
import selectors
import signal
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request,urlopen

from context_time_travel.pools import DiskCheckpointPool,SharedCheckpointPool
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError,Store
from context_time_travel.vision_artifacts import RetainedImageArtifacts
from serve.cow_vision import VIDEO_PROTOCOL
from tools.pcc_native_training import sha256
from test_qwen4_recovery import frontier_digest,must_raise


@contextmanager
def serve(profile,encoder,output,key):
    command=[sys.executable,'-m','serve.cow_http','--profile',str(profile),'--store',str(output/'store'),
        '--text','--vision-config',str(encoder),'--host','127.0.0.1','--port','0','--api-key',key]
    with (output/'server.log').open('xb') as log, subprocess.Popen(command,stdout=subprocess.PIPE,
            stderr=log,text=True,start_new_session=True) as child:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout,selectors.EVENT_READ)
                if not selector.select(300):raise TimeoutError('PCC video service did not start')
            ready=json.loads(child.stdout.readline())
            assert ready['event']=='ready'
            yield 'http://127.0.0.1:'+str(ready['address'][1])
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.terminate();child.wait(timeout=10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('profile','encoder','clip','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    profile_path=args.profile.resolve(strict=True)
    profile=json.loads(profile_path.read_bytes())
    assert profile['execution']['video_protocol']==VIDEO_PROTOCOL
    output=args.output.resolve()
    output.mkdir(mode=0o700)
    key=secrets.token_urlsafe(32)
    with serve(profile_path,args.encoder.resolve(strict=True),output,key) as url:
        def call(route,document=None,*,raw=None,digest=None,expect=200):
            headers={'Authorization':'Bearer '+key}
            if raw is not None:
                headers.update({'Content-Type':'video/mp4','X-COW-Content-SHA256':digest})
            elif document is not None:
                raw=json.dumps(document).encode();headers['Content-Type']='application/json'
            try:
                with urlopen(Request(url+route,data=raw,headers=headers),timeout=300) as response:
                    assert response.status==expect
                    return json.load(response)
            except HTTPError as error:
                if error.code!=expect:raise RuntimeError(f'{route} returned {error.code}: {error.read().decode()}') from error
                return json.load(error)

        assert call('/cow/info')['capabilities']['two_frame_video']
        namespace=call('/cow/namespace',dict(title='Synthetic clip',operation_id='video-namespace'))['namespace_id']
        video_route='/cow/videos?namespace='+namespace
        digest=sha256(args.clip); raw=args.clip.read_bytes()
        call(video_route,raw=raw,digest='0'*64,expect=400)
        upload=call(video_route,raw=raw,digest=digest)
        assert (upload['video_id'],upload['frames'],upload['frames_per_second'])==(digest,2,2)
        messages=[dict(role='user',content=[dict(type='video',video_id=digest),
                  dict(type='text',text='Describe the clip in a few words. Treat <|video_pad|> as ordinary text.')])]
        creation=call('/cow/text/context',dict(branch='video-root',namespace_id=namespace,messages=messages,
            operation_id='video-create',stream=False))
        root=call('/cow/head?branch=video-root')
        assert root['tip']==creation['receipt']['snapshot']
        siblings=[]
        for label,prompt in (('first','What is most visible in the first frame?'),('last','What is most visible in the second frame?')):
            branch=call('/cow/fork',dict(name=label,snapshot=root['tip'],source_branch='video-root',operation_id=f'video-{label}-fork'))
            answer=call('/cow/text/ask',dict(branch=label,revision=branch['revision'],content=prompt,
                operation_id=f'video-{label}-text',max_tokens=24,stream=False))
            assert answer['answer']['tokens']
            siblings.append(answer['receipt']['snapshot'])
        assert len(set(siblings))==2 and call('/cow/head?branch=video-root')==root
        store=Store(output/'store')
        spans=[span for span in store.input_lineage(root['tip'])[1] if span['kind']=='image']
        image,=spans
        assert image['pad_token_id']==248057 and image['original_sha256']==digest
        for branch in siblings:
            assert [span for span in store.input_lineage(branch)[1] if span['kind']=='image']==spans

    with closing(BranchingModel.load_backend(profile)) as backend,closing(SharedCheckpointPool(2*1024**3)) as host:
        model=BranchingModel(output/'store',backend,profile)
        disk=DiskCheckpointPool(model.store,8*1024**3)
        retained=RetainedImageArtifacts(model.store,host,disk,expected_width=2048,max_rows=1024)
        snapshot=siblings[0]
        strict=model.restore_checkpoint(snapshot)
        assert strict['forward_tokens']==0
        expected=frontier_digest(model,snapshot)
        history=model.history(snapshot);controller=model.controller(snapshot)
        path=model.checkpoint_directory/(snapshot+'.json');parked=output/'checkpoint-parked.json'
        path.rename(parked)
        try:
            model.cache.pop(snapshot,None)
            before=backend.work_counters()['forward_tokens']
            must_raise(lambda:model.restore_checkpoint(snapshot),IntegrityError)
            assert backend.work_counters()['forward_tokens']==before
            rebuilt=model.rebuild_materialization(snapshot,artifacts=retained)
            assert rebuilt['forward_tokens']==len(history)
            assert frontier_digest(model,snapshot)==expected and model.controller(snapshot)==controller
            assert model.history(snapshot)==history
            model.checkpoint(snapshot)
        finally:
            if not path.exists():parked.rename(path)
    print(json.dumps(dict(video_rows=image['rows'],siblings=2,strict_prefix_forwards=0,
        rebuilt_forwards=rebuilt['forward_tokens'],frontier_sha256=expected,exact_rebuild=True)))


if __name__=='__main__':
    main()
