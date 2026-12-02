from pathlib import Path
import io
import json
import zipfile
import hashlib
from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import cv2
import nbformat
import numpy as np
import pytest
import requests
import yaml

from chirla_wisenet.annotations import parse, normalize, quality
from chirla_wisenet.builder import finalize, process, restore, run, selected_rows, timestamp_warnings
from chirla_wisenet.core import (Stop, digest, fingerprint, group_map, load_configs, materialize_yolo_yaml,
                                 read_json, save, tree_hashes, verify_lock)
from chirla_wisenet.qa import assemble, audit, make_previews
from chirla_wisenet.review import candidate_review
from chirla_wisenet.sampling import NearIndex, allocate, choose
from chirla_wisenet.sources import ChirlaSource, RangeFile, WiseSource, response_status

ROOT = Path(__file__).resolve().parents[1]


def test_configs_and_notebook_bundle():
    configs = load_configs(ROOT/'config')
    assert len(group_map(configs['splits'])) == 21
    assert sum(n for v in configs['dataset']['quotas'].values() for n in v.values()) == 31500
    path = ROOT/'notebooks/01_Build_Dataset.ipynb'
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == 'code':
            compile(cell.source, cell.id, 'exec')
            assert cell.outputs == [] and cell.execution_count is None
    scope = {'BASE': ROOT}
    exec(book.cells[2].source.split('package_root =')[0], scope)
    with zipfile.ZipFile(io.BytesIO(scope['payload'])) as z:
        for filename in z.namelist():
            assert z.read(filename).decode() == (ROOT/filename).read_text(encoding='utf-8')


def test_last_notebook_cell_keeps_noisy_worker_output_in_file(tmp_path, capsys):
    import subprocess
    import sys

    book = nbformat.read(ROOT / 'notebooks/01_Build_Dataset.ipynb', as_version=4)
    helper = book.cells[-2].source.split('def worker_call', 1)[1].split('\nworker_call(', 1)[0]
    scope = dict(BASE=tmp_path, INPUT=tmp_path, package_root=tmp_path, site_dir=tmp_path,
                 CODE_ID='fixture', json=json, sys=sys, subprocess=subprocess, worker_setup='')
    for name in ('TERMS_CONFIRMED', 'INPUT_CHECK_ONLY', 'CHIRLA_ROOT', 'CHIRLA_FROM_HF', 'WISE_ARCHIVE',
                 'WISE_FROM_4TU', 'WISE_FULL_FALLBACK', 'SOURCE_TRIAGE', 'SKIP_VISUAL_REVIEW', 'VISUAL_REVIEW',
                 'RESUME_RUN', 'PROBE_VIDEOS', 'PREVIOUS_EVIDENCE', 'PREVIOUS_EVIDENCE_ONLY', 'WISE_BBOX_STUDY',
                 'WISE_BBOX_REVIEW', 'WISE_BASELINE_METADATA'):
        scope[name] = None
    exec('def worker_call' + helper, scope)
    worker_call = scope['worker_call']
    output = tmp_path / 'cw_builder'
    status_path = output / 'latest_status.json'

    def noisy_worker(_, **args):
        body = ("import sys; from pathlib import Path; "
                "print('stdout spam ' * 20000); print('stderr spam ' * 20000, file=sys.stderr); "
                f"Path({str(status_path)!r}).write_text({json.dumps(dict(status='BLOCKED', detail='x'*5000))!r})")
        return worker_call(body, **args)

    scope['worker_call'] = noisy_worker
    exec(book.cells[-1].source, scope)
    visible = capsys.readouterr().out
    assert len(visible) < 1000 and 'BLOCKED' in visible and 'spam' not in visible
    log = (output / 'latest_builder.log').read_text()
    assert 'stdout spam' in log and 'stderr spam' in log

    scope['worker_call'] = lambda _, **args: worker_call('raise SystemExit(4)', **args)
    with pytest.raises(RuntimeError, match='exited with code 4'):
        exec(book.cells[-1].source, scope)
    assert 'NO_RESULT' in capsys.readouterr().out and not status_path.exists()


def test_chirla_bbox_and_frame_alignment():
    rows, _ = parse({'1':[{'id': -40, 'BboxP':[10,20,40,80], 'BboxF':[1,2,3,4]}], '2':[]}, 'chirla', 'x.avi', 1)
    assert rows[0].boxes == ((10,20,40,80),)
    assert normalize(rows[0].boxes,100,100)[0][0] == (.25,.5,.3,.6)
    assert quality(rows[1], {}, 'chirla') == 'empty_unverified'
    rows, _ = parse({'1':[{'BboxP':[10,20,40,80], 'crowd':True}]}, 'chirla', 'x.avi', 1)
    assert quality(rows[0], {}, 'chirla') == 'ignore_or_invalid'
    with pytest.raises(Stop, match='annotation'):
        parse({'0': []}, 'chirla', 'x.avi', 1)


def wise_doc():
    return dict(video='x.avi',resolution=[dict(width=100.,height=100.)], frames=[
        dict(frameNumber=i, deviceID='SmartCamera_1', inXSDDateTime='2017-04-24T12:15:00Z',
             detections=[dict(**{'class':'person'},imageAlgorithm='groundtruth',xywh=[10,20,30,60])]) for i in (20,21)])


def test_wise_manual_and_propagation_filter():
    rows, md = parse(wise_doc(),'wisenet','p/x.avi',0)
    assert rows[20].boxes == ((10,20,40,80),)
    assert md['dimensions'] == [100,100]
    assert quality(rows[21], {}, 'wisenet') == 'propagation_unknown'
    cfg = load_configs(ROOT/'config')['dataset']
    info = dict(source_frames=22,width=100,height=100,fps=30)
    val, reasons = selected_rows(rows, {'direct':{'indices':[20]}}, dict(source='wisenet',split='val',video='x.avi'),info,5,cfg)
    assert list(val) == [20] and reasons['propagation_unknown'] == 1 and reasons['no_annotation'] == 20
    with pytest.raises(Stop, match='outside'):
        selected_rows(rows,{},dict(source='wisenet',split='val',video='x.avi'),info|{'source_frames':20},5,cfg)
    bad = wise_doc()
    bad['frames'][0]['detections'][0]['imageAlgorithm'] = 'YOLO'
    with pytest.raises(Stop):
        parse(bad,'wisenet','x.avi',0)


@pytest.mark.parametrize('boxes', [[(0,0,0,5)],[(0,0,float('nan'),5)],[(0,0,5,5),(0,0,5,5)],[(-30,0,20,20)]])
def test_reject_invalid_boxes(boxes):
    with pytest.raises(ValueError):
        normalize(boxes,100,100)


def test_split_overlap_rejected():
    with pytest.raises(Stop) as err:
        group_map({'chirla':{'train':['seq_000'],'val':['seq_000'],'test':['seq_002']}})
    assert err.value.code == 'LEAKAGE_STOP'


def test_source_authorization_and_no_range():
    r = requests.Response()
    r.status_code = 401
    with pytest.raises(Stop) as err:
        response_status(r,hf=True)
    assert err.value.code == 'SOURCE_ACCESS_REQUIRED'
    with pytest.raises(Stop) as err:
        RangeFile(Mock(get=lambda *a, **k: nullcontext(Mock(status_code=200))),
                  dict(size=100,url='https://example.test/z',etag='"id"'))
    assert err.value.code == 'WISE_RANGE_UNAVAILABLE'


def test_range_zip_reader_and_pinned_fallback(tmp_path):
    zpath = tmp_path/'data.zip'
    with zipfile.ZipFile(zpath,'w') as z:
        z.writestr('wisenet_dataset/LICENSE.txt','fixture')
        z.writestr('wisenet_dataset/video_sets/set_1/video1_1.avi',b'fixture')
        z.writestr('wisenet_dataset/manual_annotations/people_detection/set_1/video1_1.json','{}')
    data = zpath.read_bytes()
    def get(url, **opts):
        lo,hi = map(int, opts['headers']['Range'].split('=')[1].split('-'))
        r=Mock(status_code=206)
        r.headers = {'Content-Range':f'bytes {lo}-{hi}/{len(data)}','ETag':'"id"'}
        r.iter_content.return_value = iter([data[lo:hi+1]])
        from contextlib import nullcontext
        return nullcontext(r)
    spec = dict(url='https://example.test/z',size=len(data),etag='"id"',md5=digest(zpath,'md5'))
    for local in (None,zpath):
        source=WiseSource(Mock(get=get),spec,local,tmp_path,0)
        v, = source.inventory()
        with source.stage(v['annotation'],tmp_path,100,0) as path:
            assert path.read_text() == '{}'
        source.zip.close()
    with pytest.raises(Stop,match='MD5'):
        WiseSource(Mock(),spec|{'md5':'no'},zpath,tmp_path,0)


def test_masked_lfs_mirror_fixity(tmp_path):
    p=tmp_path/'fixture.avi'; p.write_bytes(b'abc123')
    pointer=f'version https://git-lfs.github.com/spec/v1\noid sha256:{digest(p)}\nsize 6\n'.encode()
    source=object.__new__(ChirlaSource)
    source.entries={p.name:dict(size=6,oid=hashlib.sha1(f'blob {len(pointer)}\0'.encode()+pointer).hexdigest(),
                               lfs=dict(oid='*'*64,pointerSize=len(pointer)))}
    source._verify(p,p.name)
    p.write_bytes(b'abc124')
    with pytest.raises(Stop):
        source._verify(p,p.name)


def test_near_hash_and_stable_sampling():
    idx = NearIndex(2)
    assert not list(idx.add(0,dict(image='a',split='train')))
    assert list(idx.add(3,dict(image='b',split='val')))[0][1] == 2
    assert not list(idx.add(0b111111111,dict(image='c',split='train')))
    rows = {i: i%2 for i in range(100)}
    a = choose(rows,15,6,42,True)
    assert a == choose(dict(reversed(list(rows.items()))),15,6,42,True)
    assert len(a) <= 15 and all(y-x>=6 for x,y in zip(a,a[1:]))


def test_manifest_and_runtime_yaml(tmp_path):
    root=tmp_path/'dataset'; root.mkdir()
    (root/'data.yaml').write_text('train: images/train\n')
    files=tree_hashes(root)
    save(root/'metadata/lock.json',dict(files=files,dataset_hash=fingerprint(files)))
    lock=verify_lock(root)
    target=materialize_yolo_yaml(root,tmp_path/'runtime.yaml',allowed=('train','val'))
    doc=yaml.safe_load(target.read_text())
    assert doc['path']==str(root) and 'test' not in doc and 'test' not in lock['files']
    (root/'data.yaml').write_text('changed')
    with pytest.raises(Stop,match='modified'):
        verify_lock(root)


def test_visual_review_rejects_leakage():
    with pytest.raises(Stop) as err:
        candidate_review(dict(candidate_id='x',leakage_found=True),'x',{})
    assert err.value.code == 'LEAKAGE_STOP'


def test_resume_and_status(tmp_path):
    mounted, work=tmp_path/'old',tmp_path/'new'; work.mkdir()
    save(mounted/'run.json',{'key':'x'})
    save(mounted/'shards/a/shard.json',{'foo':'bar'})
    restore(mounted,work,'x',0)
    assert read_json(work/'shards/a/shard.json') == {'foo':'bar'}
    with pytest.raises(Stop):
        restore(mounted,work,'wrong',0)
    output=tmp_path/'status'
    result=run({'output':output},ROOT/'config','fixture')
    assert result['status']=='BLOCKED' and result['code']=='TERMS_REVIEW_REQUIRED'
    assert read_json(output/'latest_status.json')['status']=='BLOCKED'


def test_avi_fixture_to_qa_and_cross_split_stop(tmp_path):
    p=tmp_path/'fixture.avi'
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'MJPG'), 10, (96,64))
    assert writer.isOpened()
    for i in range(20):
        pixels=np.random.default_rng(i).integers(0,256,(64,96,3),dtype=np.uint8)
        writer.write(pixels)
    writer.release()
    class Adapter:
        @contextmanager
        def stage(self,*args):
            yield p
    v = dict(source='chirla',group='seq_000',camera='camera_1',split='train',video='fixture.avi')
    cfg = load_configs(ROOT/'config')['dataset'] | {'reserve_bytes':0,'quotas':{'chirla':{'train':3}}}
    docs={str(i): [{'id':5,'BboxP':[10,15,45,55]}] for i in range(1,21)}
    shard=tmp_path/'shard'
    result=process(Adapter(),v,docs,{'base':1},3,cfg,tmp_path,shard)
    result['shard']=shard
    assert result['info']['source_frames']==20 and len(result['rows'])==3
    assert result['seek_probe']['seek_matches_sequential']
    root=tmp_path/'candidate'
    samples, _, _=assemble(root,[v],{v['video']:result},cfg)
    assert audit(root,samples)['chirla/train']['boxes']==3
    make_previews(root,samples,42)
    assert len(list((root/'previews').glob('*.jpg'))) >= 3
    other=v|{'split':'test','video':'different-name.avi'}
    with pytest.raises(Stop) as err:
        assemble(tmp_path/'duplicate',[v,other],{v['video']:result,other['video']:result|{'video_sha256':'different'}},cfg)
    assert err.value.code == 'LEAKAGE_STOP'


def test_timestamp_metadata_warning():
    items = [dict(source='wisenet', group=g, split=sp, inspection={'metadata': {'time_range': [
        '2017-04-24T12:15:00Z', '2017-04-24T12:16:00Z']}}) for g,sp in [('set_2','val'),('set_3','test')]]
    assert len(timestamp_warnings(items)) == 1


def test_finalize_does_not_mutate_candidate(tmp_path):
    candidate=tmp_path/'candidate'; candidate.mkdir()
    report=candidate/'DATASET_REPORT.md'
    report.write_text('Human overlay and serious-signal review: PENDING.')
    manifest={'candidate_id': fingerprint(tree_hashes(candidate))}
    visual=dict(candidate_id=manifest['candidate_id'], approved=True, reviewer='fixture', reviewed_at='fixture',
                overlay_alignment_evidence='fixture')
    visual_id=fingerprint(visual)
    dest, lock=finalize(candidate,manifest,tmp_path/'final','key',visual,visual_id,0)
    assert verify_lock(dest)==lock
    assert 'APPROVED' in (dest/'DATASET_REPORT.md').read_text()
    assert 'PENDING' in report.read_text()
