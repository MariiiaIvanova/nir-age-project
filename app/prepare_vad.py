"""Resumable offline VAD preparation. Does not alter split membership or audio."""
import argparse
import importlib.metadata
import json
import sqlite3
import time
from pathlib import Path
from collections import Counter

import torch
import torchaudio
from audio_data import read_audio
from runtime import write_json
from vad import BrouhahaDetector, file_sha256


def main(a):
    names=['train','timit_val','nnces_val','agevoxceleb_val','timit_test','nnces_test',
           'agevoxceleb_test','seniortalk_test','voicebio_test']
    lists={n:(a.splits/f'{n}.txt').read_text().splitlines() for n in names}
    paths={}
    for n,lines in lists.items():
        for line in lines:
            corpus,speaker,rest=line.split(maxsplit=2)
            path,age=rest.rsplit(maxsplit=1)
            paths[path]=corpus
    config=dict(version=2, detector='brouhaha',
                source_revision='9132cbe62ac78f90abdbc21bcf6ec6cfe9bb4891',
                dependencies={n:importlib.metadata.version(n) for n in ('brouhaha','pyannote.audio','torch','torchaudio')}, checkpoint_sha256=file_sha256(a.checkpoint),
                threshold=a.threshold, min_duration_on=0, min_duration_off=0, sample_rate=16000,
                split_hashes={n:file_sha256(a.splits/f'{n}.txt') for n in names})
    a.output.mkdir(parents=True,exist_ok=True)
    cfg=a.output/'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError('VAD configuration changed; use a new output directory')
    manifest_path = a.output/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if file_sha256(a.output/'speech.sqlite') != manifest['cache_sha256']:
            raise ValueError('Completed cache changed; use a new directory')
        print('VAD cache already complete and immutable', flush=True)
        return
    write_json(cfg,config)
    db=sqlite3.connect(a.output/'speech.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS recordings (path TEXT PRIMARY KEY, corpus TEXT, samples INTEGER, intervals TEXT, status TEXT, source_size INTEGER, source_mtime INTEGER, error TEXT)')
    db.commit()
    torch.set_num_threads(a.threads)
    detector=BrouhahaDetector(a.checkpoint,a.device,a.threshold)
    started=time.perf_counter()
    for i,(path,corpus) in enumerate(paths.items(),1):
        existing=db.execute('SELECT status,source_size,source_mtime FROM recordings WHERE path=?',(path,)).fetchone()
        if a.limit and i>a.limit: break
        stat = None
        try:
            stat = Path(path).stat()
            if existing and existing[0]!='error' and (existing[1],existing[2])==(stat.st_size,stat.st_mtime_ns):
                continue
            wave,rate=read_audio(path)
            x=wave.mean(0)
            if rate!=16000: x=torchaudio.functional.resample(x,rate,16000)
            with torch.inference_mode(): intervals=detector(x)
            status='ok' if intervals else 'no_speech'
            values=(path,corpus,len(x),json.dumps(intervals),status,stat.st_size,stat.st_mtime_ns,None)
        except Exception as e:
            values=(path,corpus,0,'[]','error',stat.st_size if stat else None,stat.st_mtime_ns if stat else None,repr(e))
            print(f'ERROR {path}: {e}',flush=True)
        db.execute('INSERT OR REPLACE INTO recordings VALUES (?,?,?,?,?,?,?,?)',values)
        if i%20==0: db.commit()
        if i%100==0 or i==len(paths):
            counts=dict(db.execute('SELECT status,count(*) FROM recordings GROUP BY status'))
            print(f'VAD {i}/{len(paths)} {counts}; elapsed {time.perf_counter()-started:.0f}s',flush=True)
            write_json(a.output/'progress.json',dict(processed=i,total=len(paths),counts=counts,elapsed_seconds=time.perf_counter()-started))
        if a.limit and i>=a.limit: break
    db.commit()
    results={r[0]:(r[1],r[2],json.loads(r[3])) for r in db.execute('SELECT path,status,samples,intervals FROM recordings')}
    report={}
    for name,lines in lists.items():
        counts=Counter(); total=speech=0
        for line in lines:
            path=line.split(maxsplit=2)[2].rsplit(maxsplit=1)[0]
            status,n,intervals=results.get(path,('missing',0,[]))
            counts[status]+=1; total+=n; speech+=sum(b-a for a,b in intervals)
        report[name]=dict(counts,total_seconds=total/16000,speech_seconds=speech/16000,
                          speech_fraction=speech/total if total else 0)
    complete=all(path in results and results[path][0]!='error' for path in paths)
    import csv
    with (a.output/'unusable.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path','corpus','status','error'])
        writer.writerows(db.execute("SELECT path,corpus,status,error FROM recordings WHERE status!='ok'"))
    db.close()
    write_json(a.output/'report.json',dict(complete=complete,lists=report))
    # Immutable manifest published only when every original recording was processed.
    if complete:
        write_json(a.output/'manifest.json',dict(config=config,cache_sha256=file_sha256(a.output/'speech.sqlite'),complete=True))
    print(json.dumps(dict(complete=complete,lists=report),indent=2),flush=True)
    if not complete and not a.limit: raise SystemExit('VAD incomplete: inspect report/errors and rerun to resume')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--splits',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--threshold',type=float,default=.780)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--limit',type=int,default=0,help='Diagnostic partial pass; no complete manifest until all records processed')
    a=p.parse_args()
    if not 0<a.threshold<1 or a.threads<1 or a.limit<0: p.error('Invalid VAD settings')
    import fcntl
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output/'.prepare.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(a)
