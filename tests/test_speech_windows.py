"""Deterministic tests for VAD cache, repeat padding and recording-level metrics."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torchaudio
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from audio_data import AgeDataset, repeat_to_length, speech_windows
from evaluation import window_predictions, validate, evaluate
from benchmark import TESTS
from vad import sample_intervals


class WindowTests(unittest.TestCase):
    def test_repeat(self):
        self.assertEqual(repeat_to_length(torch.tensor([1,2,3]),8).tolist(),[1,2,3,1,2,3,1,2])
        with self.assertRaises(ValueError): repeat_to_length(torch.tensor([]),10)

    def test_lengths(self):
        self.assertEqual([n for _,n in speech_windows(torch.ones(9*16000),64000)],[64000,64000,16000])
        self.assertEqual([n for _,n in speech_windows(torch.ones(8*16000),64000)],[64000,64000])
        self.assertEqual(list(speech_windows(torch.tensor([]),64000)),[])
        self.assertEqual(sample_intervals([(-1,1),(.5,2),(3,5)],64000),[[0,32000],[48000,64000]])

    def test_recording_weighting_and_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            x=torch.cat([torch.full((64000,),.1),torch.full((64000,),.2),torch.full((16000,),.9)])
            x[63999]=1; x[127999]=1; x[-1]=1
            wav=root/'speech.wav'; torchaudio.save(str(wav),x[None],16000,encoding='PCM_F',bits_per_sample=32)
            empty=root/'empty.wav'; torchaudio.save(str(empty),torch.zeros(1,16000),16000)
            db=sqlite3.connect(root/'speech.sqlite')
            db.execute('CREATE TABLE recordings(path TEXT PRIMARY KEY,samples INTEGER,intervals TEXT,status TEXT,source_size INTEGER,source_mtime INTEGER)')
            for p,n,segments,status in [(wav,len(x),[[0,len(x)]],'ok'),(empty,16000,[],'no_speech')]:
                st=p.stat(); db.execute('INSERT INTO recordings VALUES(?,?,?,?,?,?)',(str(p),n,json.dumps(segments),status,st.st_size,st.st_mtime_ns))
            db.commit(); db.close()
            split=root/'list.txt'; split.write_text(f'timit a {wav} 30\ntimit b {empty} 40\n')
            ds=AgeDataset(split,vad_cache=root/'speech.sqlite')
            class Predictor(torch.nn.Module):
                def forward(self,w): return w[:,0]*100
            args=SimpleNamespace(batch_size=2,workers=0,seed=42,device='cpu')
            pred=window_predictions(Predictor(),ds,args)
            self.assertAlmostEqual(pred[0][0],(4*10+4*20+1*90)/9,places=4)
            self.assertEqual(pred[0][1:],(3,9.0)); self.assertEqual(pred[1],(None,0,0.0))
            args.workers=2
            self.assertEqual(pred,window_predictions(Predictor(),ds,args))
            training=AgeDataset(split,training=True,vad_cache=root/'speech.sqlite')
            self.assertEqual(len(training),1); self.assertEqual(len(training.excluded),1)
            # Metrics and CSV preserve missing-speech coverage at recording level.
            args.seconds = 4
            args.vad_cache = root/'speech.sqlite'
            for corpus in ('timit', 'nnces', 'agevoxceleb'):
                (root/f'{corpus}_val.txt').write_text(split.read_text())
            validation = validate(Predictor(), root, args)
            for metrics in validation['corpora'].values():
                self.assertEqual(metrics['n'], 1)
                self.assertEqual(metrics['n_total'], 2)
                self.assertEqual(metrics['n_no_speech'], 1)
                self.assertEqual(metrics['coverage'], .5)
                self.assertAlmostEqual(metrics['mae'], abs(210/9-30), places=4)
            for corpus in TESTS:
                (root/f'{corpus}_test.txt').write_text(split.read_text())
            evaluate(Predictor(), root, root, args)
            metrics = json.loads((root/'metrics.json').read_text())
            import csv
            for corpus in TESTS:
                self.assertEqual(metrics[corpus]['coverage'], .5)
                with (root/f'{corpus}.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]['windows'], '3')
                self.assertEqual(rows[1]['status'], 'no_speech')
                self.assertEqual(rows[1]['prediction'], '')
            # Cached boundaries must never be silently applied to changed audio.
            with wav.open('ab') as f: f.write(b'changed')
            with self.assertRaises(ValueError): training[0]


if __name__=='__main__': unittest.main()
