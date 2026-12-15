"""Send ready-to-score windows to the isolated SpeakerProfiling process."""

import pickle
import subprocess

import torch
from torch import nn


class SpeakerProfilingClient(nn.Module):
    def __init__(self, python, checkpoint, device, root):
        super().__init__()
        self.process = subprocess.Popen(
            [str(python), "-Bu", "-m", "baselines.speaker_profiling.worker",
             str(checkpoint), device],
            cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            self.receive()
        except BaseException:
            self.close()
            raise

    def receive(self):
        try:
            return pickle.load(self.process.stdout)
        except EOFError as error:
            status = self.process.wait()
            raise RuntimeError(f"SpeakerProfiling worker exited (code {status})") from error

    def forward(self, windows):
        audio = windows.detach().cpu().contiguous().numpy().tobytes()
        pickle.dump((tuple(windows.shape), audio), self.process.stdin)
        self.process.stdin.flush()
        return torch.tensor(self.receive(), dtype=torch.float32)

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            self.process.stdout.close()
            self.process.wait()
