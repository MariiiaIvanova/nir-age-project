"""Score windows in the isolated NeMo environment."""

import pickle
import sys
from contextlib import redirect_stdout


def main():
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    titanet, tree, device = sys.argv[1:]
    with redirect_stdout(sys.stderr):
        import numpy as np
        import torch

        from .adapter import TitaNetTLM

        model = TitaNetTLM(titanet, tree).to(device).eval()
        pickle.dump(None, outgoing)
        outgoing.flush()
        with torch.inference_mode():
            while True:
                try:
                    shape, audio = pickle.load(incoming)
                except EOFError:
                    break
                windows = torch.from_numpy(np.frombuffer(audio, dtype=np.float32).copy())
                ages = model(windows.reshape(shape).to(device))
                pickle.dump(ages.tolist(), outgoing)
                outgoing.flush()


if __name__ == "__main__":
    main()
