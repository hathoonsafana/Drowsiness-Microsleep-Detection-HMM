"""3-state Hidden Markov Model for drowsiness: 0=Alert, 1=Drowsy, 2=Microsleep.
Observation = Eye Aspect Ratio (EAR), modelled as a Gaussian per state."""
import numpy as np

STATES = ["Alert", "Drowsy", "Microsleep"]

# Sticky transitions: drowsiness builds gradually, microsleeps are short and recover.
A = np.array([[0.97, 0.03, 0.00],
              [0.05, 0.90, 0.05],
              [0.00, 0.20, 0.80]])
PI = np.array([0.9, 0.09, 0.01])


class DrowsinessHMM:
    def __init__(self, baseline_ear=0.30):
        self.set_baseline(baseline_ear)
        self.belief = PI.copy()

    def set_baseline(self, baseline):
        """Emission means scale with the person's own open-eye EAR."""
        self.mu = baseline * np.array([1.0, 0.75, 0.30])
        self.sigma = baseline * np.array([0.12, 0.12, 0.10])

    def _emit(self, x):
        p = np.exp(-0.5 * ((x - self.mu) / self.sigma) ** 2) / self.sigma
        return p + 1e-12

    def step(self, ear):
        """Online forward filtering: returns P(state | observations so far)."""
        b = self._emit(ear) * (A.T @ self.belief)
        self.belief = b / b.sum()
        return self.belief

    def viterbi(self, ears):
        """Most likely state path for a full sequence (offline analysis)."""
        T = len(ears)
        logA, logd = np.log(A + 1e-12), np.zeros((T, 3))
        back = np.zeros((T, 3), dtype=int)
        logd[0] = np.log(PI) + np.log([self._emit(ears[0])][0])
        for t in range(1, T):
            sc = logd[t - 1][:, None] + logA
            back[t] = sc.argmax(0)
            logd[t] = sc.max(0) + np.log(self._emit(ears[t]))
        path = np.zeros(T, dtype=int)
        path[-1] = logd[-1].argmax()
        for t in range(T - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path


def extract_events(path, fps, min_len_s=0.5):
    """Group consecutive Microsleep frames into events (start_s, duration_s)."""
    events, start = [], None
    for i, s in enumerate(list(path) + [0]):
        if s == 2 and start is None:
            start = i
        elif s != 2 and start is not None:
            dur = (i - start) / fps
            if dur >= min_len_s:
                events.append((start / fps, dur))
            start = None
    return events
