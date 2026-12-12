"""Load the locally built coupled impulse solver on demand."""
import ctypes
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

@lru_cache(maxsize=1)
def native_solver():
    filename = {"win32":"contact_solver.dll","darwin":"libcontact_solver.dylib"}.get(sys.platform,"libcontact_solver.so")
    path = Path(__file__).parent / "build" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Build the contact solver with CMake first: {path}")
    solve = ctypes.CDLL(str(path)).solve_impulses_with_rows
    vector = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    solve.argtypes = [ctypes.c_int]+[vector]*7
    solve.restype = ctypes.c_int
    return solve

def contact_impulses(rows, inverse):
    if not rows:
        return np.zeros(6), np.empty((0,3)), 0.
    jac, velocity, compliance, mu = zip(*rows)
    scale = np.sqrt(inverse)
    J = np.ascontiguousarray(np.vstack(jac)*scale)
    motion, change, impulses = np.zeros(6), np.zeros(1), np.zeros((len(rows),3))
    native_solver()(len(rows), J, np.concatenate(velocity), np.stack(compliance), np.array(mu),
          motion, change, impulses)
    np.testing.assert_allclose(motion, J.T@impulses.ravel(), atol=1e-11, rtol=1e-9)
    return motion*scale, impulses, change[0]
