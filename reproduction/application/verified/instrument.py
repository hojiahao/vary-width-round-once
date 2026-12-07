"""Insert an observer after the official LinSolve verification matrix is computed."""
from pathlib import Path
import sys
source, dest = map(Path, sys.argv[1:])
text = source.read_text(encoding='latin1')
marker = '  for (i = 1; i <= n; i++) {              // Compute: d = #*(b-A*x)'
if text.count(marker) != 1: raise ValueError('unexpected C-XSC version')
text = text.replace('#include <linsys.hpp>', '#include <linsys.hpp>\nextern void observe_verification(const cxsc::rmatrix&, const cxsc::rmatrix&, const cxsc::imatrix&, int);')
dest.write_text(text.replace(marker, '  observe_verification(R, A, C, n);\n'+marker),encoding='latin1')
