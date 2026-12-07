"""Wrap exactly the I-R*A certificate loop in official C-XSC 2.5.4 LinSolve."""
from pathlib import Path
import sys
source,target=map(Path,sys.argv[1:])
s=source.read_text(encoding='latin1')
head='  for (i = 1; i <= n; i++)\n    for (j = 1; j <= n; j++) {            // Compute [C] = ##(I-R*A)'
tail='  for (i = 1; i <= n; i++) {              // Compute: d = #*(b-A*x)'
assert s.count(head)==s.count(tail)==1
i,j=s.index(head),s.index(tail)
s=s[:i]+'  begin_certificate_timing();\n  if (!fill_on_gpu(R,A,C,n)) {\n'+s[i:j]+'  }\n  end_certificate_timing();\n'+s[j:]
s=s.replace('#include <linsys.hpp>','#include <linsys.hpp>\nextern bool fill_on_gpu(const cxsc::rmatrix&,const cxsc::rmatrix&,cxsc::imatrix&,int);\nextern void begin_certificate_timing();\nextern void end_certificate_timing();')
target.write_text(s,encoding='latin1')
