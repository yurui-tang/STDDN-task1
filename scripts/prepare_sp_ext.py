"""Build a small import-safe training library for the separate upstream SPDiff tree.
Only export the same pure functions: importing STDDN's models/data would shadow SPDiff.
"""
from pathlib import Path
import ast, sys, shutil


def export(source,dest):
    code=['import torch','from transport_v8 import codes, restore']
    for file,fn in [('learn_v19','pairs'),('boundary_v21','replace'),('axis_v22','coordinates')]:
        text=(source/(file+'.py')).read_text()
        named=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==fn]
        n,=named
        first=min([n.lineno]+[t.lineno for t in n.decorator_list])
        code.append('\n'.join(text.splitlines()[first-1:n.end_lineno]))
    (dest/'v22_export.py').write_text('\n\n'.join(code)+'\n')
    for file in ('quotient_v19.py','transport_v8.py'):
        shutil.copyfile(source/file,dest/file)


if __name__=='__main__': export(Path(sys.argv[1]),Path(sys.argv[2]))
