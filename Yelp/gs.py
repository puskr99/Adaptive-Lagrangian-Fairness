#!/usr/bin/env python3
"""
GraphSAGE experiments (Online Resource 1, Sect. S2): the unconstrained
GraphSAGE backbone and GraphSAGE + ALF-S at the headline target, five seeds.

The GraphSAGE encoder and its training loop live in lgcn.py (the shared
training harness); this wrapper only selects that experiment. It is
equivalent to

    python lgcn.py --exp graphsage

Outputs: patch_diff_out/<dataset>_GS_{BASE,ALF}_seed*.json and graphsage.csv
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # data paths in lgcn.py are relative to this folder
sys.argv = ["lgcn.py", "--exp", "graphsage"] + sys.argv[1:]
runpy.run_path(os.path.join(HERE, "lgcn.py"), run_name="__main__")
