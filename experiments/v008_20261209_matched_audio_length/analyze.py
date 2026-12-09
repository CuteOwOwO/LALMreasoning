#!/usr/bin/env python3
import hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'v006_20261209_trimodal_geometry'
BASE_SHA='7de30abaa303ed73bc2e61c80d1995a2acae8fe6d7ea6b51e69cd29e2ce04529'

if __name__=='__main__':
    path=PARENT/'analyze.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==BASE_SHA,'Parent analysis changed'
    spec=importlib.util.spec_from_file_location('v006_frozen_analysis',path);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    base.ROOT=ROOT;base.main()
