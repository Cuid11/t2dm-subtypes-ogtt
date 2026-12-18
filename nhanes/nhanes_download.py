# -*- coding: utf-8 -*-
"""Download required NHANES 2007-2018 XPT files (six 2-year cycles: E-J).

Notes
-----
* CDC migrated public data files to:
  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<start-year>/DataFiles/<FILE>_<CYCLE>.xpt
* Fasting insulin (LBXIN) is inside GLU_<cycle> for cycles E/F/G and inside
  INS_<cycle> for cycles H/I/J.
* GGT is variable LBXSGTSI inside BIOPRO_<cycle> (not a separate GGT file).
* CAP (transient elastography) is only available in 2017-2018 (LUX_J).
"""
import os
import urllib.request

BASE_OUT = "nhanes_data"
os.makedirs(BASE_OUT, exist_ok=True)

CYCLES = [("2007", "E"), ("2009", "F"), ("2011", "G"),
          ("2013", "H"), ("2015", "I"), ("2017", "J")]
FILES = ["DEMO", "BMX", "GHB", "GLU", "INS", "TRIGLY", "BIOPRO", "DIQ"]

jobs = [(y, s, f) for y, s in CYCLES for f in FILES]
jobs.append(("2017", "J", "LUX"))  # CAP elastography

for y, sfx, f in jobs:
    out = os.path.join(BASE_OUT, f"{f}_{sfx}.XPT")
    if os.path.exists(out) and os.path.getsize(out) > 100000:
        continue
    url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{f}_{sfx}.xpt"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if data[:13] != b"HEADER RECORD":  # SAS transport file magic
            raise ValueError("not an XPT file")
        with open(out, "wb") as w:
            w.write(data)
        print("ok  ", f"{f}_{sfx}", len(data))
    except Exception as e:
        # INS_<E/F/G> and standalone GGT files legitimately do not exist
        print("skip", f"{f}_{sfx}", str(e)[:60])
