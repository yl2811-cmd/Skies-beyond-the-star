"""Read the two verified Zenodo 5501473 NumPy archives without executing their pickle globals.

This adapter accepts only the published protocol-3 files; large BINBYTES
buffers stay mapped. The arrays are used for original-domain replay and tests.
"""
import hashlib
import json
import mmap
import pickle
from pathlib import Path
import struct

import numpy as np


FILES = {"resonant":("resonant_dataset.pkl",3186051392,"bc6c8e19a023dcb3a7f7dbe575bf5429"),
         "random":("random_dataset.pkl",560427144,"45fc0a10d04f2697dc20917d27835950")}


class Array:
    def __setstate__(self, values):
        version,shape,dtype,fortran,payload=values
        if version != 1 or dtype.hasobject or dtype.kind not in "iufb":
            raise ValueError("unsupported array layout in published archive")
        self.data=np.frombuffer(payload,dtype=dtype).reshape(shape,order="F" if fortran else "C")


def reconstruct(cls,shape,kind):
    if cls is not Array or shape!=(0,) or kind!=b"b":
        raise ValueError("unexpected NumPy constructor")
    return Array()


class Reader(pickle._Unpickler):
    dispatch=pickle._Unpickler.dispatch.copy()

    def __init__(self, stream):
        super().__init__(stream)
        self.stream=stream
        self.mapping=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ)

    def find_class(self,module,name):
        approved={("numpy.core.multiarray","_reconstruct"):reconstruct,
                  ("numpy","ndarray"):Array,("numpy","dtype"):np.dtype}
        if (module,name) not in approved:
            raise ValueError(f"unexpected archive global {module}.{name}")
        return approved[module,name]

    def read_payload(self):
        length,=struct.unpack("<I",self.read(4))
        start=self.stream.tell()
        if start+length>len(self.mapping):
            raise ValueError("truncated archive")
        self.stream.seek(length,1)
        self.append(memoryview(self.mapping)[start:start+length])

    dispatch[pickle.BINBYTES[0]]=read_payload


def read(path,distribution):
    name,size,expected=FILES[distribution]
    if path.stat().st_size!=size:
        raise ValueError(f"{name} has the wrong file size")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=expected:
            raise ValueError(f"{name} differs from the Zenodo checksum")
        f.seek(0)
        if f.read(2)!=b"\x80\x03":
            raise ValueError("expected protocol 3")
        f.seek(0)
        data=Reader(f).load()
    return {k:v.data if isinstance(v,Array) else v for k,v in data.items()}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("distribution",choices=tuple(FILES))
    p.add_argument("path",type=Path)
    a=p.parse_args()
    print(json.dumps({k:{"shape":v.shape,"dtype":str(v.dtype)} if isinstance(v,np.ndarray)
                      else str(v)[:160] for k,v in read(a.path,a.distribution).items()}))
