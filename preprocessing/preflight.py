"""Read-only validation before a costly CRA5 GPU job; never download weights."""
import argparse
import ast
import importlib
import inspect
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ts_ocean_data.common import load_config, sha256

parser=argparse.ArgumentParser()
parser.add_argument("--config",required=True)
parser.add_argument("--gpu",action="store_true")
args=parser.parse_args();cfg=load_config(args.config)
for name in ("glorys_root","cra5_root","cra5_code_root","en4_root"):
    path=Path(cfg[name]);print(name,path,"exists",path.is_dir(),flush=True)
    if not path.is_dir():raise FileNotFoundError(path)
for module in ("numpy","xarray","netCDF4","gsw"):
    imported=importlib.import_module(module)
    print(module,getattr(imported,"__version__","unknown"),flush=True)
code=Path(cfg["cra5_code_root"])/"cra5/api/cra5_api.py"
tree=ast.parse(code.read_text(encoding="utf-8"))
constructor=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="__init__")
if "initialize_era5" not in [a.arg for a in constructor.args.args]:
    raise RuntimeError("HPC CRA5 API must support initialize_era5=False; compare it with the supplied local source")
checkpoint=Path(cfg["cra5_checkpoint"])
if not checkpoint.is_file():
    raise FileNotFoundError(f"Set cra5_checkpoint to the actual HPC local weight path: {checkpoint}")
print("checkpoint_sha256",sha256(checkpoint),flush=True)
print("decoder_api_sha256",sha256(code),flush=True)
for path in list(Path(cfg["cra5_root"]).glob("1993/*.bin"))[:24]:
    with path.open("rb") as f:
        shape=struct.unpack(">III",f.read(12));lengths=[]
        for i in range(shape[2]):
            n=struct.unpack(">I",f.read(4))[0]
            block=f.read(n)
            if len(block)!=n:raise ValueError(f"Truncated stream: {path}")
            lengths.append(n)
        if f.read(1):raise ValueError(f"Unexpected trailing data: {path}")
    print(path.name,"latent",shape[:2],"streams",lengths,flush=True)
if args.gpu:
    import torch
    print("torch",torch.__version__,"cuda_build",torch.version.cuda,flush=True)
    if not torch.cuda.is_available():raise RuntimeError("GPU unavailable in this allocation")
    x=torch.ones((8,8),device="cuda");_ = x@x;torch.cuda.synchronize()
    print("GPU",torch.cuda.get_device_name(0),"capability",torch.cuda.get_device_capability(0),flush=True)
print("Preflight passed; full model loading/decode still requires cra5_smoke",flush=True)
