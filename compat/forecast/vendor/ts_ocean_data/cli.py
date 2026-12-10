from __future__ import annotations
import argparse
import json
from .common import load_config, month_key


def main():
    p=argparse.ArgumentParser(description="TS-Ocean preprocessing: inventory, ocean, CRA5, EN4, fluxes, finalize, audit")
    p.add_argument("command",choices=["inventory","ocean","cra5","en4","fluxes","finalize","audit"])
    p.add_argument("--config",required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--month")
    group.add_argument("--task-index",type=int)
    p.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    p.add_argument("--start");p.add_argument("--end")
    p.add_argument("--verify-hashes",action="store_true")
    p.add_argument("--partial",action="store_true",help="Explicitly permit smoke-only incomplete finalization, never claim full preparation")
    args=p.parse_args();cfg=load_config(args.config)
    if args.command=="inventory":
        from .inventory import build_inventory
        return build_inventory(cfg)
    if args.command=="finalize":
        from .finalize import finalize
        return finalize(cfg,args.verify_hashes,args.partial)
    if args.command=="audit":
        from .finalize import audit_products
        return audit_products(cfg,args.verify_hashes)
    month=args.month or (month_key(args.task_index,cfg) if args.task_index is not None else None)
    if not month:
        p.error("A processing command requires --month or --task-index")
    if args.command=="ocean":
        from .ocean import process_ocean
        return process_ocean(cfg,month,args.start,args.end)
    if args.command=="cra5":
        from .forcing import process_cra5
        return process_cra5(cfg,month,args.device,args.start,args.end)
    if args.command=="en4":
        from .en4 import process_en4
        return process_en4(cfg,month)
    if args.command=="fluxes":
        from .fluxes import process_fluxes
        return process_fluxes(cfg,month)


if __name__=="__main__":
    main()
