"""Paper stages only. Each invocation executes one stage, never batch fan-out."""
import sys
from _paths import ROOT

def main():
    if len(sys.argv)<2:
        raise SystemExit('Usage: python scripts/run.py STAGE [--config CONFIG] [stage options]')
    stage,*args=sys.argv[1:]
    if stage=='preprocess':
        if '--config' not in args:args=['--config',str(ROOT/'configs/preprocessing.local.json'),*args]
        sys.argv=[sys.argv[0],*args]
        from ts_ocean_batch.cli import main as execute
        return execute()
    if stage=='cache' or stage.startswith('legacy-'):
        action='cache' if stage=='cache' else stage.removeprefix('legacy-')
        if action not in ['cache','check','audit','approve','train','predict','evaluate']:
            raise ValueError('Unsupported legacy/cache action')
        if '--config' not in args:args=['--config',str(ROOT/'configs/baseline.local.json'),*args]
        sys.argv=[sys.argv[0],action,*args]
        from tsocean.cli import main as execute
        return execute()
    if '--config' not in args:args=['--config',str(ROOT/'configs/paper.local.json'),*args]
    from tsexp.cli import main as execute
    return execute([stage,*args])

if __name__=='__main__':raise SystemExit(main())
