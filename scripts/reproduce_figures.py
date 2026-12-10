"""Recreate final quantitative paper figures using the compact results deposit."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'outputs/reproduced')
    a=p.parse_args();data=a.data.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if out==data or data in out.parents:raise ValueError('Write regenerated figures outside the immutable data deposit')
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    for number in [2,4,5,6,7,8]:
        command=[sys.executable,str(ROOT/f'analysis/plot_figure{number}.py'),'--manuscript-root',str(data),'--output-dir',str(out)]
        command+=['--qa-dir',str(out/'qa'/f'Figure{number}')]
        if number==7:command+=['--case-fields',str(data/'figure_data/Figure7_case_fields.npz')]
        if number in [7,8]:command+=['--land',str(ROOT/'assets/ne_110m_land.geojson')]
        if number==8:command+=['--evaluation-root',str(data/'evaluation')]
        subprocess.run(command,check=True,env=env)
    subprocess.run([sys.executable,str(ROOT/'analysis/plot_intervals_and_supplement.py'),'--data',str(data),'--output-dir',str(out)],check=True,env=env)
    shutil.copy2(data/'reference_figures/Figure1.pdf',out/'Figure1.pdf')
    print('Recreated Figures 2-8 and S1-S2. Figure1 is a static framework schematic copied from the deposit.')
if __name__=='__main__':main()
