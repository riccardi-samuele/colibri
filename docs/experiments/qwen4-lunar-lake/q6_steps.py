"""Replay complementary Q6 schedules at the same decode positions on four tasks."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from iq3_cross import replace
from dn_control import run

src,root,model = (Path(p).resolve() for p in sys.argv[1:])
root.mkdir(mode=0o700)
c = root/'steps/c'
shutil.copytree(src,c)
source = c/'qwen38.c'
replace(source,'        hq_decode=1;',r'''
        const char *plan=getenv("DN_STEPS");
        size_t pos=(turn-1)*79+s;
        if(!plan || pos>=strlen(plan) || (plan[pos]!='0' && plan[pos]!='4'))abort();
        hq_trial=plan[pos]=='4';
        double before=hq_elapsed, step=now_s();
        hq_decode=1;''')
replace(source,'        hq_decode=0;',r'''        hq_decode=0;
        double duration=now_s()-step;
        if(hq_count!=s+1)abort();
        fprintf(stderr,"[step] %zu %d %d %.9f %.9f\n",turn,s,4*hq_trial,duration,hq_elapsed-before);''')
replace(source,r'''    fprintf(stderr,"[hq] mode=%d calls=%d seconds=%.9f\n",4*hq_trial,hq_count,hq_elapsed);''','')
subprocess.run(['make','ARCH=native','qwen38'],cwd=c,check=True)
os.environ.update(GOMP_SPINCOUNT='200000',OMP_DISPLAY_ENV='VERBOSE',COLI_NO_OMP_TUNE='1')
for key in ('OMP_WAIT_POLICY','OMP_DYNAMIC','OMP_THREAD_LIMIT','COLI_ENV_STRICT'):
    os.environ.pop(key,None)
run(root,model)
