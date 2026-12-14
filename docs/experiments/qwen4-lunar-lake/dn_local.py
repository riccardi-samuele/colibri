"""Build an opt-in Lunar Lake CPU server without the benchmark schedules."""
from pathlib import Path
import sys
from dn_build import build, PAIR

kernel = Path(__file__).with_name('dn_kernel.h').read_text()
if kernel.count('_MM_HINT_T0') != 1:
    raise ValueError('Unexpected kernel')
kernel = kernel.replace('_MM_HINT_T0', '_MM_HINT_T1')
body = """
        if(MATCH && !l->dn_qkv.q4 && !l->dn_z.q4 &&
           l->dn_qkv.rows==CD && l->dn_z.rows==V &&
           l->dn_qkv.cols==H && l->dn_z.cols==H){
            static int announced;
            if(!announced) fprintf(stderr,"[dn] Q5_Kr16 T1 active on CPU QKV and Z\\n");
            announced=1;
            double t0=now_s();
            dn_pair(4,qkv,z,chunk,l->dn_qkv.data,l->dn_z.data);
            q38_tm_add(m,Q38_TM_DENSE_MATMUL,t0);
        } else {
""" + PAIR + """
        }
"""
begin = r"""
    const char *dn_opt=getenv("Q38_DN_Q5_T1");
    lab_dn=dn_opt && !strcmp(dn_opt,"1");
"""
build(Path(sys.argv[1]), kernel, body, begin)
