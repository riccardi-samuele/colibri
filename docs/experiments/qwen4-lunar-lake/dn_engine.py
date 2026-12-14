"""Install a request-level Q5_Kr16 decode crossover in a fresh CPU export."""
from pathlib import Path
import sys
from dn_build import build, PAIR

helpers = Path(__file__).with_name('dn_kernel.h').read_text() + r"""
static int lab_mode, lab_calls;
static double lab_seconds;
"""
body = """
        if(MATCH){
            double t0=now_s();
            if(lab_mode){
                dn_pair(lab_mode,qkv,z,chunk,l->dn_qkv.data,l->dn_z.data);
                q38_tm_add(m,Q38_TM_DENSE_MATMUL,t0);
            } else {
""" + PAIR + """
            }
            lab_seconds+=now_s()-t0;
            lab_calls++;
        } else {
""" + PAIR + """
        }
"""
begin = """
    static int lab_request;
    const char *seq=getenv("DN_ORDER");
    if(!seq || lab_request>=(int)strlen(seq)) abort();
    lab_mode=seq[lab_request++]-'0';
    if(lab_mode<0 || lab_mode>4) abort();
    lab_seconds=0;
    lab_calls=0;
"""
end = r"""
    fprintf(stderr,"[dn] mode=%d calls=%d seconds=%.9f\n",lab_mode,lab_calls,lab_seconds);
"""
if sys.argv[2:] == ['--t1']:
    if helpers.count('_MM_HINT_T0') != 1:
        raise ValueError('Unexpected prefetch count')
    helpers = helpers.replace('_MM_HINT_T0', '_MM_HINT_T1')
elif sys.argv[2:]:
    raise ValueError('Expected optional --t1')
build(Path(sys.argv[1]), helpers, body, begin, end)
