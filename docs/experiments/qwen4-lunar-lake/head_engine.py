"""Install a decode-only crossover in a disposable head_capture.py build."""
from pathlib import Path
import subprocess
import sys
from iq3_cross import replace

c = Path(sys.argv[1]) / 'c'
header = c / 'qwen38_core.h'
source = c / 'qwen38.c'
kernel = Path(__file__).with_name('head_replay.c').read_text().split('static void *read_file')[0]
marker = 'static void q38_weight_matmul(float *y,const float *x,const Q38Weight *weight,'
replace(header, marker, kernel + '''
static int lab_mode, lab_calls;
static uint8_t *lab_wide;
''' + marker)
marker = '        if(gq_matmul(y,x,(const uint8_t*)weight->data,weight->gq_type,S,I,O)){'
replace(header, marker, '''
        if(O==248320 && I==2048 && S==1 && weight->gq_type==GQ_Q6_K_R16){
            if(!lab_wide && getenv("HEAD_MODE") && atoi(getenv("HEAD_MODE"))==3){
                lab_wide=aligned_alloc(64,groups*blocks*expanded);
                if(!lab_wide) abort();
                expand(lab_wide, weight->data);
            }
            if(lab_mode){
                lab_calls++;
                run(lab_mode,y,x,lab_mode==3 ? lab_wide : weight->data);
                return;
            }
        }
''' + marker)
marker = '    Q38Spec spec=q38_spec_begin(m,ids,np);'
replace(source, marker, marker + '''
    static int lab_request;
    const char *order=getenv("HEAD_ORDER");
    lab_calls=0;
    if(order && lab_request<(int)strlen(order) && order[lab_request]=='B')
        lab_mode=atoi(getenv("HEAD_MODE"));
    lab_request++;
''')
marker = '    q38_spec_end(m, &spec);'
replace(source, marker, '''
    fprintf(stderr,"[head] mode=%d calls=%d\\n",lab_mode,lab_calls);
    lab_mode=0;
''' + marker)
subprocess.run(['make', 'ARCH=native', 'qwen38'], cwd=c, check=True)
