"""Resolve the dominant static R16 region by weight format and matrix shape."""
from pathlib import Path
import subprocess
import sys
from dn_local import export
from iq3_cross import replace

root = Path(sys.argv[1]).resolve()
export(root,Path(sys.argv[2]))
c = root/'c'
header = c/'ggml_quants.h'
marker = 'static void gq_matmul_act(float *y, const gq_act *a, const uint8_t *W, int t, int O) {'
replace(header,marker,r'''
#include <omp.h>
typedef struct { int type,cols,rows,calls; double total; } lab_product;
static _Thread_local int lab_active,lab_size;
static _Thread_local lab_product products[128];
static void lab_add(int t,int cols,int rows,double elapsed) {
    int i=0;
    for(;i<lab_size;i++)
        if(products[i].type==t && products[i].cols==cols && products[i].rows==rows)break;
    if(i==128)abort();
    if(i==lab_size)products[lab_size++]=(lab_product){t,cols,rows,0,0};
    products[i].calls++;
    products[i].total+=elapsed;
}
static void lab_print(void) {
    for(int i=0;i<lab_size;i++){
        lab_product p=products[i];
        fprintf(stderr,"[r16] %s %d %d %d %.9f\n",gq_type_name(p.type),p.cols,p.rows,p.calls,p.total);
    }
    fprintf(stderr,"[r16-end]\n");
    lab_size=0;
}
''' + marker)
body = '''            #pragma omp parallel for schedule(static)
            for (int g = 0; g < G; g++) gq_r16_rows(t, y + 16 * g, O, W + (int64_t)16 * g * rb, a, I);'''
replace(header,body,'''            double start=lab_active?omp_get_wtime():0;
''' + body + '''
            if(lab_active){
                if(a->S!=1 || tail)abort();
                lab_add(t,I,O,omp_get_wtime()-start);
            }''')
line='        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);'
replace(c/'qwen38.c',line,'        lab_active=1;\n'+line+'''
        lab_active=0;
        if(s==q->max_tok-2)lab_print();''')
subprocess.run(['make','ARCH=native','qwen38'],cwd=c,check=True)
