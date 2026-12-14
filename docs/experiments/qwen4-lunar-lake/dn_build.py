"""Instrument a disposable upstream CPU export for DeltaNet decode experiments."""
from pathlib import Path
import shutil
import subprocess
import sys
from iq3_calls import REVS
from iq3_cross import replace

PAIR = """        q38_dense_matmul(m,qkv,chunk,&l->dn_qkv,rows,H,CD);
        q38_dense_matmul(m,z,chunk,&l->dn_z,rows,H,V);"""
MATCH = """lab_dn && rows==1 && H==2048 && CD==8192 && V==4096 &&
            l->dn_qkv.kind==Q38_WEIGHT_GGML && l->dn_z.kind==Q38_WEIGHT_GGML &&
            l->dn_qkv.gq_type==GQ_Q5_K_R16 && l->dn_z.gq_type==GQ_Q5_K_R16 &&
            !l->dn_qkv.q8 && !l->dn_z.q8 && !l->dn_qkv.gpu && !l->dn_z.gpu"""
CAPTURE = r"""
static void lab_save(const char *path,const void *p,size_t bytes) {
    FILE *f=fopen(path,"ab");
    if(!f || fwrite(p,1,bytes,f)!=bytes || fclose(f)) abort();
}
"""
TRACE = r"""
        if(MATCH){
            static int n;
            static const void *seen[14][2];
            const int j=n%14;
            if(n<14){
                seen[j][0]=l->dn_qkv.data; seen[j][1]=l->dn_z.data;
                fprintf(stderr,"[dn] layer %d %s %s\n",layer,gq_type_name(l->dn_qkv.gq_type),gq_type_name(l->dn_z.gq_type));
                size_t rb=gq_row_bytes(GQ_Q5_K_R16,H);
                lab_save("dn.w",l->dn_qkv.data,rb*CD);
                lab_save("dn.w",l->dn_z.data,rb*V);
            }
            if(seen[j][0]!=l->dn_qkv.data || seen[j][1]!=l->dn_z.data) abort();
            lab_save("dn.xy",chunk,H*sizeof(float));
            lab_save("dn.xy",qkv,CD*sizeof(float));
            lab_save("dn.xy",z,V*sizeof(float));
            n++;
        }
"""


def build(root, helpers, body, begin='', end=''):
    root.mkdir(mode=0o700)
    if helpers == CAPTURE and shutil.disk_usage(root).free < 1100*1024**2:
        raise OSError('Capture needs at least 1100 MiB for export, weights, vectors and logits')
    with subprocess.Popen(['git', 'archive', REVS['base'], 'c'], stdout=subprocess.PIPE) as git:
        subprocess.run(['tar', '-xf', '-'], cwd=root, stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError('Export failed')
    header, source = root/'c/qwen38_core.h', root/'c/qwen38.c'
    marker = 'static void q38_dense_matmul(Model *m,'
    replace(header, marker, 'static int lab_dn;\n' + helpers + '\n' + marker)
    replace(header, PAIR, body.replace('MATCH', MATCH))
    marker = '    Q38Spec spec=q38_spec_begin(m,ids,np);'
    replace(source, marker, marker + '\n    lab_dn=1;\n' + begin)
    marker = '    q38_spec_end(m, &spec);'
    replace(source, marker, '    lab_dn=0;\n' + end + marker)
    subprocess.run(['make', 'ARCH=native', 'qwen38'], cwd=root/'c', check=True)


if __name__ == '__main__':
    build(Path(sys.argv[1]), CAPTURE, PAIR + TRACE)
