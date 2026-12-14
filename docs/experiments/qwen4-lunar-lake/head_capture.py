"""Export the native GGML vocabulary matrix and input vectors for local replay."""
from pathlib import Path
import subprocess
import sys
from iq3_cross import replace
from iq3_calls import REVS

root = Path(sys.argv[1])
root.mkdir()
with subprocess.Popen(["git", "archive", REVS["base"], "c"], stdout=subprocess.PIPE) as git:
    subprocess.run(["tar", "-xf", "-"], cwd=root, stdin=git.stdout, check=True)
    if git.wait():
        raise RuntimeError("Export failed")
header = root / "c/qwen38_core.h"
marker = "        if(gq_matmul(y,x,(const uint8_t*)weight->data,weight->gq_type,S,I,O)){"
replace(header, marker, r'''
        if(O==248320 && I==2048 && S==1 && getenv("HEAD_INPUT")){
            static int saved;
            if(!saved){
                const int t=weight->gq_type;
                const int64_t bytes=gq_row_bytes(t,I)*O;
                fprintf(stderr,"[head] %s type=%d bytes=%lld\n",gq_type_name(t),t,(long long)bytes);
                if(bytes<=0 || !getenv("HEAD_WEIGHT")) abort();
                FILE *f=fopen(getenv("HEAD_WEIGHT"),"wbx");
                if(!f || fwrite(weight->data,1,bytes,f)!=(size_t)bytes || fclose(f)) abort();
                saved=1;
            }
            FILE *f=fopen(getenv("HEAD_INPUT"),"ab");
            if(!f || fwrite(x,sizeof(float),I,f)!=(size_t)I || fclose(f)) abort();
        }
''' + marker)
subprocess.run(["make", "ARCH=native", "qwen38"], cwd=root / "c", check=True)
