"""Cross-check cached QSA scoring on one append-only text sequence.

The real engine always uses its original result. This diagnostic intentionally
aborts on rollback, multiplexing or unexpected geometry. Never serve users
with the generated binary.
"""
from pathlib import Path
import sys

import build_decode
import build_trace


def instrument(text):
    replace = build_trace.replace_once
    selector = (Path(__file__).parent / "rank.c").read_text()
    selector = selector[selector.index("static int order("):selector.index("static double us(")]
    selector = selector.replace("Block", "Q38Block").replace("order(", "trial_order(")
    selector = selector.replace(", order);", ", trial_order);")
    decl = "typedef struct { float score; int block; } Q38Block;"
    text = replace(text, decl, decl + "\n" + selector)
    start = "    const int items=shared_ik?maxblocks:S*maxblocks;"
    end = "    double index_dt=now_s()-qsa_started;"
    original = loop = text[text.index(start):text.index(end, text.index(start))]
    # Keep both versions inside the same forward. Alternate their order and
    # compare the selected token IDs and bit patterns of retained scores.
    pre = r'''    static float *saved[40];
    static int complete[40], next_pos[40];
    if(mr || m->mpos || layer<0 || layer>=40 || R!=4 || ID!=128 ||
       pos_base!=next_pos[layer] || pos_base+S>m->max_t)abort();
    next_pos[layer]+=S;
    if(!saved[layer])saved[layer]=falloc((int64_t)(m->max_t/R+1)*ID);
    int check=S==1 && maxblocks>512;
    int *trial_ids=check?malloc(maxsel*sizeof(int)):NULL;
    Q38Block *trial_top=check?malloc(512*sizeof(Q38Block)):NULL;
    if(check && (!trial_ids || !trial_top))abort();
    double shadow_us[2]={0};
    for(int pass=0;pass<=check;pass++){
    int trial=check?((pos_base+layer+pass)&1):0;
    double before=now_s();
'''
    marker = "            memset(pool,0,(size_t)ID*sizeof(float));"
    loop = replace(loop, marker, '''            float *key=saved[layer]+(int64_t)b*ID;
            if(trial && b<complete[layer])memcpy(pool,key,ID*sizeof(float));
            else {
''' + marker)
    marker = "            for(int s=s0;s<s1;s++){"
    loop = replace(loop, marker, '''                if(trial || !check)memcpy(key,pool,ID*sizeof(float));
            }
''' + marker)
    marker = "if(blocks)qsort(rk,(size_t)blocks,sizeof(Q38Block),q38_block_desc);"
    loop = replace(loop, marker, "if(trial)select_blocks(rk,blocks,take);else " + marker)
    post = r'''    shadow_us[trial]=(now_s()-before)*1e6;
    if(check && pass==0){
        memcpy(trial_ids,selected,nsel[0]*sizeof(int));
        memcpy(trial_top,rank,512*sizeof(Q38Block));
    }else if(check){
        if(nsel[0]!=2048+(pos_base+1)%4 ||
           memcmp(trial_ids,selected,nsel[0]*sizeof(int)) ||
           memcmp(trial_top,rank,512*sizeof(Q38Block)))abort();
    }
    }
    if(check)fprintf(stderr,"[shadow] %d %d %.3f %.3f\n",pos_base,layer,shadow_us[0],shadow_us[1]);
    complete[layer]=maxblocks;
    free(trial_ids);free(trial_top);
'''
    return replace(text, original,
                   pre + loop + post)


if __name__ == "__main__":
    build_trace.REV = build_decode.REV
    build_trace.main(Path(sys.argv[1]).resolve(), instrument)
