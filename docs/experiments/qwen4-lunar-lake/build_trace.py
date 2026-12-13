"""Build an isolated CPU profiling snapshot from a pinned Git object."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REV = "5e609dfb0e9273c095425664ce6f84eef11d8193"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}")
    return text.replace(old, new)


def instrument(text):
    # Share the tested selector and its comparator with the synthetic probe.
    source = (HERE / "rank.c").read_text()
    selector = source[source.index("static int order("):source.index("static double us(")]
    selector = selector.replace("Block", "Q38Block").replace("order(", "trial_order(")
    selector = selector.replace(", order);", ", trial_order);")
    decl = "typedef struct { float score; int block; } Q38Block;"
    text = replace_once(text, decl, decl + "\n" + selector)
    text = replace_once(text, "const int items=shared_ik?maxblocks:S*maxblocks;\n    #pragma omp parallel",
                        """const int items=shared_ik?maxblocks:S*maxblocks;
    double full_us=0, trial_us=0;
    int checked=0;
    #pragma omp parallel reduction(+:full_us,trial_us,checked)""")
    text = replace_once(text, "if(blocks)qsort(rk,(size_t)blocks,sizeof(Q38Block),q38_block_desc);",
                        r"""if(blocks>take && take>0){
                Q38Block *tmp=malloc((size_t)blocks*sizeof(*tmp));
                if(!tmp)abort();
                for(int i=0;i<blocks;i++)if(!isfinite(rk[i].score))abort();
                memcpy(tmp,rk,(size_t)blocks*sizeof(*tmp));
                for(int pass=0;pass<2;pass++){
                    int trial=(pos+layer+pass)&1;
                    double start=now_s();
                    if(trial)select_blocks(tmp,blocks,take);
                    else qsort(rk,(size_t)blocks,sizeof(*rk),q38_block_desc);
                    double dt=1e6*(now_s()-start);
                    if(trial)trial_us+=dt;
                    else full_us+=dt;
                }
                for(int i=0;i<take;i++)
                    if(tmp[i].block!=rk[i].block || tmp[i].score!=rk[i].score)abort();
                checked++;
                free(tmp);
            }else if(blocks)qsort(rk,(size_t)blocks,sizeof(*rk),q38_block_desc);""")
    marker = "double index_dt=now_s()-qsa_started;"
    text = replace_once(text, marker, r'''if(checked)fprintf(stderr,"[rank-us] %d %d %d %d %.3f %.3f\n",
            layer,S,maxblocks,checked,full_us,trial_us);
    ''' + marker)
    marker = "q38_tm_add(m,Q38_TM_DENSE_MATMUL,started);"
    return replace_once(text, marker, marker + r'''
    double elapsed=now_s()-started;
    int fmt=weight->gq_type;
    if(weight->kind==Q38_WEIGHT_GGML && gq_r16_base(fmt)>=0)fmt=gq_r16_base(fmt);
    fprintf(stderr,"[dense-us] %d %d %d %s %.3f\n", S,I,O,
            weight->q8?"trunk-i8":weight->kind==Q38_WEIGHT_GGML?gq_type_name(fmt):"other",
            elapsed*1e6);''')


def main(out, transform=instrument):
    if out.is_relative_to(REPO):
        raise SystemExit("Use a new directory outside the checkout")
    out.mkdir()
    with subprocess.Popen(["git", "archive", REV, "c"], cwd=REPO, stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-"], cwd=out, stdin=archive.stdout, check=True)
        if archive.wait():
            raise SystemExit("Could not export pinned source")
    root = out / "c"
    header = root / "qwen38_core.h"
    header.write_text(transform(header.read_text()))
    shutil.copy(REPO / "c/tools/benchmark_qwen4_context.py", root / "tools")
    subprocess.run(["make", "qwen38"], cwd=root, check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
