"""Check which IQ3_S functions actually execute. Use only in disposable exports."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from iq3_cross import replace

HERE = Path(__file__).resolve().parent
REVS = {"base": "ee60884ecadbae477f9b3fc0a7b9e61bd78441f7",
        "pr": "78ff7eb3fa19f8116f558f03e334bc799a943a73"}


def trace(root, rev):
    root.mkdir()
    with subprocess.Popen(["git", "archive", rev, "c"], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-"], cwd=root, stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Export failed")
    c = root / "c"
    # Both traces contain the same optional positive control, off for normal runs.
    subprocess.run([sys.executable, "-B", HERE / "iq3_admit.py", c], check=True)
    header = c / "ggml_quants.h"
    marker = "static void gq_r16_pack_blk(int t, uint8_t *o, const uint8_t *const *b) {"
    replace(header, marker, """static unsigned long long iq_blocks, iq_file_rows, iq_code_rows;
#define COUNT_IQ(x, n) __atomic_fetch_add(&(x), (n), __ATOMIC_RELAXED)
""" + marker)
    marker = "case GQ_IQ3_S_R16: {   /* IQ4_XS_R16's layout:"
    replace(header, marker, "case GQ_IQ3_S_R16: { COUNT_IQ(iq_blocks, 1); /* IQ4_XS_R16's layout:")
    marker = "case GQ_IQ3_S: GQ_F8_N(gq_f8_iq3_s("
    replace(header, marker, "case GQ_IQ3_S: COUNT_IQ(iq_file_rows, 8); GQ_F8_N(gq_f8_iq3_s(")
    marker = "case GQ_IQ3_S_R16: gq_r16h_iq3_s_rows("
    replace(header, marker, "case GQ_IQ3_S_R16: COUNT_IQ(iq_code_rows, 16); gq_r16h_iq3_s_rows(")
    source = c / "qwen38.c"
    for phase, marker in (("ready", "    Q38Spec spec=q38_spec_begin(m,ids,np);"),
                          ("end", "    q38_spec_end(m, &spec);")):
        replace(source, marker, marker + f'''
    fprintf(stderr,"[iq3] {phase} %llu %llu %llu\\n",iq_blocks,iq_file_rows,iq_code_rows);''')
    subprocess.run(["make", "ARCH=native", "qwen38"], cwd=c, check=True)


def probe(root, arm, model, forced):
    tag = arm + ("-positive" if forced else "-trace")
    with (root / f"{tag}.jsonl").open("x") as out, (root / f"{tag}.err").open("x") as err:
        # Keep the first full request. The timed and parity series use all five.
        code = "import decode_probe as p; p.TASKS=p.TASKS[:1]; p.main()"
        env = dict(os.environ, LAB_IQ3=str(int(forced)), DUMP=str(root / f"{tag}.bin"))
        subprocess.run([sys.executable, "-B", "-c", code, root / f"{arm}-calls/c", model,
                        "ref", root / f"{tag}.usage"], cwd=HERE, env=env,
                       stdout=out, stderr=err, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    if root.is_relative_to(HERE.parents[2]) or os.getenv("GQ_EXACT"):
        parser.error("Use an external results directory and unset GQ_EXACT")
    for arm, rev in REVS.items():
        trace(root / f"{arm}-calls", rev)
    for forced in (False, True):
        for arm in REVS:
            probe(root, arm, args.model.resolve(), forced)
