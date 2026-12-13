"""Inject the single-activation IQ3_S probe into a disposable upstream export."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
if (root.parent / ".git").exists() or (root / ".git").exists():
    raise SystemExit("Use an archive outside the checkout")
header = root / "ggml_quants.h"
source = header.read_text()
probe = Path(__file__).with_name("iq3_probe.c").read_text()
kernel = probe[probe.index("static inline"):probe.index("enum { EXPERTS")]
anchor = "GQ_F8R(gq_f8_iq3_s,"
dispatch = "case GQ_IQ3_S: GQ_F8_N(gq_f8_iq3_s("
if source.count(anchor) != 1 or source.count(dispatch) != 1 or "void fused(" in source:
    raise SystemExit("Unexpected source revision")
header.write_text(source.replace(anchor, kernel + anchor).replace(
    dispatch, """case GQ_IQ3_S:
                if (n == 1 && a->S == 1) {
                    fused(ys, rw, (int)rb, xq, dx, I, 0, 0);
                    break;
                }
                GQ_F8_N(gq_f8_iq3_s("""))
