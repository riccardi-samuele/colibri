"""Screen one in-memory representation per expert on a disposable CPU build."""
from pathlib import Path
import sys

from iq3_cross import replace

root = Path(sys.argv[1]).resolve()
if any((p / ".git").exists() for p in (root, *root.parents)):
    raise SystemExit("Use a disposable archive outside the checkout")
marker = "const int st=q38_gg_held_type(t[k]->type,os[k],is[k]);"
replace(root / "qwen38_core.h", marker, """int st=q38_gg_held_type(t[k]->type,os[k],is[k]);
#ifdef GQ_R16_ON
    if(H==2048 && I==512 && t[k]->type==GQ_IQ3_S && !gq_exact_mode()
       && getenv("LAB_IQ3") && !strcmp(getenv("LAB_IQ3"),"1")) {
        st=GQ_IQ3_S_R16;
        if(gq_row_bytes(st,is[k])*os[k]!=565248)abort();
    }
#endif""")
