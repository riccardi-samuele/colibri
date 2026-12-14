"""Instrument only decode in a disposable, non-PIE Linux GCC export."""
from pathlib import Path
import subprocess
import sys
from dn_local import export
from iq3_cross import replace

root = Path(sys.argv[1]).resolve()
export(root,Path(sys.argv[2]))
c = root/'c'
line = '        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);'
replace(c/'qwen38.c',line,'''        extern void lab_begin(void), lab_end(int);
        lab_begin();
''' + line + '''
        lab_end(s==q->max_tok-2);''')
replace(c/'qwen38_core.h','const char *enabled=getenv("COLI_TIMERS");',
        'const char *enabled="1";')
subprocess.run(['gcc','-O3','-march=native','-fopenmp','-pthread','-no-pie',
                'qwen38.c',Path(__file__).with_name('omp_trace.c').resolve(),
                '-Wl,--wrap=GOMP_parallel,--wrap=GOMP_barrier,--wrap=GOMP_loop_end',
                '-lm','-o','qwen38'],cwd=c,check=True)
