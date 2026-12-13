"""Build the experimental CPU router with reference, verification and candidate modes."""
from pathlib import Path
import sys
from build_trace import HERE, main, replace_once


def router(text):
    signature = "static void q38_matmul(float *y, const float *x, const float *W, int S, int I, int O) {"
    ref = signature.replace("q38_matmul(", "trial_reference(")
    text = replace_once(text, signature, (HERE / "router.h").read_text() + "\n" + ref)
    marker = "static void q38_weight_free(Q38Weight *weight) {"
    wrapper = signature + r'''
    if(I==2048 && O==256 && S>=8 && S<=256){
        const char *mode=getenv("TRIAL_ROUTER");
        if(mode && !strcmp(mode,"tile")){
            router_tile(y,x,W,S);
            return;
        }
        if(mode && !strcmp(mode,"verify")){
            static unsigned calls;
            size_t bytes=(size_t)S*O*sizeof(float);
            float *ref=malloc(bytes);
            if(!ref)abort();
            double us[2];
            unsigned first;
            #pragma omp atomic capture
            first=calls++;
            for(unsigned pass=0;pass<2;pass++){
                unsigned tile=(pass+first)&1;
                double start=now_s();
                if(tile)router_tile(y,x,W,S);
                else trial_reference(ref,x,W,S,I,O);
                us[tile]=(now_s()-start)*1e6;
            }
            if(memcmp(y,ref,bytes)){
                fprintf(stderr,"Router mismatch at call %u (S=%d)\n",first,S);
                abort();
            }
            fprintf(stderr,"[router-us] %d %.3f %.3f\n",S,us[0],us[1]);
            free(ref);
            return;
        }
    }
    trial_reference(y,x,W,S,I,O);
}

'''
    return replace_once(text, marker, wrapper + marker)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), router)
