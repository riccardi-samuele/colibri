/* GNU ld wrappers for a disposable GCC CPU build. Single serve stream only. */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { THREADS=4, STAGES=16, SITES=256 };
typedef void (*body)(void *);
extern void __real_GOMP_parallel(body,void *,unsigned,unsigned);
extern void __real_GOMP_barrier(void);
extern void __real_GOMP_loop_end(void);

typedef struct {
    int stages, team;
    double enter, leave, before[STAGES], after[STAGES];
} lane;
typedef struct {
    body fn;
    void *data;
    _Alignas(64) lane lanes[THREADS];
} job;
typedef struct {
    body fn;
    int team, calls, barriers;
    double wall, start, release, join, slack;
} site;
static site sites[SITES];
static int count, steps;
static _Thread_local int enabled;
static _Thread_local lane *current;

static double stamp(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}

static void worker(void *opaque) {
    job *j=opaque;
    int id=omp_get_thread_num();
    if (id>=THREADS || current) abort();
    current=&j->lanes[id];
    current->team=omp_get_num_threads();
    current->enter=stamp();
    j->fn(j->data);
    current->leave=stamp();
    current=NULL;
}

static void sync_point(void (*fn)(void)) {
    if (!current) { fn(); return; }
    int k=current->stages++;
    if (k>=STAGES) abort();
    current->before[k]=stamp();
    fn();
    current->after[k]=stamp();
}

void __wrap_GOMP_barrier(void) { sync_point(__real_GOMP_barrier); }
void __wrap_GOMP_loop_end(void) { sync_point(__real_GOMP_loop_end); }

void __wrap_GOMP_parallel(body fn,void *data,unsigned n,unsigned flags) {
    if (!enabled) { __real_GOMP_parallel(fn,data,n,flags); return; }
    job j={.fn=fn,.data=data};
    double begin=stamp();
    __real_GOMP_parallel(worker,&j,n,flags);
    double end=stamp();
    lane *a=j.lanes;
    int team=a->team, stages=a->stages, i=0;
    if (team<1 || team>THREADS) abort();
    while (i<count && (sites[i].fn!=fn || sites[i].team!=team)) i++;
    if (i==SITES) abort();
    if (i==count) sites[count++]=(site){.fn=fn,.team=team};
    site *s=&sites[i];
    s->calls++;
    s->wall+=end-begin;
    s->barriers+=stages;
    double first=end, last=begin;
    for (int t=0;t<team;t++) {
        if (a[t].team!=team || a[t].stages!=stages) abort();
        if (a[t].enter<first) first=a[t].enter;
        if (a[t].leave>last) last=a[t].leave;
    }
    s->start+=first-begin;
    s->join+=end-last;
    for (int k=0;k<=stages;k++) {
        double arrival=begin, resume=end, sum=0;
        for (int t=0;t<team;t++) {
            double b=k==stages?a[t].leave:a[t].before[k];
            double e=k==stages?end:a[t].after[k];
            if (b>arrival) arrival=b;
            if (e<resume) resume=e;
            sum+=b;
        }
        if (resume<arrival) abort();
        if (k<stages) s->release+=resume-arrival;
        s->slack+=arrival-sum/team;
    }
}

void lab_begin(void) { enabled=1; }
void lab_end(int final) {
    enabled=0;
    if (++steps>79) abort();
    if (!final) return;
    if (steps!=79) abort();
    for (int i=0;i<count;i++) {
        site *s=&sites[i];
        fprintf(stderr,"[team] %p %d %d %d %.9f %.9f %.9f %.9f %.9f\n",
                (void *)s->fn,s->team,s->calls,s->barriers,s->wall,
                s->start,s->release,s->join,s->slack);
    }
    fprintf(stderr,"[steps] %d\n",steps);
    steps=count=0;
}
