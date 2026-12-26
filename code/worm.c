/* Worm Monte Carlo for the fully packed dimer-loop model on an arbitrary
 * simple graph, stored as compressed neighbour lists.
 *
 * Link state per edge: 0 empty, 1 loop segment, 2 dimer.  Every site has
 * link-state sum exactly 2.  Weight w^(n_d).
 *
 * Compiled automatically by wormlib.py:  cc -O3 -march=native -shared -fPIC -o libworm.so worm.c -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { uint64_t s[4]; } rng_t;

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_next(rng_t *r) {            /* xoshiro256** */
    uint64_t *s = r->s;
    uint64_t res = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
}
static inline double rng_u01(rng_t *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline uint32_t rng_int(rng_t *r, uint32_t n) {   /* [0,n), Lemire */
    uint64_t m = (uint64_t)(uint32_t)(rng_next(r) >> 32) * (uint64_t)n;
    return (uint32_t)(m >> 32);
}
static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
void rng_seed(uint64_t *state4, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) state4[i] = splitmix(&x);
}

/* ---------------- worm ---------------- */
typedef struct {
    const int32_t *indptr, *nbr, *eid;
    int8_t *es;
} G;

static inline int site_kind(const G *g, int v) {
    int kind = 0;
    for (int k = g->indptr[v]; k < g->indptr[v + 1]; k++) {
        int s = g->es[g->eid[k]];
        if (s == 2) return 2;
        if (s == 1) kind = 1;
    }
    return kind;
}

/* arrival: returns 1 and sets *newp if found */
static inline int move_pivot(const G *g, rng_t *r, int een, int pi, int *newp) {
    int a = g->indptr[een], b = g->indptr[een + 1];
    for (int k = a; k < b; k++)
        if (g->es[g->eid[k]] == 2 && g->nbr[k] != pi) { *newp = g->nbr[k]; return 1; }
    int n_loop = 0;
    for (int k = a; k < b; k++)
        if (g->es[g->eid[k]] == 1 && g->nbr[k] != pi) n_loop++;
    if (n_loop > 0) {
        int pick = rng_int(r, n_loop), c = 0;
        for (int k = a; k < b; k++)
            if (g->es[g->eid[k]] == 1 && g->nbr[k] != pi) {
                if (c == pick) { *newp = g->nbr[k]; return 1; }
                c++;
            }
    }
    return 0;
}

static inline int spectator(const G *g, int p, int een, int *spec) {
    int a = g->indptr[p], b = g->indptr[p + 1];
    for (int k = a; k < b; k++)
        if (g->es[g->eid[k]] == 2) { *spec = g->nbr[k]; return 1; }
    int first = -1, second = -1, n_hit = 0;
    for (int k = a; k < b; k++)
        if (g->es[g->eid[k]] == 1) {
            if (n_hit == 0) first = g->nbr[k];
            else if (n_hit == 1) second = g->nbr[k];
            n_hit++;
        }
    if (n_hit < 2) return 0;
    *spec = (first == een) ? second : first;
    return 1;
}

/* one elementary step; returns 0 ok, 1 failure */
static inline int worm_walk(const G *g, rng_t *r, double w, int *een, int *pi) {
    int p;
    if (!move_pivot(g, r, *een, *pi, &p)) return 1;
    int s = -1;
    int has = spectator(g, p, *een, &s);
    int a = g->indptr[p], z = g->indptr[p + 1] - a;
    double total = has ? (z - 1.0 + w) : (double)z;
    double u = rng_u01(r) * total, acc = 0.0;
    int ex = z - 1;
    for (int k = 0; k < z; k++) {
        double wk = (has && g->nbr[a + k] == s) ? w : 1.0;
        acc += wk;
        if (u < acc) { ex = k; break; }
    }
    int k_en = -1;
    for (int k = 0; k < z; k++) if (g->nbr[a + k] == *een) { k_en = k; break; }
    if (k_en < 0) return 1;
    g->es[g->eid[a + k_en]] -= 1;
    g->es[g->eid[a + ex]] += 1;
    *een = g->nbr[a + ex];
    *pi = p;
    return 0;
}

/* one worm; returns code (0 ok, 1 arrival failure, 2 tail on empty site,
 * 3 step cap); *steps gets the number of elementary steps taken */
static int one_worm(const G *g, rng_t *r, double w, int N, int64_t cap,
                    int64_t *steps) {
    int v0 = rng_int(r, N);
    int een = v0, pi = v0;
    *steps = 0;
    int kind = site_kind(g, v0);
    if (kind == 0) return 2;
    if (kind == 2 && rng_u01(r) >= 0.5) return 0;
    for (int64_t t = 0; t < cap; t++) {
        if (worm_walk(g, r, w, &een, &pi)) return 1;
        (*steps)++;
        if (een == v0) return 0;
    }
    return 3;
}

/* loop-size observables of the closed configuration.  A dimer is a loop of
 * length 2.  visited: caller-provided scratch of N bytes. */
static void measure(const G *g, int N, int E, uint8_t *visited,
                    double *nd, double *S2, double *S4, double *lmax) {
    memset(visited, 0, N);
    double s2 = 0, s4 = 0, lm = 0;
    int ndim = 0;
    for (int e = 0; e < E; e++) ndim += (g->es[e] == 2);
    for (int v0 = 0; v0 < N; v0++) {
        if (visited[v0]) continue;
        int dimer_k = -1, has_loop = 0;
        for (int k = g->indptr[v0]; k < g->indptr[v0 + 1]; k++) {
            int s = g->es[g->eid[k]];
            if (s == 2) { dimer_k = k; break; }
            if (s == 1) has_loop = 1;
        }
        if (dimer_k >= 0) {
            visited[v0] = 1; visited[g->nbr[dimer_k]] = 1;
            s2 += 4.0; s4 += 16.0; if (lm < 2) lm = 2;
            continue;
        }
        if (!has_loop) { visited[v0] = 1; continue; }
        int prev = -1, cur = v0, length = 0;
        for (;;) {
            visited[cur] = 1;
            int nk = -1;
            for (int k = g->indptr[cur]; k < g->indptr[cur + 1]; k++)
                if (g->es[g->eid[k]] == 1 && (prev < 0 || g->nbr[k] != prev)) { nk = k; break; }
            if (nk < 0) break;
            prev = cur; cur = g->nbr[nk]; length++;
            if (cur == v0 || length > N) break;
        }
        double l = (double)length;
        s2 += l * l; s4 += l * l * l * l; if (lm < l) lm = l;
    }
    *nd = ndim; *S2 = s2; *S4 = s4; *lmax = lm;
}

int check_packing(const int32_t *indptr, const int32_t *eid, const int8_t *es, int N) {
    for (int v = 0; v < N; v++) {
        int s = 0;
        for (int k = indptr[v]; k < indptr[v + 1]; k++) {
            int x = es[eid[k]];
            if (x < 0 || x > 2) return 0;
            s += x;
        }
        if (s != 2) return 0;
    }
    return 1;
}

/* Run n_sweeps sweeps (K worms each) at fugacity w.  After each sweep, if
 * out != NULL record (n_d, S2, S4, lmax, steps) at out[5*i..]; steps is the
 * total worm steps in that sweep.  rng_state is updated in place.
 * Returns 0 on success, else the worm error code (config may be corrupt). */
int run_sweeps(const int32_t *indptr, const int32_t *nbr, const int32_t *eid,
               int8_t *es, int N, int E, double w, int K, int64_t n_sweeps,
               uint64_t *rng_state, double *out, int64_t max_steps_per_site) {
    G g = { indptr, nbr, eid, es };
    rng_t r; memcpy(r.s, rng_state, sizeof r.s);
    uint8_t *vis = out ? (uint8_t *)malloc(N) : NULL;
    int64_t cap = max_steps_per_site * (int64_t)N;
    int code = 0;
    for (int64_t i = 0; i < n_sweeps && !code; i++) {
        int64_t tot = 0;
        for (int j = 0; j < K; j++) {
            int64_t st;
            code = one_worm(&g, &r, w, N, cap, &st);
            tot += st;
            if (code) break;
        }
        if (!code && out) {
            double nd, S2, S4, lm;
            measure(&g, N, E, vis, &nd, &S2, &S4, &lm);
            double *o = out + 5 * i;
            o[0] = nd; o[1] = S2; o[2] = S4; o[3] = lm; o[4] = (double)tot;
        }
    }
    free(vis);
    memcpy(rng_state, r.s, sizeof r.s);
    return code;
}

/* stand-alone measurement of the current configuration */
void measure_config(const int32_t *indptr, const int32_t *nbr, const int32_t *eid,
                    int8_t *es, int N, int E, double *res4) {
    G g = { indptr, nbr, eid, es };
    uint8_t *vis = (uint8_t *)malloc(N);
    measure(&g, N, E, vis, &res4[0], &res4[1], &res4[2], &res4[3]);
    free(vis);
}

/* ---------------- maximum-cardinality matching (Edmonds blossom) ----------
 * Randomised greedy start in the vertex order given by perm, then
 * augmenting paths from the exposed vertices (also in perm order).
 * match[v] = partner or -1.  Returns the matching size. */
typedef struct {
    int N;
    const int32_t *ip, *nb;
    int *match, *p, *base, *q;
    uint8_t *used, *blossom, *used2;
} MT;

static int mt_lca(MT *m, int a, int b) {
    memset(m->used2, 0, m->N);
    for (;;) {
        a = m->base[a];
        m->used2[a] = 1;
        if (m->match[a] == -1) break;
        a = m->p[m->match[a]];
    }
    for (;;) {
        b = m->base[b];
        if (m->used2[b]) return b;
        b = m->p[m->match[b]];
    }
}

static void mt_mark(MT *m, int v, int b, int children) {
    while (m->base[v] != b) {
        m->blossom[m->base[v]] = m->blossom[m->base[m->match[v]]] = 1;
        m->p[v] = children;
        children = m->match[v];
        v = m->p[m->match[v]];
    }
}

static int mt_find_path(MT *m, int root) {
    int N = m->N;
    memset(m->used, 0, N);
    for (int i = 0; i < N; i++) { m->p[i] = -1; m->base[i] = i; }
    m->used[root] = 1;
    int qh = 0, qt = 0;
    m->q[qt++] = root;
    while (qh < qt) {
        int v = m->q[qh++];
        for (int k = m->ip[v]; k < m->ip[v + 1]; k++) {
            int to = m->nb[k];
            if (m->base[v] == m->base[to] || m->match[v] == to) continue;
            if (to == root || (m->match[to] != -1 && m->p[m->match[to]] != -1)) {
                int cb = mt_lca(m, v, to);
                memset(m->blossom, 0, N);
                mt_mark(m, v, cb, to);
                mt_mark(m, to, cb, v);
                for (int i = 0; i < N; i++)
                    if (m->blossom[m->base[i]]) {
                        m->base[i] = cb;
                        if (!m->used[i]) { m->used[i] = 1; m->q[qt++] = i; }
                    }
            } else if (m->p[to] == -1) {
                m->p[to] = v;
                if (m->match[to] == -1) return to;
                int t2 = m->match[to];
                m->used[t2] = 1;
                m->q[qt++] = t2;
            }
        }
    }
    return -1;
}

int max_matching(int N, const int32_t *indptr, const int32_t *nbr,
                 const int32_t *perm, int32_t *match_out) {
    MT m;
    m.N = N; m.ip = indptr; m.nb = nbr;
    m.match = (int *)malloc(N * sizeof(int));
    m.p = (int *)malloc(N * sizeof(int));
    m.base = (int *)malloc(N * sizeof(int));
    m.q = (int *)malloc(N * sizeof(int));
    m.used = (uint8_t *)malloc(N); m.blossom = (uint8_t *)malloc(N);
    m.used2 = (uint8_t *)malloc(N);
    for (int i = 0; i < N; i++) m.match[i] = -1;
    for (int ii = 0; ii < N; ii++) {          /* greedy */
        int v = perm[ii];
        if (m.match[v] != -1) continue;
        for (int k = indptr[v]; k < indptr[v + 1]; k++)
            if (m.match[nbr[k]] == -1) { m.match[v] = nbr[k]; m.match[nbr[k]] = v; break; }
    }
    for (int ii = 0; ii < N; ii++) {
        int v = perm[ii];
        if (m.match[v] != -1) continue;
        int w = mt_find_path(&m, v);
        while (w != -1) {
            int pv = m.p[w], ppv = m.match[pv];
            m.match[w] = pv; m.match[pv] = w;
            w = ppv;
        }
    }
    int cnt = 0;
    for (int i = 0; i < N; i++) { match_out[i] = m.match[i]; cnt += (m.match[i] != -1); }
    free(m.match); free(m.p); free(m.base); free(m.q);
    free(m.used); free(m.blossom); free(m.used2);
    return cnt / 2;
}
