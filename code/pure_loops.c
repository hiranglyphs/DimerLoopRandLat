/* Uniform sampling of the dimer coverings of a lattice with three bonds per site, and the loops formed by the bonds without a dimer.
   nn[3 * i + j]: neighbours of site i.  m[i]: site that shares a dimer with i. */
#include <stdint.h>
#include <stdlib.h>
static uint64_t s[4];
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next(void) {                                                     /* xoshiro256** */
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r;
}
static int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }

/* equilibration has to be at least 1.  out: 1 - S4/S2^2, S2/N and the longest loop of every measurement */
int pure_loops(int N, const int32_t *nn, int32_t *m, uint64_t seed, int equilibration, int measurements, int moves_per_site, double *out) {
    for (int i = 0; i < 4; i++) { uint64_t z = (seed += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; s[i] = z ^ (z >> 31); }
    int32_t *seen = calloc(N, sizeof *seen); if (!seen) return 1;
    int64_t moves = 0, worms = 0, per = 0;
    for (int t = 0; t < equilibration + measurements; t++) {
        /* the number of worms between measurements is fixed after the equilibration. Stopping after a number of moves instead
           would favour the states reached by long worms. */
        if (t == equilibration) per = 1 + (int64_t)((double)moves_per_site * N * worms / moves);
        for (int64_t k = 0, n = 0; t < equilibration ? k < (int64_t)moves_per_site * N : n < per; n++, worms++) {
            int a = below(N), v = m[a];                                          /* remove the dimer (a, v): a is the tail, v the head */
            for (;;) {
                int x = nn[3 * v + below(3)]; k++; moves++;
                if (x == a) { m[v] = a; m[a] = v; break; }
                int y = m[x]; m[v] = x; m[x] = v; v = y;                         /* new dimer (v, x), the old partner of x is the head */
            }
        }
        if (t < equilibration) continue;
        double S2 = 0, S4 = 0, longest = 0;
        for (int a = 0; a < N; a++) {
            if (seen[a] == t + 1) continue;
            int c = a, p = -1; double l = 0;
            do {
                int n = -1; seen[c] = t + 1; l++;
                for (int j = 0; j < 3; j++) { int z = nn[3 * c + j]; if (z != m[c] && z != p) n = z; }
                p = c; c = n;
            } while (c != a);
            S2 += l * l; S4 += l * l * l * l; if (l > longest) longest = l;
        }
        double *o = out + 3 * (t - equilibration); o[0] = 1 - S4 / (S2 * S2); o[1] = S2 / N; o[2] = longest;
    }
    free(seen); return 0;
}
