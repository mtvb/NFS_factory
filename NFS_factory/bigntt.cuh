// bigntt.cuh: the NTT engine of gputf's bigmul.cuh (/store/gcd, 4fa7d87), without the cuFFT engine, in namespace
// bigntt, for the root step of NFS_factory (Gpu_root): exact products of up to 2^LGMAX = 2^27 limbs (8.6 Gbit).
// bigmul.cuh - exact big-integer multiplication engines on the GPU (used by mulcheck.cu and gpumod.cu)
//
// NTT engine: five 32-bit primes p = k*2^27+1, digits = 64-bit GMP limbs (coefficients < 2^154 < P ~ 2^157),
//   power-of-two lengths 2^13..2^27 limbs (product up to 8.6 Gbit). Montgomery arithmetic, data kept in normal
//   form (twiddles in Montgomery form). Transform = 2-3 shared-memory passes of radix 2^r (r <= 9, four-step
//   twists between passes); the last forward pass, the pointwise product and the first inverse pass are one
//   kernel. Forward DIF natural->bit-reversed, inverse DIT bit-reversed->natural, no bit reversal pass.
//   CRT (Garner, 5 primes) straight into limbs.
// FFT engine: cuFFT double D2Z/Z2D in place, 16-bit balanced digits, lengths 2^a*{1,3,5,9,15}.
// Both: one operand is a cached (prescaled) transform; products are linear (low nout limbs) or cyclic
//   (mod beta^L - 1); carries are resolved on the GPU (atomic chain kernel), no host round trips.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cub/cub.cuh>
namespace bigntt {
static const long NOF = 1L << 62; // "no fold"

#define CK(x) do{cudaError_t e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"CUDA %s at %s:%d\n",cudaGetErrorString(e_),__FILE__,__LINE__);exit(1);}}while(0)

static const int TPB = 256;
#ifndef NTT_NT
#define NTT_NT 512   // threads per NTT tile block (8192-element tiles)
#endif
static inline unsigned nblk(long n, int t = TPB) { return (unsigned)((n + t - 1) / t); }

// ---------------------------------------------------------------------------------------------------------
// carry chain: add car[j] (small signed) into limb j+1 and propagate; cyclic: limb n wraps to limb 0
// (end-around carry, i.e. arithmetic mod beta^n - 1). Atomic adds make concurrent chains exact.
__global__ void k_chain(uint64_t* out, const int8_t* car, long n, int cyc) {
  long j = blockIdx.x * (long)blockDim.x + threadIdx.x; if (j >= n) return;
  int c = car[j]; if (!c) return;
  long i = j + 1;
  while (c) {
    if (i >= n) { if (!cyc) return; i -= n; }
    unsigned long long add = (unsigned long long)(long long)c;
    unsigned long long old = atomicAdd((unsigned long long*)(out + i), add), nw = old + add;
    if (c > 0) c = (nw < old) ? 1 : 0; else c = (nw > old) ? -1 : 0;
    i++;
  }
}

// Parallel carry resolution for non-negative carries (any length of carry chains):
// value = sum (out_j + car_{j-1}) beta^j, car_j >= 0 (uint32); cyclic: car_{n-1} wraps to limb 0 (mod beta^n - 1).
// Step 1: o_j = out_j + car_{j-1} -> carry e_j in {0,1}; state G (e_j = 1), P (o_j all ones), K otherwise.
// Step 2: exclusive scan of states with a.b = (b == P ? a : b) (carry-lookahead), CUB decoupled look-back.
// Step 3: carry into j = (prefix == G) or (cyclic and prefix == P and the total == G); out_j += carry.
enum : uint8_t { CK_K = 0, CK_P = 1, CK_G = 2 };
struct CarryOp { __device__ __forceinline__ uint8_t operator()(uint8_t a, uint8_t b) const { return b == CK_P ? a : b; } };
__global__ void k_res1(uint64_t* out, const uint32_t* __restrict__ car, long n, int cyc, uint8_t* stt) {
  long j = blockIdx.x * (long)blockDim.x + threadIdx.x; if (j >= n) return;
  uint32_t c = j ? car[j - 1] : (cyc ? car[n - 1] : 0);
  uint64_t o = out[j] + (uint64_t)c; bool e = o < (uint64_t)c;
  out[j] = o; stt[j] = e ? CK_G : (o == ~0ull ? CK_P : CK_K);
}
__global__ void k_res3(uint64_t* out, long n, int cyc, const uint8_t* __restrict__ stt, const uint8_t* __restrict__ pre) {
  long j = blockIdx.x * (long)blockDim.x + threadIdx.x; if (j >= n) return;
  uint8_t tot = stt[n - 1] == CK_P ? pre[n - 1] : stt[n - 1];
  uint8_t p = pre[j];
  if (p == CK_G || (cyc && p == CK_P && tot == CK_G)) out[j] += 1;
}
struct Resolver {
  void* tmp = nullptr; size_t tb = 0; uint8_t *stt = nullptr, *pre = nullptr; long cap = 0;
  void init(long n) {
    cap = n; CK(cudaMalloc(&stt, n)); CK(cudaMalloc(&pre, n));
    CK(cub::DeviceScan::ExclusiveScan(nullptr, tb, stt, pre, CarryOp(), (uint8_t)CK_P, (int)n)); CK(cudaMalloc(&tmp, tb));
  }
  void release() { cudaFree(tmp); cudaFree(stt); cudaFree(pre); tmp = nullptr; stt = pre = nullptr; tb = 0; cap = 0; }
  void run(uint64_t* out, const uint32_t* car, long n, bool cyc, cudaStream_t st) {
    if (n > cap) { fprintf(stderr, "resolver too small\n"); exit(1); }
    k_res1<<<nblk(n), TPB, 0, st>>>(out, car, n, cyc, stt);
    size_t t = tb; CK(cub::DeviceScan::ExclusiveScan(tmp, t, stt, pre, CarryOp(), (uint8_t)CK_P, (int)n, st));
    k_res3<<<nblk(n), TPB, 0, st>>>(out, n, cyc, stt, pre);
  }
};

// =========================================================================================================
namespace ntt {
constexpr int NP = 5, LGMAX = 27, RMAX = 9, TLB = 14, NMIN = 13;
static const uint32_t PR[NP] = {2013265921u, 2281701377u, 3221225473u, 3489660929u, 3892314113u};
struct U5 { uint32_t v[NP]; };
struct Cst {
  uint32_t p[NP], pinv[NP], r2[NP];
  uint32_t ginv[NP], gm[NP][NP];            // Garner constants (Montgomery form)
  const uint32_t *tl[NP], *th[NP], *sr[NP], *sri[NP];
};
__constant__ Cst KC;

__device__ __forceinline__ uint32_t mmul(uint32_t a, uint32_t b, uint32_t p, uint32_t pinv) { // a*b/2^32 mod p
  uint64_t t = (uint64_t)a * b; uint32_t m = (uint32_t)t * pinv; uint32_t mh = __umulhi(m, p), th = (uint32_t)(t >> 32);
  uint32_t r = th - mh; return th < mh ? r + p : r;
}
__device__ __forceinline__ uint32_t addm(uint32_t a, uint32_t b, uint32_t p) { uint32_t s = a + b; return (s < a || s >= p) ? s - p : s; }
__device__ __forceinline__ uint32_t subm(uint32_t a, uint32_t b, uint32_t p) { uint32_t d = a - b; return a < b ? d + p : d; }
__device__ __forceinline__ uint32_t red64(uint64_t x, uint32_t p, uint32_t pinv, uint32_t r2) {
  uint32_t h = mmul((uint32_t)(x >> 32), r2, p, pinv); uint32_t l = (uint32_t)x; if (l >= p) l -= p; if (l >= p) l -= p;
  return addm(h, l, p);
}
// input element i: limbs a[i + b*fold] (+ a2[i + b*fold]) summed mod p (fold = cyclic folding of a long
// operand; a2 = optional second operand added digit-wise, i.e. without carries), 0 beyond
__device__ __forceinline__ uint32_t load_in(const uint64_t* __restrict__ a, long na, const uint64_t* __restrict__ a2, long na2, long fold, long i, int pi) {
  if (i >= fold) return 0;
  const uint32_t p = KC.p[pi], q = KC.pinv[pi], r2 = KC.r2[pi];
  uint32_t s = 0;
  for (long j = i; j < na; j += fold) s = addm(s, red64(a[j], p, q, r2), p);
  for (long j = i; j < na2; j += fold) s = addm(s, red64(a2[j], p, q, r2), p);
  return s;
}
__device__ __forceinline__ uint32_t twist(int pi, uint32_t e, uint32_t p, uint32_t q) { // omega_{2^27}^e, Montgomery form
  return mmul(__ldg(KC.tl[pi] + (e & ((1u << TLB) - 1))), __ldg(KC.th[pi] + (e >> TLB)), p, q);
}

// Tile transforms: ROWS = 2^R rows (transform index t) x CC columns (independent transforms); smem row stride CC+1.
// The R stages run in rounds of K <= 3 stages (radix 2^K in registers): a thread loads the 2^K elements
// t = hi*2^(R-L0) + t0 + i*S (S = 2^(R-L0-K), i < 2^K) of one column, does stages L0..L0+K-1, stores them.
// At stage L0+lp the pair is (i, i+h), h = 2^(K-1-lp), twiddle omega_{2^R}^(j*2^(L0+lp)), j = t0 + (i mod h)*S.
// ld(t, col, i) / st(t, col, i, v) are called with i = 0, 1, ... in order; mid(t, col, i, v) runs between the
// forward (DIF) and the inverse (DIT) stages of a fused round.
template <int R> struct Rounds;  // K of the rounds, forward order
template <> struct Rounds<9> { static constexpr int n = 3, K0 = 3, K1 = 3, K2 = 3; };
template <> struct Rounds<8> { static constexpr int n = 3, K0 = 3, K1 = 3, K2 = 2; };
template <> struct Rounds<7> { static constexpr int n = 3, K0 = 3, K1 = 2, K2 = 2; };
template <> struct Rounds<6> { static constexpr int n = 2, K0 = 3, K1 = 3, K2 = 0; };
template <> struct Rounds<5> { static constexpr int n = 2, K0 = 3, K1 = 2, K2 = 0; };
template <int R> struct Tile { static constexpr int CC = (R >= 9) ? 16 : 32; static constexpr int G = 8192 >> R;
  static constexpr int KL = Rounds<R>::n == 3 ? Rounds<R>::K2 : Rounds<R>::K1; };   // K of the last forward round

template <int K, bool DIT> __device__ __forceinline__ void bfly(uint32_t* v, const uint32_t* sw, int t0, int S, int L0, uint32_t p, uint32_t q) {
#pragma unroll
  for (int s = 0; s < K; s++) {
    const int lp = DIT ? K - 1 - s : s, h = 1 << (K - 1 - lp);
#pragma unroll
    for (int i = 0; i < (1 << K); i++) if (!(i & h)) {
      const uint32_t w = sw[(t0 + (i & (h - 1)) * S) << (L0 + lp)];
      const uint32_t a = v[i], b = v[i + h];
      if (!DIT) { v[i] = addm(a, b, p); v[i + h] = mmul(subm(a, b, p), w, p, q); }
      else { const uint32_t c = mmul(b, w, p, q); v[i] = addm(a, c, p); v[i + h] = subm(a, c, p); }
    }
  }
}
// one round; DIF and/or DIT stages (both = fused round of the middle kernel). COLFAST: consecutive threads
// take consecutive columns (strided passes) or consecutive t0 (contiguous last pass)
template <int R, int CC, int K, int L0, bool COLFAST, bool DIF, bool DIT, class Ld, class Mid, class St>
__device__ __forceinline__ void tround(const uint32_t* sw, const uint32_t* swi, uint32_t p, uint32_t q, Ld ld, Mid mid, St st) {
  constexpr int S = 1 << (R - L0 - K), NGC = 1 << (R - K), NG = NGC * CC;
  for (int g = threadIdx.x; g < NG; g += blockDim.x) {
    int col, gi; if (COLFAST) { col = g % CC; gi = g / CC; } else { gi = g % NGC; col = g / NGC; }
    const int t0 = gi & (S - 1), tb = ((gi >> (R - L0 - K)) << (R - L0)) + t0;
    uint32_t v[1 << K];
#pragma unroll
    for (int i = 0; i < (1 << K); i++) v[i] = ld(tb + i * S, col, i);
    if (DIF) bfly<K, false>(v, sw, t0, S, L0, p, q);
#pragma unroll
    for (int i = 0; i < (1 << K); i++) v[i] = mid(tb + i * S, col, i, v[i]);
    if (DIT) bfly<K, true>(v, swi, t0, S, L0, p, q);
#pragma unroll
    for (int i = 0; i < (1 << K); i++) st(tb + i * S, col, i, v[i]);
  }
}
#define NOMID [&](int, int, int, uint32_t v) { return v; }

// forward strided pass, stages s0..s0+R-1 (not the last pass). Tile = CC consecutive columns base0..base0+CC-1
// of the 2^(n-s0) block; element (t, col) at origin + col + t*2^hl. After the stages, element t of column
// `base` is multiplied by omega_{2^(n-s0)}^(base*bitrev_R(t)). In the last round (rows tb + i, tb multiple
// of 2^KL) that twist = A(tb) * U[col][bitrev_KL(i)], U from a per-block table: one table lookup per 2^KL elements.
template <int R, bool FIRST>
__global__ void __launch_bounds__(NTT_NT) k_fwd(int n, int s0, const uint64_t* __restrict__ a, long na, const uint64_t* __restrict__ a2, long na2, long fold, uint32_t* __restrict__ buf) {
  constexpr int ROWS = 1 << R, CC = Tile<R>::CC, SR = CC + 1, KL = Tile<R>::KL;
  __shared__ uint32_t sh[ROWS * SR]; __shared__ uint32_t sw[ROWS / 2]; __shared__ uint32_t U[CC << KL];
  const int pi = blockIdx.y; const uint32_t p = KC.p[pi], q = KC.pinv[pi];
  uint32_t* b = buf + ((long)pi << n);
  const int hl = n - s0 - R, s2 = s0 + LGMAX - n; const long col0 = (long)blockIdx.x * CC; const long base0 = col0 & ((1L << hl) - 1);
  const long origin = ((col0 >> hl) << (n - s0)) + base0;
  for (int j = threadIdx.x; j < ROWS / 2; j += blockDim.x) sw[j] = KC.sr[pi][j << (RMAX - R)];
  for (int j = threadIdx.x; j < (CC << KL); j += blockDim.x) {
    int col = j >> KL, i = j & ((1 << KL) - 1);
    U[j] = twist(pi, ((uint32_t)(base0 + col) * (uint32_t)i) << (R - KL + s2), p, q);
  }
  __syncthreads();
  auto ldg = [&](int t, int col, int) -> uint32_t { long gi = origin + col + ((long)t << hl); return FIRST ? load_in(a, na, a2, na2, fold, gi, pi) : b[gi]; };
  auto lds = [&](int t, int col, int) -> uint32_t { return sh[t * SR + col]; };
  auto sts = [&](int t, int col, int, uint32_t v) { sh[t * SR + col] = v; };
  uint32_t A = 0;
  auto stg = [&](int t, int col, int i, uint32_t v) {
    if (i == 0) A = twist(pi, ((uint32_t)(base0 + col) * (__brev((unsigned)t) >> (32 - R))) << s2, p, q);
    v = mmul(v, mmul(A, U[(col << KL) + (__brev((unsigned)i) >> (32 - KL))], p, q), p, q);
    b[origin + col + ((long)t << hl)] = v;
  };
  constexpr int K0 = Rounds<R>::K0, K1 = Rounds<R>::K1, K2 = Rounds<R>::K2;
  tround<R, CC, K0, 0, true, true, false>(sw, sw, p, q, ldg, NOMID, sts); __syncthreads();
  if constexpr (Rounds<R>::n == 3) { tround<R, CC, K1, K0, true, true, false>(sw, sw, p, q, lds, NOMID, sts); __syncthreads();
                                     tround<R, CC, K2, K0 + K1, true, true, false>(sw, sw, p, q, lds, NOMID, stg); }
  else tround<R, CC, K1, K0, true, true, false>(sw, sw, p, q, lds, NOMID, stg);
}
// inverse of k_fwd: inverse twist on load, DIT rounds in reverse order
template <int R>
__global__ void __launch_bounds__(NTT_NT) k_inv(int n, int s0, uint32_t* __restrict__ buf) {
  constexpr int ROWS = 1 << R, CC = Tile<R>::CC, SR = CC + 1, KL = Tile<R>::KL;
  __shared__ uint32_t sh[ROWS * SR]; __shared__ uint32_t sw[ROWS / 2]; __shared__ uint32_t U[CC << KL];
  const int pi = blockIdx.y; const uint32_t p = KC.p[pi], q = KC.pinv[pi];
  uint32_t* b = buf + ((long)pi << n);
  const int hl = n - s0 - R, s2 = s0 + LGMAX - n; const long col0 = (long)blockIdx.x * CC; const long base0 = col0 & ((1L << hl) - 1);
  const long origin = ((col0 >> hl) << (n - s0)) + base0;
  constexpr uint32_t MASK = (1u << LGMAX) - 1;
  for (int j = threadIdx.x; j < ROWS / 2; j += blockDim.x) sw[j] = KC.sri[pi][j << (RMAX - R)];
  for (int j = threadIdx.x; j < (CC << KL); j += blockDim.x) {
    int col = j >> KL, i = j & ((1 << KL) - 1);
    U[j] = twist(pi, (0u - (((uint32_t)(base0 + col) * (uint32_t)i) << (R - KL + s2))) & MASK, p, q);
  }
  __syncthreads();
  uint32_t A = 0;
  auto ldg = [&](int t, int col, int i) -> uint32_t {
    if (i == 0) A = twist(pi, (0u - (((uint32_t)(base0 + col) * (__brev((unsigned)t) >> (32 - R))) << s2)) & MASK, p, q);
    uint32_t v = b[origin + col + ((long)t << hl)];
    return mmul(v, mmul(A, U[(col << KL) + (__brev((unsigned)i) >> (32 - KL))], p, q), p, q);
  };
  auto lds = [&](int t, int col, int) -> uint32_t { return sh[t * SR + col]; };
  auto sts = [&](int t, int col, int, uint32_t v) { sh[t * SR + col] = v; };
  auto stg = [&](int t, int col, int, uint32_t v) { b[origin + col + ((long)t << hl)] = v; };
  constexpr int K0 = Rounds<R>::K0, K1 = Rounds<R>::K1, K2 = Rounds<R>::K2;
  if constexpr (Rounds<R>::n == 3) { tround<R, CC, K2, K0 + K1, true, false, true>(sw, sw, p, q, ldg, NOMID, sts); __syncthreads();
                                     tround<R, CC, K1, K0, true, false, true>(sw, sw, p, q, lds, NOMID, sts); __syncthreads(); }
  else { tround<R, CC, K1, K0, true, false, true>(sw, sw, p, q, ldg, NOMID, sts); __syncthreads(); }
  tround<R, CC, K0, 0, true, false, true>(sw, sw, p, q, lds, NOMID, stg);
}
// last forward pass (G contiguous groups of 2^R). MODE 0: store prescaled (cached operand);
// MODE 1: pointwise product with the cached transform inside the last round, then the first inverse pass.
template <int R, int MODE>
__global__ void __launch_bounds__(NTT_NT) k_mid(int n, uint32_t* __restrict__ buf, const uint32_t* __restrict__ cached, U5 scale) {
  constexpr int ROWS = 1 << R, G = Tile<R>::G, SR = G + 1;
  __shared__ uint32_t sh[ROWS * SR]; __shared__ uint32_t sw[ROWS / 2]; __shared__ uint32_t swi[MODE ? ROWS / 2 : 1];
  const int pi = blockIdx.y; const uint32_t p = KC.p[pi], q = KC.pinv[pi];
  uint32_t* b = buf + ((long)pi << n);
  const uint32_t* cb = cached + ((long)pi << n);
  const long origin = (long)blockIdx.x * (G * ROWS);
  for (int j = threadIdx.x; j < ROWS / 2; j += blockDim.x) { sw[j] = KC.sr[pi][j << (RMAX - R)]; if (MODE) swi[j] = KC.sri[pi][j << (RMAX - R)]; }
  __syncthreads();
  const uint32_t sc = scale.v[pi];
  auto ldg = [&](int t, int col, int) -> uint32_t { return b[origin + ((long)col << R) + t]; };
  auto lds = [&](int t, int col, int) -> uint32_t { return sh[t * SR + col]; };
  auto sts = [&](int t, int col, int, uint32_t v) { sh[t * SR + col] = v; };
  auto stg = [&](int t, int col, int, uint32_t v) { b[origin + ((long)col << R) + t] = v; };
  auto stgs = [&](int t, int col, int, uint32_t v) { b[origin + ((long)col << R) + t] = mmul(v, sc, p, q); };
  auto pm = [&](int t, int col, int, uint32_t v) { return mmul(v, __ldg(cb + origin + ((long)col << R) + t), p, q); };
  constexpr int K0 = Rounds<R>::K0, K1 = Rounds<R>::K1, K2 = Rounds<R>::K2;
  if constexpr (MODE == 0) {
    tround<R, G, K0, 0, false, true, false>(sw, swi, p, q, ldg, NOMID, sts); __syncthreads();
    if constexpr (Rounds<R>::n == 3) { tround<R, G, K1, K0, false, true, false>(sw, swi, p, q, lds, NOMID, sts); __syncthreads();
                                       tround<R, G, K2, K0 + K1, false, true, false>(sw, swi, p, q, lds, NOMID, stgs); }
    else tround<R, G, K1, K0, false, true, false>(sw, swi, p, q, lds, NOMID, stgs);
  } else {
    tround<R, G, K0, 0, false, true, false>(sw, swi, p, q, ldg, NOMID, sts); __syncthreads();
    if constexpr (Rounds<R>::n == 3) { tround<R, G, K1, K0, false, true, false>(sw, swi, p, q, lds, NOMID, sts); __syncthreads();
                                       tround<R, G, K2, K0 + K1, false, true, true>(sw, swi, p, q, lds, pm, sts); __syncthreads();
                                       tround<R, G, K1, K0, false, false, true>(sw, swi, p, q, lds, NOMID, sts); __syncthreads(); }
    else { tround<R, G, K1, K0, false, true, true>(sw, swi, p, q, lds, pm, sts); __syncthreads(); }
    tround<R, G, K0, 0, false, false, true>(sw, swi, p, q, lds, NOMID, stg);
  }
}

// CRT of coefficient i (5 residues) -> 160-bit value (w0, w1 64-bit words, w2 top 32 bits)
__device__ __forceinline__ void crt(const uint32_t* __restrict__ buf, int n, long i, uint64_t& w0, uint64_t& w1, uint32_t& w2) {
  uint32_t x[NP]; x[0] = buf[i];
#pragma unroll
  for (int k = 1; k < NP; k++) {
    const uint32_t pk = KC.p[k], qk = KC.pinv[k];
    uint32_t s = x[0];
#pragma unroll
    for (int j = 1; j < k; j++) s = addm(s, mmul(x[j], KC.gm[k][j], pk, qk), pk);
    x[k] = mmul(subm(buf[((long)k << n) + i], s, pk), KC.ginv[k], pk, qk);
  }
  uint32_t v[5] = {x[4], 0, 0, 0, 0};
#pragma unroll
  for (int k = 3; k >= 0; k--) {
    uint64_t cy = x[k];
#pragma unroll
    for (int w = 0; w < 4 - k; w++) { uint64_t t = (uint64_t)v[w] * KC.p[k] + cy; v[w] = (uint32_t)t; cy = t >> 32; }
    v[4 - k] = (uint32_t)cy;
  }
  w0 = v[0] | ((uint64_t)v[1] << 32); w1 = v[2] | ((uint64_t)v[3] << 32); w2 = v[4];
}
// limbs j < nout: out_j = w0(c_j) + w1(c_{j-1}) + w2(c_{j-2}) (indices mod 2^n if CYC), carry -> car[j]
template <bool CYC>
__global__ void __launch_bounds__(TPB) k_crt(const uint32_t* __restrict__ buf, int n, long nout, uint64_t* __restrict__ out, uint32_t* __restrict__ car) {
  __shared__ uint64_t s1[TPB + 2]; __shared__ uint32_t s2[TPB + 2];
  const long N = 1L << n, j0 = (long)blockIdx.x * TPB, j = j0 + threadIdx.x;
  uint64_t w0 = 0, w1 = 0; uint32_t w2 = 0;
  if (j < nout) crt(buf, n, j, w0, w1, w2);
  s1[threadIdx.x + 2] = w1; s2[threadIdx.x + 2] = w2;
  if (threadIdx.x < 2) {
    long jj = j0 - 2 + threadIdx.x; uint64_t a0 = 0, a1 = 0; uint32_t a2 = 0;
    if (CYC) crt(buf, n, (jj + N) & (N - 1), a0, a1, a2); else if (jj >= 0) crt(buf, n, jj, a0, a1, a2);
    s1[threadIdx.x] = a1; s2[threadIdx.x] = a2;
  }
  __syncthreads();
  if (j >= nout) return;
  unsigned __int128 v = (unsigned __int128)w0 + s1[threadIdx.x + 1] + s2[threadIdx.x];
  out[j] = (uint64_t)v; car[j] = (uint32_t)(uint64_t)(v >> 64);
}
// linear product accumulated into a number kept with carry counters (tfmerge): W_j += (CRT limb j), every carry
// out of limb j is counted in WC[j] (at most 3 per product); resolve later with Resolver::run(W, WC, ...)
__global__ void __launch_bounds__(TPB) k_crt_acc(const uint32_t* __restrict__ buf, int n, long nout, uint64_t* __restrict__ W, uint32_t* __restrict__ WC) {
  __shared__ uint64_t s1[TPB + 2]; __shared__ uint32_t s2[TPB + 2];
  const long j0 = (long)blockIdx.x * TPB, j = j0 + threadIdx.x;
  uint64_t w0 = 0, w1 = 0; uint32_t w2 = 0;
  if (j < nout) crt(buf, n, j, w0, w1, w2);
  s1[threadIdx.x + 2] = w1; s2[threadIdx.x + 2] = w2;
  if (threadIdx.x < 2) {
    long jj = j0 - 2 + threadIdx.x; uint64_t a0 = 0, a1 = 0; uint32_t a2 = 0;
    if (jj >= 0) crt(buf, n, jj, a0, a1, a2);
    s1[threadIdx.x] = a1; s2[threadIdx.x] = a2;
  }
  __syncthreads();
  if (j >= nout) return;
  unsigned __int128 v = (unsigned __int128)w0 + s1[threadIdx.x + 1] + s2[threadIdx.x];
  uint64_t a = W[j], r = a + (uint64_t)v; W[j] = r; WC[j] += (uint32_t)(uint64_t)(v >> 64) + (r < a);
}

static uint32_t hpow(uint64_t b, uint64_t e, uint32_t p) { uint64_t r = 1; b %= p; while (e) { if (e & 1) r = r * b % p; b = b * b % p; e >>= 1; } return (uint32_t)r; }
static uint32_t mont(uint64_t x, uint32_t p) { return (uint32_t)(((x % p) << 32) % p); }

struct Engine {
  Cst h; uint32_t* dtab = nullptr; uint32_t* F = nullptr; uint32_t* car = nullptr; int nF = 0; Resolver res;
  static size_t tbytes(int n) { return (size_t)NP * 4 << n; }
  static void passes(int n, std::vector<int>& r) {
    int P = (n + RMAX - 1) / RMAX; r.assign(P, n / P); for (int i = 0; i < n % P; i++) r[i]++;
  }
  // nF: largest transform log2 length that will be used (work buffer size)
  void init(int nFmax) {
    nF = nFmax;
    if (nF < NMIN || nF > LGMAX) { fprintf(stderr, "NTT length 2^%d out of range %d..%d\n", nF, NMIN, LGMAX); exit(1); }
    const int NTL = 1 << TLB, NTH = 1 << (LGMAX - TLB), NSR = 1 << (RMAX - 1);
    std::vector<uint32_t> tab((size_t)NP * (NTL + NTH + 2 * NSR));
    CK(cudaMalloc(&dtab, 4 * tab.size()));
    for (int i = 0; i < NP; i++) {
      uint32_t p = PR[i]; uint32_t x = p; for (int it = 0; it < 5; it++) x *= 2 - p * x;
      h.p[i] = p; h.pinv[i] = x; uint64_t r1 = (1ull << 32) % p; h.r2[i] = (uint32_t)(r1 * r1 % p);
      uint32_t w = 0;
      for (uint32_t g = 2;; g++) { w = hpow(g, (p - 1) >> LGMAX, p); if (hpow(w, 1u << (LGMAX - 1), p) == p - 1) break; }
      uint32_t wi = hpow(w, p - 2, p);
      uint32_t* tl = tab.data() + (size_t)i * (NTL + NTH + 2 * NSR); uint32_t* th = tl + NTL; uint32_t* sr = th + NTH; uint32_t* sri = sr + NSR;
      uint64_t c = 1; for (int e = 0; e < NTL; e++) { tl[e] = mont(c, p); c = c * w % p; }
      uint64_t wb = hpow(w, NTL, p); c = 1; for (int e = 0; e < NTH; e++) { th[e] = mont(c, p); c = c * wb % p; }
      uint64_t ws = hpow(w, 1u << (LGMAX - RMAX), p), wsi = hpow(wi, 1u << (LGMAX - RMAX), p);
      c = 1; for (int e = 0; e < NSR; e++) { sr[e] = mont(c, p); c = c * ws % p; }
      c = 1; for (int e = 0; e < NSR; e++) { sri[e] = mont(c, p); c = c * wsi % p; }
      size_t off = (size_t)i * (NTL + NTH + 2 * NSR);
      h.tl[i] = dtab + off; h.th[i] = dtab + off + NTL; h.sr[i] = dtab + off + NTL + NTH; h.sri[i] = dtab + off + NTL + NTH + NSR;
      // Garner: ginv[i] = (p0..p_{i-1})^-1 mod p_i ; gm[i][j] = p0..p_{j-1} mod p_i
      uint64_t pr = 1;
      for (int j = 0; j < i; j++) { h.gm[i][j] = mont(pr, p); pr = pr * PR[j] % p; }
      h.ginv[i] = i ? mont(hpow(pr, p - 2, p), p) : 0;
    }
    CK(cudaMemcpy(dtab, tab.data(), 4 * tab.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbol(KC, &h, sizeof(h)));
    CK(cudaMalloc(&F, tbytes(nF))); CK(cudaMalloc(&car, (size_t)4 << nF)); res.init(1L << nF);
  }
  void release() { cudaFree(dtab); cudaFree(F); cudaFree(car); res.release(); dtab = nullptr; F = nullptr; car = nullptr; nF = 0; }
  U5 scale(int n) const { // N^-1 * R^2 mod p (so that a stored value v becomes v * N^-1 * R)
    U5 s; for (int i = 0; i < NP; i++) { uint32_t p = PR[i]; uint64_t ninv = hpow(hpow(2, n, p), p - 2, p);
      uint64_t r1 = (1ull << 32) % p; s.v[i] = (uint32_t)(ninv * (r1 * r1 % p) % p); } return s;
  }
  void launch_fwd(int R, bool first, int n, int s0, const uint64_t* a, long na, const uint64_t* a2, long na2, long fold, uint32_t* buf, cudaStream_t st) {
    const int CC = (R >= 9) ? 16 : 32; dim3 g((unsigned)((1L << n) >> R) / CC, NP);
#define F_(RR) case RR: if (first) k_fwd<RR, true><<<g, NTT_NT, 0, st>>>(n, s0, a, na, a2, na2, fold, buf); else k_fwd<RR, false><<<g, NTT_NT, 0, st>>>(n, s0, a, na, a2, na2, fold, buf); break;
    switch (R) { F_(5) F_(6) F_(7) F_(8) F_(9) default: fprintf(stderr, "bad R\n"); exit(1); }
#undef F_
  }
  void launch_inv(int R, int n, int s0, uint32_t* buf, cudaStream_t st) {
    const int CC = (R >= 9) ? 16 : 32; dim3 g((unsigned)((1L << n) >> R) / CC, NP);
#define I_(RR) case RR: k_inv<RR><<<g, NTT_NT, 0, st>>>(n, s0, buf); break;
    switch (R) { I_(5) I_(6) I_(7) I_(8) I_(9) default: fprintf(stderr, "bad R\n"); exit(1); }
#undef I_
  }
  void launch_mid(int R, int mode, int n, uint32_t* buf, const uint32_t* cached, U5 sc, cudaStream_t st) {
    dim3 g((unsigned)((1L << n) >> 13), NP);
#define M_(RR) case RR: if (mode) k_mid<RR, 1><<<g, NTT_NT, 0, st>>>(n, buf, cached, sc); else k_mid<RR, 0><<<g, NTT_NT, 0, st>>>(n, buf, cached, sc); break;
    switch (R) { M_(5) M_(6) M_(7) M_(8) M_(9) default: fprintf(stderr, "bad R\n"); exit(1); }
#undef M_
  }
  // forward transform of a (na limbs, folded mod beta^fold - 1 if fold < na) into dst, prescaled: cached operand
  void fwd(const uint64_t* a, long na, long fold, int n, uint32_t* dst, cudaStream_t st = 0, const uint64_t* a2 = nullptr, long na2 = 0) {
    std::vector<int> r; passes(n, r); int P = r.size(), s0 = 0;
    for (int i = 0; i < P - 1; i++) { launch_fwd(r[i], i == 0, n, s0, a, na, a2, na2, fold, dst, st); s0 += r[i]; }
    launch_mid(r[P - 1], 0, n, dst, nullptr, scale(n), st);
  }
  // out = a * b (b = cached transform of length 2^n): linear (nout limbs) or cyclic mod beta^(2^n) - 1 (nout = 2^n)
  // a2 (optional): second operand added digit-wise to a before the transform (a + a2 without carries)
  void mul(const uint64_t* a, long na, long fold, const uint32_t* cached, int n, uint64_t* out, long nout, bool cyc, cudaStream_t st = 0,
           const uint64_t* a2 = nullptr, long na2 = 0) {
    if (n > nF) { fprintf(stderr, "NTT work buffer too small\n"); exit(1); }
    std::vector<int> r; passes(n, r); int P = r.size(); std::vector<int> s0(P, 0);
    for (int i = 1; i < P; i++) s0[i] = s0[i - 1] + r[i - 1];
    for (int i = 0; i < P - 1; i++) launch_fwd(r[i], i == 0, n, s0[i], a, na, a2, na2, fold, F, st);
    launch_mid(r[P - 1], 1, n, F, cached, U5{}, st);
    for (int i = P - 2; i >= 0; i--) launch_inv(r[i], n, s0[i], F, st);
    if (cyc) k_crt<true><<<nblk(nout), TPB, 0, st>>>(F, n, nout, out, car);
    else k_crt<false><<<nblk(nout), TPB, 0, st>>>(F, n, nout, out, car);
    res.run(out, car, nout, cyc, st);
  }
  // W += a * b (linear, nout limbs) with carries counted in WC (see k_crt_acc); no carry resolution
  void mul_acc(const uint64_t* a, long na, long fold, const uint32_t* cached, int n, uint64_t* W, uint32_t* WC, long nout, cudaStream_t st = 0) {
    if (n > nF) { fprintf(stderr, "NTT work buffer too small\n"); exit(1); }
    std::vector<int> r; passes(n, r); int P = r.size(); std::vector<int> s0(P, 0);
    for (int i = 1; i < P; i++) s0[i] = s0[i - 1] + r[i - 1];
    for (int i = 0; i < P - 1; i++) launch_fwd(r[i], i == 0, n, s0[i], a, na, nullptr, 0, fold, F, st);
    launch_mid(r[P - 1], 1, n, F, cached, U5{}, st);
    for (int i = P - 2; i >= 0; i--) launch_inv(r[i], n, s0[i], F, st);
    k_crt_acc<<<nblk(nout), TPB, 0, st>>>(F, n, nout, W, WC);
  }
};
} // namespace ntt
} // namespace bigntt
