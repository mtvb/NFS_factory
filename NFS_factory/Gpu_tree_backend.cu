//The tree computations on the GPU (TREE_BACKEND_GPU, in the GPU build only). Each depth of the product and remainder trees is
//done with batched kernels for all its nodes: the NTT products of int_ntt with one plan per depth (tree_level_plan), or schoolbook
//products for small nodes, exactly as Ntt_tree_backend does on the CPU, so that every node gets the same number. The forward
//transforms of the nodes from the product tree are kept on the GPU for the middle products of the remainder tree.
//The root of the remainder tree is computed on the GPU too (Gpu_root), with the same numbers as Cpu_tree_backend::Scaled_root,
//and the cofactors of the leaves, one thread per leaf (Gpu_ntt::Leaf_cofactors), of which only the cofactors are copied back.
//Leaves of more than 8 limbs are done on the CPU, by the code of Cpu_tree_backend, from the fractions of their parents.

#include "Tree_backend.h"
#include "ntt_gpu.h"
#include "bigntt.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "Parallel.h"
#include <stdio.h>
#include <stdlib.h>
#include <utility>
#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <map>
#include <deque>
#include <thread>
#include <memory>
#include <chrono>

static void gpu_start();

//Products on the GPU one at a time, with copies to and from the GPU, as the Tree_products of the code of Cpu_tree_backend that
//the GPU tree uses (the GPU tree computes its root with Gpu_root instead). Small products are left to MPIR.
class Gpu_tree_products : public Tree_products
{
public:
	Gpu_tree_products()
	{
		in_limbs = 0;
		out_limbs = 0;
		transform_words = 0;
		limbs[0] = limbs[1] = NULL;
		sizes = NULL;
		X = Y = NULL;
		CUDA_CHECK(cudaMalloc(&sizes, 4 * sizeof(uint32_t)));
	}

	~Gpu_tree_products()
	{
		cudaFree(limbs[0]);
		cudaFree(limbs[1]);
		cudaFree(sizes);
		cudaFree(X);
		cudaFree(Y);
	}

	void Multiply(mpz_ptr result, mpz_srcptr a, mpz_srcptr b)
	{
		mp_size_t a_limbs = abs(a->_mp_size), b_limbs = abs(b->_mp_size);
		Ntt_plan plan;
		if (a_limbs + b_limbs < 512 || a_limbs < 2 || b_limbs < 2 || !ntt_plan_product(plan, mpz_sizeinbase(a, 2), mpz_sizeinbase(b, 2)))
		{
			mpz_mul(result, a, b);
			return;
		}
		const bool negative = (a->_mp_size < 0) != (b->_mp_size < 0);
		Product(result, a, b, plan, false);
		if (negative)
		{
			mpz_neg(result, result);
		}
	}

	mp_bitcnt_t Product_mod(mpz_ptr result, mpz_srcptr y, mpz_srcptr x, mp_bitcnt_t min_L)
	{
		Ntt_plan plan;
		if (!ntt_plan_cyclic(plan, min_L, mpz_sizeinbase(y, 2), mpz_sizeinbase(x, 2)))
		{
			return cpu.Product_mod(result, y, x, min_L);
		}
		if (mpz_sgn(y) == 0 || mpz_sgn(x) == 0)
		{
			mpz_set_ui(result, 0);
			return plan.L();
		}
		Product(result, y, x, plan, true);
		return plan.L();
	}

	void Middle_product_pair(mpz_ptr result0, mpz_ptr result1, mpz_srcptr y, mpz_srcptr x0, mpz_srcptr x1, mp_bitcnt_t shift0, mp_bitcnt_t shift1, mp_bitcnt_t precision)
	{
		cpu.Middle_product_pair(result0, result1, y, x0, x1, shift0, shift1, precision); //Not used by the GPU tree.
	}

	Gpu_ntt gpu;

private:
	//result = a * b, exactly or modulo 2^L - 1, with the plan.
	void Product(mpz_ptr result, mpz_srcptr a, mpz_srcptr b, const Ntt_plan& plan, bool cyclic)
	{
		size_t a_limbs = mpz_size(a), b_limbs = mpz_size(b);
		size_t stride = (a_limbs > b_limbs) ? a_limbs : b_limbs;
		size_t out_stride = Gpu_ntt::Combine_limbs(plan);
		Reserve(2 * stride, out_stride, (size_t)plan.primes * 2 * plan.Length());
		CUDA_CHECK(cudaMemcpy(limbs[0], a->_mp_d, a_limbs * sizeof(uint64_t), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMemcpy(limbs[0] + stride, b->_mp_d, b_limbs * sizeof(uint64_t), cudaMemcpyHostToDevice));
		uint32_t size[2] = { (uint32_t)a_limbs, (uint32_t)b_limbs };
		CUDA_CHECK(cudaMemcpy(sizes, size, sizeof(size), cudaMemcpyHostToDevice));
		Gpu_level in = { limbs[0], stride, sizes, 2 };
		Gpu_level out = { limbs[1], out_stride, sizes + 2, 1 };
		gpu.Forward(plan, in, X, 0);
		gpu.Combine_products(plan, PRODUCTS_ADJACENT, NULL, X, Y, 1, cyclic, out, 0);
		uint32_t n;
		CUDA_CHECK(cudaMemcpy(&n, sizes + 2, sizeof(uint32_t), cudaMemcpyDeviceToHost));
		if (result->_mp_alloc < (int)n)
		{
			mpz_realloc2(result, n * GMP_LIMB_BITS);
		}
		CUDA_CHECK(cudaMemcpy(result->_mp_d, limbs[1], n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
		result->_mp_size = (int)n;
	}

	void Reserve(size_t in, size_t out, size_t words)
	{
		if (in > in_limbs)
		{
			cudaFree(limbs[0]);
			CUDA_CHECK(cudaMalloc(&limbs[0], in * sizeof(uint64_t)));
			in_limbs = in;
		}
		if (out > out_limbs)
		{
			cudaFree(limbs[1]);
			CUDA_CHECK(cudaMalloc(&limbs[1], out * sizeof(uint64_t)));
			out_limbs = out;
		}
		if (words > transform_words)
		{
			cudaFree(X);
			cudaFree(Y);
			CUDA_CHECK(cudaMalloc(&X, words * sizeof(uint32_t)));
			CUDA_CHECK(cudaMalloc(&Y, words / 2 * sizeof(uint32_t)));
			transform_words = words;
		}
	}

	Ntt_product cpu; //for products beyond the longest transform
	uint64_t* limbs[2];
	uint32_t* sizes;
	uint32_t *X, *Y;
	size_t in_limbs, out_limbs, transform_words;
};

//Device memory that grows as needed and is kept.
//With some room to spare, since the sizes vary a little from batch to batch, and cudaFree waits for the whole GPU.
template <class T> static void reserve(T*& p, size_t& capacity, size_t count)
{
	if (count > capacity)
	{
		cudaFree(p);
		capacity = count + count / 8;
		CUDA_CHECK(cudaMalloc(&p, capacity * sizeof(T)));
	}
}

//Page-locked host memory for the large copies to and from the GPU, which then run at full speed. It grows as needed and is kept;
//resize does not keep the contents.
template <class T> class Pinned
{
public:
	Pinned() : p(NULL), capacity(0), count(0) {}
	~Pinned() { cudaFreeHost(p); }
	Pinned(const Pinned&) = delete;
	Pinned& operator=(const Pinned&) = delete;
	void resize(size_t n)
	{
		if (n > capacity)
		{
			cudaFreeHost(p);
			capacity = n + n / 8;
			CUDA_CHECK(cudaMallocHost(&p, capacity * sizeof(T)));
		}
		count = n;
	}
	T* data() { return p; }
	size_t size() const { return count; }
	T& operator[](size_t i) { return p[i]; }

private:
	T* p;
	size_t capacity, count;
};

//A number on the GPU: n limbs, an upper bound of its size, with zeros above the value. The memory grows as needed, and its
//contents are lost when it grows.
struct Gpu_number
{
	uint64_t* d;
	size_t n, capacity;

	Gpu_number() : d(NULL), n(0), capacity(0) {}
	~Gpu_number() { cudaFree(d); }
	Gpu_number(const Gpu_number&) = delete;
	Gpu_number& operator=(const Gpu_number&) = delete;

	void Resize(size_t limbs)
	{
		reserve(d, capacity, (limbs > 0) ? limbs : 1);
		n = limbs;
	}

	void Swap(Gpu_number& other)
	{
		std::swap(d, other.d);
		std::swap(n, other.n);
		std::swap(capacity, other.capacity);
	}
};

//The large products of the root step (Gpu_root) with the NTT engine of gputf (bigntt.cuh): lengths of 2^13 to 2^27 limbs, beyond
//the 2^24 coefficients of int_ntt (so that the root of a tree of more levels is not left to MPIR), and faster. One engine for the
//process, used by one Gpu_root at a time (lock): the trees of a run share it, as they share the GPU. Its buffers are for products of
//up to 2^nF limbs (Reserve); a larger product goes to int_ntt as before. The transform of a b with a key (Gpu_root::Multiply) is
//kept for the next product with the same key, length and prime product (ctx).
#define BIG_NTT_MIN_LOG 14 //products of fewer limbs than 2^BIG_NTT_MIN_LOG stay with int_ntt
#define BIG_ADD_MIN_LIMBS (1 << 16) //sums of at least this many limbs in Gpu_root resolve their carries with a scan (Gpu_root::Add)
//With the large NTT the chunked reduction of the prime product on the GPU is fast also for many parts (alim 2^32 - 1 with a tree of
//21 levels: about 31 parts), so only a root very much smaller than the prime product is divided on the CPU.
#define GPU_CHUNKED_REDUCTION_MAX_PARTS 1024
namespace
{
__global__ void k_not_all_ones(const uint64_t* __restrict__ a, size_t n, int* __restrict__ flag)
{
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		if (a[i] != ~0ULL)
		{
			*flag = 1;
		}
	}
}

struct Big_engine
{
	std::mutex lock;
	bigntt::ntt::Engine E;
	int nF = 0;
	uint32_t* T = nullptr; //the transform of b
	uint32_t* K = nullptr; //the kept transform
	long long key = -1;
	int key_n = 0;
	size_t key_nb = 0;
	const void* key_ctx = nullptr;
	int* flag = nullptr;

	//The buffer for the kept transform, of the size of the others (lock held).
	uint32_t* Kept()
	{
		if (K == nullptr)
		{
			CUDA_CHECK(cudaMalloc(&K, bigntt::ntt::Engine::tbytes(nF)));
		}
		return K;
	}

	//Buffers for products of up to 2^n limbs; call with lock held. Returns false if that is beyond the engine.
	bool Reserve(int n)
	{
		if (n < bigntt::ntt::NMIN)
		{
			n = bigntt::ntt::NMIN;
		}
		if (n > bigntt::ntt::LGMAX)
		{
			return false;
		}
		if (n <= nF)
		{
			return true;
		}
		if (nF > 0)
		{
			CUDA_CHECK(cudaDeviceSynchronize());
			E.release();
			cudaFree(T);
			cudaFree(K);
			K = nullptr;
		}
		E.init(n);
		CUDA_CHECK(cudaMalloc(&T, bigntt::ntt::Engine::tbytes(n)));
		K = nullptr; //allocated by the first product with a key (Kept)
		if (flag == nullptr)
		{
			CUDA_CHECK(cudaMalloc(&flag, sizeof(int)));
		}
		nF = n;
		key = -1;
		return true;
	}
};

Big_engine& big_engine()
{
	static Big_engine engine;
	return engine;
}

unsigned int grid_blocks(size_t n)
{
	const size_t blocks = (n + 255) / 256;
	return (unsigned int)((blocks < 65536) ? ((blocks > 0) ? blocks : 1) : 65536);
}

int big_log(size_t limbs)
{
	int n = bigntt::ntt::NMIN;
	while (((size_t)1 << n) < limbs)
	{
		n++;
	}
	return n;
}
}

//The prime product on the GPU, one copy for each prime product (by its address and size) for all Gpu_roots of the process: with
//alim 2^32 - 1 it has 5 Gbit (620 MB), once for each batch in progress before.
static const Gpu_number* shared_prime_product(mpz_srcptr p)
{
	static std::mutex lock;
	static std::map<std::pair<const void*, size_t>, std::unique_ptr<Gpu_number>> copies;
	std::lock_guard<std::mutex> guard(lock);
	std::unique_ptr<Gpu_number>& x = copies[std::make_pair((const void*)p, mpz_size(p))];
	if (!x)
	{
		x.reset(new Gpu_number);
		const size_t limbs = (mpz_size(p) > 0) ? mpz_size(p) : 1;
		x->Resize(limbs);
		CUDA_CHECK(cudaMemsetAsync(x->d, 0, limbs * sizeof(uint64_t), 0));
		CUDA_CHECK(cudaMemcpy(x->d, p->_mp_d, mpz_size(p) * sizeof(uint64_t), cudaMemcpyHostToDevice));
	}
	return x.get();
}

#define ROOT_MAX_DEPTH 40 //of the Newton iteration, which halves the length down to INVERSE_EXACT_LIMBS
#define ROOT_CACHE_ALIGN 18 //the grain in bits of the sizes for which the transform of the top of the prime product is kept
#define PRIME_PRODUCT_KEY (1LL << 62) //the key of the transform of the prime product itself, kept by Gpu_root::Multiply

//The root of the scaled remainder tree on the GPU: the steps of Cpu_tree_backend::Scaled_root, Barrett_reduce and
//Tree_products::Inverse on numbers in device memory, with the same numbers in every step, so that the result is the same.
//Only the sizes of numbers are copied to the CPU, to choose the plans, and the top INVERSE_EXACT_LIMBS limbs of the root for
//the start of the Newton iteration.
class Gpu_root
{
public:
	Gpu_root(Gpu_ntt* gpu);
	~Gpu_root();

	//fraction = floor((P mod X) 2^precision / X), or one less, from X on the GPU (x_limbs limbs without leading zeros, bits
	//bits) and the prime product P.
	void Compute(Gpu_number& fraction, const uint64_t* X, size_t x_limbs, mp_bitcnt_t bits, mp_bitcnt_t precision, mpz_srcptr prime_product);
	//The stream of all its work (default 0: the thread's default stream).
	void Set_stream(cudaStream_t s) { stream = s; }

private:
	friend class Gpu_super;
	cudaStream_t stream = 0;
	void Newton_inverse(int depth, const uint64_t* a, size_t n);
	const uint64_t* Floor_shift(Gpu_number& x, size_t limbs, bool negative, size_t& out_limbs);
	void Barrett_reduce(Gpu_number& r, const uint64_t* a, size_t a_limbs, mp_bitcnt_t a_bits, const uint64_t* x, size_t x_limbs, mp_bitcnt_t e, mp_bitcnt_t bits,
		bool constant_a = false);
	void Mod_2expm1(Gpu_number& result, const uint64_t* a, size_t a_limbs, mp_bitcnt_t L);
	void Multiply(Gpu_number& out, const uint64_t* a, size_t a_limbs, const uint64_t* b, size_t b_limbs, long long b_key = -1);
	mp_bitcnt_t Product_mod(Gpu_number& out, const uint64_t* y, size_t y_limbs, const uint64_t* x, size_t x_limbs, mp_bitcnt_t min_L);
	void Multiply_kept(Gpu_number& out, const uint64_t* a, size_t a_limbs, const uint64_t* x, size_t x_limbs);
	bool Big_multiply(Gpu_number& out, const uint64_t* a, size_t na, const uint64_t* b, size_t nb, long long key);
	//Gpu_ntt::Add, with the carries of a large sum (BIG_ADD_MIN_LIMBS limbs or more) resolved by a scan (bigntt's Resolver) instead of
	//k_carry, which is slow on numbers of millions of limbs (the root of a tree over roots).
	void Add(uint64_t* out, size_t n, const uint64_t* a, size_t a_limbs, const uint64_t* b, size_t b_limbs, size_t b_offset, uint64_t b_value, bool subtract,
		uint32_t* carry, cudaStream_t stream);
	uint64_t* add_sum = NULL;
	uint32_t* add_car = NULL;
	size_t add_capacity = 0;
	bigntt::Resolver add_resolver;
	bool Big_product_mod(Gpu_number& out, const uint64_t* y, size_t ny, const uint64_t* x, size_t nx, int n);
	bool y_transform_kept = false; //Y holds the transform of the x of the last Product_mod, with kept_plan
	Ntt_plan kept_plan;
	bool Transform_pair(const Ntt_plan& plan, const uint64_t* a, const uint64_t* b);
	void Sizes(const uint64_t* a, size_t a_limbs, const uint64_t* b, size_t b_limbs);
	mp_bitcnt_t Bits(const uint64_t* a, size_t limbs);
	uint32_t Carry();
	void Zero(Gpu_number& x, size_t limbs);
	void To_mpz(mpz_ptr result, const uint64_t* a, size_t limbs);
	void From_mpz(Gpu_number& x, mpz_srcptr a, size_t min_limbs);

	Gpu_ntt* gpu;
	uint32_t* words; //on the GPU: sizes of the operands of a product (limbs, bits) at 0 to 3, of the result at 4, and a carry at 6.
	uint32_t host_words[8];
	uint32_t *X, *Y;
	size_t transform_words;
	//The transform of the b of the last Multiply with a b_key, which the next one with the same key and plan reuses.
	uint32_t* cached;
	size_t cached_words;
	long long cached_key;
	Ntt_plan cached_plan;
	Gpu_number level[ROOT_MAX_DEPTH]; //the inverses of the Newton iteration, of the whole root at 0
	Gpu_number shifted, d, magnitude, product, remainder, part, quotient, temp, temp2, truncated;
	const Gpu_number* pp = NULL; //the prime product on the GPU (shared_prime_product)
	mpz_srcptr prime_product_host; //of prime_product_gpu
	size_t prime_product_limbs;
	std::vector<mp_limb_t> host_a, host_v;
	mpz_class host_x, host_y, host_z;
};

Gpu_root::Gpu_root(Gpu_ntt* gpu)
{
	this->gpu = gpu;
	CUDA_CHECK(cudaMalloc(&words, 8 * sizeof(uint32_t)));
	X = Y = NULL;
	transform_words = 0;
	cached = NULL;
	cached_words = 0;
	cached_key = -1;
	prime_product_host = NULL;
	prime_product_limbs = 0;
}

Gpu_root::~Gpu_root()
{
	cudaFree(add_sum);
	cudaFree(add_car);
	add_resolver.release();
	cudaFree(words);
	cudaFree(cached);
	cudaFree(X);
	cudaFree(Y);
}

void Gpu_root::Zero(Gpu_number& x, size_t limbs)
{
	x.Resize(limbs);
	CUDA_CHECK(cudaMemsetAsync(x.d, 0, x.n * sizeof(uint64_t), stream));
}

void Gpu_root::To_mpz(mpz_ptr result, const uint64_t* a, size_t limbs)
{
	if (result->_mp_alloc < (int)limbs + 1)
	{
		mpz_realloc2(result, (limbs + 1) * GMP_LIMB_BITS);
	}
	CUDA_CHECK(cudaMemcpyAsync(result->_mp_d, a, limbs * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
	while (limbs > 0 && result->_mp_d[limbs - 1] == 0)
	{
		limbs--;
	}
	result->_mp_size = (int)limbs;
}

void Gpu_root::From_mpz(Gpu_number& x, mpz_srcptr a, size_t min_limbs)
{
	const size_t limbs = mpz_size(a);
	Zero(x, (limbs > min_limbs) ? limbs : min_limbs);
	CUDA_CHECK(cudaMemcpyAsync(x.d, a->_mp_d, limbs * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
}

//The sizes of a and b: limbs and bits at words 0 and 1, and 2 and 3, also in host_words.
void Gpu_root::Sizes(const uint64_t* a, size_t a_limbs, const uint64_t* b, size_t b_limbs)
{
	gpu->Size(a, a_limbs, words, words + 1, stream);
	gpu->Size(b, b_limbs, words + 2, words + 3, stream);
	CUDA_CHECK(cudaMemcpyAsync(host_words, words, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
}

mp_bitcnt_t Gpu_root::Bits(const uint64_t* a, size_t limbs)
{
	gpu->Size(a, limbs, words, words + 1, stream);
	CUDA_CHECK(cudaMemcpyAsync(host_words, words, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
	return host_words[1];
}

uint32_t Gpu_root::Carry()
{
	CUDA_CHECK(cudaMemcpyAsync(host_words + 6, words + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
	return host_words[6];
}

//The pointwise product of the transforms of a and b in X, whose sizes Sizes has set.
bool Gpu_root::Transform_pair(const Ntt_plan& plan, const uint64_t* a, const uint64_t* b)
{
	const size_t words_needed = (size_t)plan.primes * plan.Length();
	if (words_needed > transform_words)
	{
		cudaFree(X);
		cudaFree(Y);
		transform_words = words_needed + words_needed / 8;
		CUDA_CHECK(cudaMalloc(&X, transform_words * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&Y, transform_words * sizeof(uint32_t)));
	}
	Gpu_level la = { const_cast<uint64_t*>(a), host_words[0], words, 1 };
	Gpu_level lb = { const_cast<uint64_t*>(b), host_words[2], words + 2, 1 };
	gpu->Forward(plan, la, X, stream);
	gpu->Forward(plan, lb, Y, stream);
	return true;
}

//out = a * b. out must not be a or b. With b_key (0 or more), b is the same number whenever the key is, and its transform is
//kept for the next product with the key and the same plan.
void Gpu_root::Multiply(Gpu_number& out, const uint64_t* a, size_t a_limbs, const uint64_t* b, size_t b_limbs, long long b_key)
{
	Sizes(a, a_limbs, b, b_limbs);
	Ntt_plan plan;
	if (host_words[0] == 0 || host_words[2] == 0)
	{
		Zero(out, a_limbs + b_limbs);
		return;
	}
	if (Big_multiply(out, a, host_words[0], b, host_words[2], b_key))
	{
		return;
	}
	if (!ntt_plan_product(plan, host_words[1], host_words[3]))
	{
		//Beyond the longest transform.
		To_mpz(host_x.get_mpz_t(), a, host_words[0]);
		To_mpz(host_y.get_mpz_t(), b, host_words[2]);
		mpz_mul(host_z.get_mpz_t(), host_x.get_mpz_t(), host_y.get_mpz_t());
		From_mpz(out, host_z.get_mpz_t(), a_limbs + b_limbs);
		return;
	}
	if (b_key >= 0)
	{
		//A plan for sizes rounded up, so that it is the same for products of about the same size, and b's transform can be kept.
		const mp_bitcnt_t grain = (mp_bitcnt_t)1 << ROOT_CACHE_ALIGN;
		Ntt_plan rounded;
		if (ntt_plan_product(rounded, (host_words[1] + grain - 1) / grain * grain, (host_words[3] + grain - 1) / grain * grain))
		{
			plan = rounded;
		}
	}
	out.Resize(Gpu_ntt::Combine_limbs(plan));
	Gpu_level o = { out.d, out.n, words + 4, 1 };
	if (b_key >= 0)
	{
		const bool same = (b_key == cached_key && plan.primes == cached_plan.primes && plan.log_length == cached_plan.log_length &&
			plan.coefficient_bits == cached_plan.coefficient_bits);
		const size_t words_needed = (size_t)plan.primes * plan.Length();
		if (!same)
		{
			if (words_needed > cached_words)
			{
				cudaFree(cached);
				cached_words = words_needed + words_needed / 8;
				CUDA_CHECK(cudaMalloc(&cached, cached_words * sizeof(uint32_t)));
			}
			Gpu_level lb = { const_cast<uint64_t*>(b), host_words[2], words + 2, 1 };
			gpu->Forward(plan, lb, cached, stream);
			cached_key = b_key;
			cached_plan = plan;
		}
		if (words_needed > transform_words)
		{
			cudaFree(X);
			cudaFree(Y);
			transform_words = words_needed + words_needed / 8;
			CUDA_CHECK(cudaMalloc(&X, transform_words * sizeof(uint32_t)));
			CUDA_CHECK(cudaMalloc(&Y, transform_words * sizeof(uint32_t)));
		}
		Gpu_level la = { const_cast<uint64_t*>(a), host_words[0], words, 1 };
		gpu->Forward(plan, la, X, stream);
		gpu->Combine_products(plan, PRODUCTS_PLAIN, X, cached, X, 1, false, o, stream);
		return;
	}
	Transform_pair(plan, a, b);
	gpu->Combine_products(plan, PRODUCTS_PLAIN, X, Y, X, 1, false, o, stream);
}

//out = y * x modulo 2^L - 1, from 0 to 2^L - 2, with the plan of Gpu_tree_products::Product_mod. Returns L. out must not be x or y.
mp_bitcnt_t Gpu_root::Product_mod(Gpu_number& out, const uint64_t* y, size_t y_limbs, const uint64_t* x, size_t x_limbs, mp_bitcnt_t min_L)
{
	Sizes(y, y_limbs, x, x_limbs);
	Ntt_plan plan;
	y_transform_kept = false;
	{
		//With the large NTT: L = 64 2^n, the smallest such at least min_L and the sizes of x and y.
		mp_bitcnt_t need = min_L;
		need = (host_words[1] > need) ? host_words[1] : need;
		need = (host_words[3] > need) ? host_words[3] : need;
		const int n = big_log((size_t)((need + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS));
		if (n >= BIG_NTT_MIN_LOG)
		{
			if (host_words[0] == 0 || host_words[2] == 0)
			{
				Zero(out, ((size_t)1 << n) + 2);
				return (mp_bitcnt_t)GMP_LIMB_BITS << n;
			}
			if (Big_product_mod(out, y, host_words[0], x, host_words[2], n))
			{
				return (mp_bitcnt_t)GMP_LIMB_BITS << n;
			}
		}
	}
	if (!ntt_plan_cyclic(plan, min_L, host_words[1], host_words[3]))
	{
		To_mpz(host_x.get_mpz_t(), y, host_words[0]);
		To_mpz(host_y.get_mpz_t(), x, host_words[2]);
		Ntt_product cpu;
		mp_bitcnt_t L = cpu.Product_mod(host_z.get_mpz_t(), host_x.get_mpz_t(), host_y.get_mpz_t(), min_L);
		From_mpz(out, host_z.get_mpz_t(), (size_t)(L / GMP_LIMB_BITS + 2));
		return L;
	}
	if (host_words[0] == 0 || host_words[2] == 0)
	{
		Zero(out, Gpu_ntt::Combine_limbs(plan));
		return plan.L();
	}
	Transform_pair(plan, y, x);
	out.Resize(Gpu_ntt::Combine_limbs(plan));
	Gpu_level o = { out.d, out.n, words + 4, 1 };
	gpu->Combine_products(plan, PRODUCTS_PLAIN, X, Y, X, 1, true, o, stream);
	//The transform of x stays in Y, for Multiply_kept.
	y_transform_kept = true;
	kept_plan = plan;
	return plan.L();
}

//out = a * x, for the x of the last Product_mod (given again, with its size), whose transform is used again if the plan of that
//product is also one for this product without wraparound. The product is exact either way, so it is the same number as Multiply's.
void Gpu_root::Multiply_kept(Gpu_number& out, const uint64_t* a, size_t a_limbs, const uint64_t* x, size_t x_limbs)
{
	if (y_transform_kept)
	{
		Sizes(a, a_limbs, x, x_limbs);
		if (host_words[0] != 0 && host_words[2] != 0 && ntt_plan_valid(kept_plan, host_words[1], host_words[3], false))
		{
			out.Resize(Gpu_ntt::Combine_limbs(kept_plan));
			Gpu_level o = { out.d, out.n, words + 4, 1 };
			Gpu_level la = { const_cast<uint64_t*>(a), host_words[0], words, 1 };
			gpu->Forward(kept_plan, la, X, stream);
			gpu->Combine_products(kept_plan, PRODUCTS_PLAIN, X, Y, X, 1, false, o, stream);
			return;
		}
	}
	Multiply(out, a, a_limbs, x, x_limbs);
}

//out = a * b with the large NTT (na, nb: the limbs without leading zeros), in na + nb + 1 limbs, the top one 0 (Floor_shift needs
//it). Returns false, and leaves the product to int_ntt, below BIG_NTT_MIN_LOG or beyond the engine's buffers.
bool Gpu_root::Big_multiply(Gpu_number& out, const uint64_t* a, size_t na, const uint64_t* b, size_t nb, long long key)
{
	const int n = big_log(na + nb);
	if (n < BIG_NTT_MIN_LOG)
	{
		return false;
	}
	Big_engine& g = big_engine();
	std::lock_guard<std::mutex> guard(g.lock);
	if (n > g.nF && !g.Reserve(n))
	{
		return false;
	}
	out.Resize(na + nb + 1);
	const uint32_t* t = g.T;
	if (key >= 0)
	{
		if (!(g.K != nullptr && g.key == key && g.key_n == n && g.key_nb == nb && g.key_ctx == (const void*)prime_product_host))
		{
			g.E.fwd(b, (long)nb, bigntt::NOF, n, g.Kept(), stream);
			g.key = key;
			g.key_n = n;
			g.key_nb = nb;
			g.key_ctx = prime_product_host;
		}
		t = g.K;
	}
	else
	{
		g.E.fwd(b, (long)nb, bigntt::NOF, n, g.T, stream);
	}
	g.E.mul(a, (long)na, bigntt::NOF, t, n, out.d, (long)(na + nb), false, stream);
	CUDA_CHECK(cudaMemsetAsync(out.d + na + nb, 0, sizeof(uint64_t), stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
	return true;
}

//out = y * x modulo 2^L - 1, L = 64 2^n, from 0 to 2^L - 2, in 2^n + 2 limbs (the top two 0), with the large NTT. y and x (ny, nx
//limbs without leading zeros) are less than 2^L.
bool Gpu_root::Big_product_mod(Gpu_number& out, const uint64_t* y, size_t ny, const uint64_t* x, size_t nx, int n)
{
	Big_engine& g = big_engine();
	std::lock_guard<std::mutex> guard(g.lock);
	if (n > g.nF && !g.Reserve(n))
	{
		return false;
	}
	const size_t m = (size_t)1 << n;
	out.Resize(m + 2);
	g.E.fwd(x, (long)nx, bigntt::NOF, n, g.T, stream);
	g.E.mul(y, (long)ny, bigntt::NOF, g.T, n, out.d, (long)m, true, stream);
	CUDA_CHECK(cudaMemsetAsync(out.d + m, 0, 2 * sizeof(uint64_t), stream));
	//The end-around carry can leave 2^L - 1 for 0.
	CUDA_CHECK(cudaMemsetAsync(g.flag, 0, sizeof(int), stream));
	k_not_all_ones<<<grid_blocks(m), 256, 0, stream>>>(out.d, m, g.flag);
	CUDA_CHECK(cudaGetLastError());
	int not_all_ones = 0;
	CUDA_CHECK(cudaMemcpyAsync(&not_all_ones, g.flag, sizeof(int), cudaMemcpyDeviceToHost, stream));
	CUDA_CHECK(cudaStreamSynchronize(stream));
	if (!not_all_ones)
	{
		CUDA_CHECK(cudaMemsetAsync(out.d, 0, m * sizeof(uint64_t), stream));
		CUDA_CHECK(cudaStreamSynchronize(stream));
	}
	return true;
}

//The inverse of the n limbs at a (top bit set) as Tree_products::Newton_inverse, into level[depth]: an approximation of
//B^(2n) / a as B^n plus n limbs, in n + 2 limbs.
void Gpu_root::Newton_inverse(int depth, const uint64_t* a, size_t n)
{
	if (depth >= ROOT_MAX_DEPTH)
	{
		fprintf(stderr, "Gpu_root: the Newton iteration is too deep\n");
		exit(3);
	}
	Gpu_number& v = level[depth];
	if (n <= INVERSE_EXACT_LIMBS)
	{
		host_a.resize(n);
		host_v.resize(n + 2);
		CUDA_CHECK(cudaMemcpyAsync(host_a.data(), a, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
		CUDA_CHECK(cudaStreamSynchronize(stream));
		mpn_invert(host_v.data(), host_a.data(), n);
		host_v[n] = 1;
		host_v[n + 1] = 0;
		v.Resize(n + 2);
		CUDA_CHECK(cudaMemcpyAsync(v.d, host_v.data(), (n + 2) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
		CUDA_CHECK(cudaStreamSynchronize(stream));
		return;
	}

	const size_t h = n / 2 + 2;
	Newton_inverse(depth + 1, a + (n - h), h);
	Gpu_number& v_h = level[depth + 1];

	//D modulo 2^L - 1, from -2^(L - 1) to 2^(L - 1): a v_h - B^(n + h), with B^(n + h) modulo 2^L - 1 = 2^k.
	//L of two limbs more than D needs, so that the plan also holds the product of the top of D and v_h below without wraparound
	//(of about n + 1 limbs), and the transform of v_h is used for both. D is exact for any L of at least n + 2 limbs.
	const mp_bitcnt_t L = Product_mod(d, a, n, v_h.d, v_h.n, GMP_LIMB_BITS * (n + 4));
	const mp_bitcnt_t k = (GMP_LIMB_BITS * (n + h)) % L;
	Add(d.d, d.n, d.d, d.n, NULL, 0, (size_t)(k / 64), 1ULL << (k % 64), true, words + 6, stream);
	if (Carry())
	{
		Add(d.d, d.n, d.d, d.n, NULL, 0, (size_t)(L / 64), 1ULL << (L % 64), false, NULL, stream);
		Add(d.d, d.n, d.d, d.n, NULL, 0, 0, 1, true, NULL, stream);
	}
	const bool negative = Bits(d.d, d.n) >= L;
	Gpu_number* D = &d;
	if (negative)
	{
		//|D| = 2^L - 1 - d
		magnitude.Resize(d.n);
		gpu->Shift(magnitude.d, magnitude.n, d.d, d.n, 0, L, true, stream);
		D = &magnitude;
	}

	//v_h D / B^(2h), with only the top part of D, as floor(floor(D / B^(h - 1)) v_h / B^(h + 1)).
	size_t d1_limbs, d3_limbs;
	const uint64_t* d1 = Floor_shift(*D, h - 1, negative, d1_limbs);
	Multiply_kept(product, d1, d1_limbs, v_h.d, v_h.n);
	const uint64_t* d3 = Floor_shift(product, h + 1, negative, d3_limbs);

	//v = v_h B^(n - h) - D v_h / B^(2h)
	Zero(v, n + 2);
	const size_t copy = (v_h.n < h + 2) ? v_h.n : h + 2;
	CUDA_CHECK(cudaMemcpyAsync(v.d + (n - h), v_h.d, copy * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream));
	Add(v.d, v.n, v.d, v.n, d3, (d3_limbs < v.n) ? d3_limbs : v.n, 0, 0, !negative, NULL, stream);
}

//The magnitude of floor(D / B^limbs) for D = x or D = -x, as limbs at the returned pointer: x / B^limbs for x, and
//ceil(x / B^limbs) = floor((x - 1) / B^limbs) + 1 for -x (x > 0). x is changed. x must have a zero limb at the top.
const uint64_t* Gpu_root::Floor_shift(Gpu_number& x, size_t limbs, bool negative, size_t& out_limbs)
{
	if (x.n <= limbs + 1)
	{
		//Not with the sizes of the Newton iteration, where x has more limbs.
		To_mpz(host_x.get_mpz_t(), x.d, x.n);
		if (negative)
		{
			mpz_neg(host_x.get_mpz_t(), host_x.get_mpz_t());
		}
		mpz_fdiv_q_2exp(host_x.get_mpz_t(), host_x.get_mpz_t(), GMP_LIMB_BITS * limbs);
		mpz_abs(host_x.get_mpz_t(), host_x.get_mpz_t());
		From_mpz(temp2, host_x.get_mpz_t(), 2);
		out_limbs = temp2.n;
		return temp2.d;
	}
	if (negative)
	{
		Add(x.d, x.n, x.d, x.n, NULL, 0, 0, 1, true, NULL, stream);
	}
	uint64_t* result = x.d + limbs;
	out_limbs = x.n - limbs;
	if (negative)
	{
		Add(result, out_limbs, result, out_limbs, NULL, 0, 0, 1, false, NULL, stream);
	}
	return result;
}

//result = a modulo 2^L - 1, from 0 to 2^L - 2, as mod_2expm1 in Tree_backend.cpp.
void Gpu_root::Mod_2expm1(Gpu_number& result, const uint64_t* a, size_t a_limbs, mp_bitcnt_t L)
{
	const size_t L_limbs = (size_t)(L / 64) + 2;
	Zero(result, (a_limbs > L_limbs) ? a_limbs : L_limbs);
	CUDA_CHECK(cudaMemcpyAsync(result.d, a, a_limbs * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream));
	while (Bits(result.d, result.n) > L)
	{
		const size_t n = result.n;
		temp.Resize(n);
		temp2.Resize(n);
		gpu->Shift(temp.d, n, result.d, n, (long long)L, 0, false, stream);
		gpu->Shift(temp2.d, n, result.d, n, 0, L, false, stream);
		Add(result.d, n, temp2.d, n, temp.d, n, 0, 0, false, NULL, stream);
	}
	temp.Resize(result.n);
	Add(temp.d, temp.n, result.d, result.n, NULL, 0, 0, 1, false, NULL, stream);
	if (Bits(temp.d, temp.n) > L)
	{
		CUDA_CHECK(cudaMemsetAsync(result.d, 0, result.n * sizeof(uint64_t), stream));
	}
}

//r = a mod x, as Cpu_tree_backend::Barrett_reduce, with the inverse in level[0]. r must not be a.
//With constant_a (a is the prime product), the top part of a that the quotient is estimated from starts at a multiple of
//2^ROOT_CACHE_ALIGN bits, so that it is the same number for roots of about the same size, and Multiply keeps its transform. The
//estimate then uses a few more bits of a, and is still not above the quotient.
void Gpu_root::Barrett_reduce(Gpu_number& r, const uint64_t* a, size_t a_limbs, mp_bitcnt_t a_bits, const uint64_t* x, size_t x_limbs, mp_bitcnt_t e, mp_bitcnt_t bits,
	bool constant_a)
{
	if (a_bits < bits)
	{
		Zero(r, a_limbs + 1);
		CUDA_CHECK(cudaMemcpyAsync(r.d, a, a_limbs * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream));
		return;
	}

	const Gpu_number& V = level[0];
	const mp_bitcnt_t quotient_bits = a_bits - bits + 1;
	const mp_bitcnt_t cut = (bits > quotient_bits + GMP_LIMB_BITS) ? bits - quotient_bits - GMP_LIMB_BITS : 0;
	const mp_bitcnt_t extra = constant_a ? (bits - 1) & (((mp_bitcnt_t)1 << ROOT_CACHE_ALIGN) - 1) : 0;
	const mp_bitcnt_t v_shift = e - 2 * bits + cut, a_shift = bits - 1 - extra, q_shift = bits + 1 - cut + extra;
	quotient.Resize((V.n > v_shift / 64 + 1) ? V.n - v_shift / 64 : 1);
	gpu->Shift(quotient.d, quotient.n, V.d, V.n, (long long)v_shift, 0, false, stream);
	temp.Resize((a_limbs > a_shift / 64 + 1) ? a_limbs - a_shift / 64 : 1);
	gpu->Shift(temp.d, temp.n, a, a_limbs, (long long)a_shift, 0, false, stream);
	Multiply(product, quotient.d, quotient.n, temp.d, temp.n, constant_a ? (long long)a_shift : -1);
	quotient.Resize((product.n > q_shift / 64 + 1) ? product.n - q_shift / 64 : 1);
	gpu->Shift(quotient.d, quotient.n, product.d, product.n, (long long)q_shift, 0, false, stream);

	//r = a - q x modulo 2^L - 1
	const mp_bitcnt_t L = Product_mod(product, quotient.d, quotient.n, x, x_limbs, bits + 3);
	Mod_2expm1(part, a, a_limbs, L);
	const size_t n = (part.n > product.n) ? part.n : product.n;
	r.Resize(n);
	Add(r.d, n, part.d, part.n, product.d, product.n, 0, 0, true, words + 6, stream);
	if (Carry())
	{
		Add(r.d, n, r.d, n, NULL, 0, (size_t)(L / 64), 1ULL << (L % 64), false, NULL, stream);
		Add(r.d, n, r.d, n, NULL, 0, 0, 1, true, NULL, stream);
	}
	for (int i = 0;; i++)
	{
		if (i == 64)
		{
			fprintf(stderr, "Gpu_root: the Barrett reduction did not converge\n");
			exit(3);
		}
		temp.Resize(n);
		Add(temp.d, n, r.d, n, x, x_limbs, 0, 0, true, words + 6, stream);
		if (Carry())
		{
			break; //r < x
		}
		r.Swap(temp);
	}
}

void Gpu_root::Compute(Gpu_number& fraction, const uint64_t* X, size_t x_limbs, mp_bitcnt_t bits, mp_bitcnt_t precision, mpz_srcptr prime_product)
{
	//A root much larger than the prime product is used without its low bits, as in Cpu_tree_backend::Scaled_root.
	const mp_bitcnt_t truncation = root_truncation(bits, mpz_sizeinbase(prime_product, 2), precision - bits);
	if (truncation > 0)
	{
		const size_t kept_limbs = x_limbs - (size_t)(truncation / GMP_LIMB_BITS);
		truncated.Resize(kept_limbs + 1);
		gpu->Shift(truncated.d, truncated.n, X, x_limbs, (long long)truncation, 0, false, stream);
		Add(truncated.d, truncated.n, truncated.d, truncated.n, NULL, 0, 0, 1, false, NULL, stream);
		Sizes(truncated.d, truncated.n, truncated.d, truncated.n);
		//The truncated root is not truncated again: its size leaves less than ROOT_MIN_TRUNCATION bits to leave out.
		Compute(fraction, truncated.d, host_words[0], host_words[1], precision - truncation, prime_product);
		return;
	}
	const size_t limbs = x_limbs;
	const mp_bitcnt_t normalize = limbs * GMP_LIMB_BITS - bits;
	{
		//The large NTT for products of up to about twice the root (the Newton iteration, the Barrett reduction, the scaling).
		Big_engine& g = big_engine();
		std::lock_guard<std::mutex> guard(g.lock);
		const int n = big_log(2 * limbs + 64);
		if (n >= BIG_NTT_MIN_LOG && n > g.nF)
		{
			g.Reserve(n);
		}
	}

	//V, the inverse of the root shifted to fill limbs + 1 limbs, as in Cpu_tree_backend::Scaled_root.
	shifted.Resize(limbs + 1);
	gpu->Shift(shifted.d, shifted.n, X, x_limbs, -(long long)(normalize + GMP_LIMB_BITS), 0, false, stream);
	Newton_inverse(0, shifted.d, limbs + 1);
	if (limbs + 1 > INVERSE_EXACT_LIMBS)
	{
		Add(level[0].d, level[0].n, level[0].d, level[0].n, NULL, 0, 0, INVERSE_MARGIN, true, NULL, stream);
	}
	const mp_bitcnt_t e = 128 * limbs + GMP_LIMB_BITS - normalize;

	//The prime product is copied to the GPU once, for all Gpu_roots of the process (shared_prime_product).
	const size_t p_limbs = mpz_size(prime_product);
	if (prime_product_host != prime_product || prime_product_limbs != p_limbs)
	{
		pp = shared_prime_product(prime_product);
		prime_product_host = prime_product;
		prime_product_limbs = p_limbs;
		cached_key = -1;
	}
	const Gpu_number& prime_product_gpu = *pp;
	const mp_bitcnt_t product_size = mpz_sizeinbase(prime_product, 2);

	if (product_size < bits)
	{
		//The prime product is its own remainder, and is used as it is below.
	}
	else if (product_size <= 2 * bits)
	{
		Barrett_reduce(remainder, prime_product_gpu.d, prime_product_gpu.n, product_size, X, x_limbs, e, bits, true);
	}
	else if (product_size / GPU_CHUNKED_REDUCTION_MAX_PARTS >= bits)
	{
		//A root much smaller than the prime product (a batch of few relations, at the end of a file or of a second stage): the
		//reduction below would take a part of the size of the root at a time, each with tens of kernel launches. The remainder is
		//the same number however it is computed, so divide on the CPU.
		mpz_class x, r;
		To_mpz(x.get_mpz_t(), X, x_limbs);
		mpz_tdiv_r(r.get_mpz_t(), prime_product, x.get_mpz_t());
		From_mpz(remainder, r.get_mpz_t(), 1);
	}
	else
	{
		//One part at a time from the top, as on the CPU.
		mp_bitcnt_t position = product_size;
		Zero(remainder, 1);
		while (position > 0)
		{
			const mp_bitcnt_t size = (position > bits - 1) ? bits - 1 : position;
			position -= size;
			//r = r 2^size + the next size bits of P
			const size_t n = remainder.n + (size_t)(size / 64) + 2;
			d.Resize(n);
			temp2.Resize(n);
			gpu->Shift(d.d, n, remainder.d, remainder.n, -(long long)size, 0, false, stream);
			gpu->Shift(temp2.d, n, prime_product_gpu.d, prime_product_gpu.n, (long long)position, size, false, stream);
			Add(d.d, n, d.d, n, temp2.d, n, 0, 0, false, NULL, stream);
			Barrett_reduce(remainder, d.d, d.n, Bits(d.d, d.n), X, x_limbs, e, bits);
		}
	}

	//floor(r 2^precision / X) = floor(r V / 2^(e - precision)), or one less. With P less than X, r is P, and its transform is kept
	//for the next batches (the key is not a shift, which the Barrett reduction uses).
	if (product_size < bits)
	{
		Multiply(product, level[0].d, level[0].n, prime_product_gpu.d, prime_product_gpu.n, PRIME_PRODUCT_KEY);
	}
	else
	{
		Multiply(product, remainder.d, remainder.n, level[0].d, level[0].n);
	}
	fraction.Resize((size_t)((precision + 63) / 64) + 1);
	gpu->Shift(fraction.d, fraction.n, product.d, product.n, (long long)(e - precision), 0, false, stream);
}

__global__ void k_big_add(uint64_t* __restrict__ sum, uint32_t* __restrict__ car, size_t n, const uint64_t* __restrict__ a, size_t a_limbs,
	const uint64_t* __restrict__ b, size_t b_limbs, size_t b_offset, uint64_t b_value, int subtract)
{
	for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j <= n; j += (size_t)gridDim.x * blockDim.x)
	{
		if (j == n)
		{
			sum[n] = 0;
			car[n] = 0;
			continue;
		}
		const uint64_t A = (a != NULL && j < a_limbs) ? a[j] : 0;
		uint64_t B = (b != NULL) ? ((j >= b_offset && j - b_offset < b_limbs) ? b[j - b_offset] : 0) : ((j == b_offset) ? b_value : 0);
		if (subtract)
		{
			B = ~B;
		}
		uint64_t x = A + B;
		uint32_t c = (x < A) ? 1 : 0;
		if (subtract && j == 0)
		{
			const uint64_t y = x + 1;
			c += (y < x) ? 1 : 0;
			x = y;
		}
		sum[j] = x;
		car[j] = c;
	}
}

__global__ void k_big_add_finish(uint64_t* __restrict__ out, const uint64_t* __restrict__ sum, size_t n, int subtract, uint32_t* __restrict__ carry)
{
	for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += (size_t)gridDim.x * blockDim.x)
	{
		out[j] = sum[j];
	}
	if (carry != NULL && blockIdx.x == 0 && threadIdx.x == 0)
	{
		*carry = subtract ? ((sum[n] == 0) ? 1 : 0) : (uint32_t)sum[n];
	}
}

void Gpu_root::Add(uint64_t* out, size_t n, const uint64_t* a, size_t a_limbs, const uint64_t* b, size_t b_limbs, size_t b_offset, uint64_t b_value, bool subtract,
	uint32_t* carry, cudaStream_t stream)
{
	if (n < BIG_ADD_MIN_LIMBS)
	{
		gpu->Add(out, n, a, a_limbs, b, b_limbs, b_offset, b_value, subtract, carry, stream);
		return;
	}
	if (n + 1 > add_capacity)
	{
		cudaFree(add_sum);
		cudaFree(add_car);
		add_resolver.release();
		add_capacity = n + 1 + (n + 1) / 8;
		CUDA_CHECK(cudaMalloc(&add_sum, add_capacity * sizeof(uint64_t)));
		CUDA_CHECK(cudaMalloc(&add_car, add_capacity * sizeof(uint32_t)));
		add_resolver.init((long)add_capacity);
	}
	const unsigned int blocks = (unsigned int)std::min<size_t>(65535, (n + 1 + 255) / 256);
	k_big_add<<<blocks, 256, 0, stream>>>(add_sum, add_car, n, a, a_limbs, b, b_limbs, b_offset, b_value, subtract ? 1 : 0);
	add_resolver.run(add_sum, add_car, (long)(n + 1), false, stream);
	k_big_add_finish<<<blocks, 256, 0, stream>>>(out, add_sum, n, subtract ? 1 : 0, carry);
	CUDA_CHECK(cudaGetLastError());
}

static unsigned int grid_size_leaves(size_t count)
{
	const size_t blocks = (count + 127) / 128;
	return (unsigned int)((blocks < 65536) ? ((blocks > 0) ? blocks : 1) : 65536);
}

//The checks of the cofactors on the GPU, one thread per leaf: Batch_smooth::Classify_cofactor for cofactors of up to two limbs,
//with the same primality tests as Smooth_factor.cpp, and Pollard rho for the cofactors of two large primes (k_rho), which gives
//the same two primes as the rho of the CPU, so that the results are the same. Cofactors that need more (the rare factoring of a
//one large prime cofactor, and cofactors of more than 128 bits in a range that is checked) are left to the CPU.
namespace
{

#define RHO_MAX_ITERATIONS (1 << 20) //as in Smooth_factor.cpp
#define RHO_GCD_INTERVAL 64

__device__ __forceinline__ uint64_t montgomery_inverse64(uint64_t n)
{
	uint64_t inverse = n; //correct to 3 bits, since n * n = 1 mod 8 for odd n.
	for (int i = 0; i < 5; i++)
	{
		inverse *= 2 - n * inverse;
	}
	return 0 - inverse;
}

//a b / 2^64 mod n, for a, b < n and odd n.
__device__ __forceinline__ uint64_t montgomery_multiply64(uint64_t a, uint64_t b, uint64_t n, uint64_t ninv)
{
	const uint64_t lo = a * b, hi = __umul64hi(a, b);
	const uint64_t m = lo * ninv;
	const uint64_t mhi = __umul64hi(m, n);
	//(lo + m n) is 0 mod 2^64, with a carry unless lo is 0.
	uint64_t t = hi + mhi;
	uint32_t carry = (t < hi);
	const uint64_t t2 = t + (lo != 0);
	carry |= (t2 < t);
	t = t2;
	if (carry || t >= n)
	{
		t -= n;
	}
	return t;
}

__device__ __forceinline__ uint64_t rho_step64(uint64_t y, uint64_t c, uint64_t n, uint64_t ninv)
{
	const uint64_t r = montgomery_multiply64(y, y, n, ninv);
	uint64_t sum = r + c;
	if (sum < r || sum >= n)
	{
		sum -= n;
	}
	return sum;
}

//The binary algorithm, since 64-bit division is slow on the GPU. The same gcd as in Smooth_factor.cpp.
__device__ uint64_t gcd64(uint64_t a, uint64_t b)
{
	if (a == 0 || b == 0)
	{
		return a | b;
	}
	const int shift = __ffsll((long long)(a | b)) - 1;
	a >>= __ffsll((long long)a) - 1;
	while (b != 0)
	{
		b >>= __ffsll((long long)b) - 1;
		if (a > b)
		{
			const uint64_t t = a;
			a = b;
			b = t;
		}
		b -= a;
	}
	return a << shift;
}

//Deterministic Miller-Rabin for n < 2^32, with the bases 2, 7 and 61.
__device__ bool is_prime32(uint64_t n)
{
	if (n < 2)
	{
		return false;
	}
	const uint64_t bases[3] = { 2, 7, 61 };
	for (int b = 0; b < 3; b++)
	{
		if (n == bases[b])
		{
			return true;
		}
		if (n % bases[b] == 0)
		{
			return false;
		}
	}
	uint64_t d = n - 1;
	int s = 0;
	while ((d & 1) == 0)
	{
		d >>= 1;
		s++;
	}
	for (int b = 0; b < 3; b++)
	{
		//x = base^d mod n
		uint64_t x = 1, base = bases[b] % n, e = d;
		while (e > 0)
		{
			if (e & 1)
			{
				x = x * base % n;
			}
			base = base * base % n;
			e >>= 1;
		}
		if (x == 1 || x == n - 1)
		{
			continue;
		}
		bool composite = true;
		for (int i = 1; i < s && composite; i++)
		{
			x = x * x % n;
			composite = (x != n - 1);
		}
		if (composite)
		{
			return false;
		}
	}
	return true;
}

//Strong probable prime to base 2, for odd n, 2^32 <= n < 2^64.
__device__ bool sprp2_64(uint64_t n)
{
	const uint64_t ninv = montgomery_inverse64(n);
	const uint64_t one = (0 - n) % n;
	const uint64_t minus_one = n - one;
	const int s = __ffsll((long long)(n - 1)) - 1;
	const uint64_t d = (n - 1) >> s;
	const int top = 63 - __clzll((long long)d);
	uint64_t x = one;
	for (int i = top; i >= 0; i--)
	{
		x = montgomery_multiply64(x, x, n, ninv);
		if ((d >> i) & 1)
		{
			const uint64_t doubled = x + x;
			x = (doubled < x || doubled >= n) ? doubled - n : doubled;
		}
	}
	if (x == one || x == minus_one)
	{
		return true;
	}
	for (int i = 1; i < s; i++)
	{
		x = montgomery_multiply64(x, x, n, ninv);
		if (x == minus_one)
		{
			return true;
		}
	}
	return false;
}

//x = r mod n for r < 2n (r of 129 bits, with carry the top bit).
__device__ __forceinline__ void reduce_once128(uint64_t& lo, uint64_t& hi, uint64_t carry, uint64_t nlo, uint64_t nhi)
{
	const uint64_t slo = lo - nlo;
	const uint64_t b1 = (lo < nlo);
	const uint64_t shi = hi - nhi - b1;
	const uint64_t borrow = (hi < nhi) | ((hi == nhi) & b1);
	if (carry || !borrow)
	{
		lo = slo;
		hi = shi;
	}
}

__device__ __forceinline__ void add_carry(uint64_t& sum, uint64_t a, uint64_t& carry)
{
	const uint64_t s = sum + a;
	const uint64_t c1 = (s < a);
	const uint64_t s2 = s + carry;
	carry = c1 + (s2 < s);
	sum = s2;
}

//a^2 / 2^128 mod n for a < n and odd n of two limbs, as montgomery_square in Smooth_factor.cpp.
__device__ void montgomery_square128(uint64_t& alo, uint64_t& ahi, uint64_t nlo, uint64_t nhi, uint64_t ninv)
{
	//t = a^2 = alo^2 + 2 alo ahi 2^64 + ahi^2 2^128, less than 2^256.
	uint64_t t0 = alo * alo, t1 = __umul64hi(alo, alo);
	uint64_t t2 = ahi * ahi, t3 = __umul64hi(ahi, ahi);
	uint64_t lo = alo * ahi, hi = __umul64hi(alo, ahi);
	const uint64_t top = hi >> 63;
	hi = (hi << 1) | (lo >> 63);
	lo <<= 1;
	uint64_t c = 0;
	add_carry(t1, lo, c);
	add_carry(t2, hi, c);
	add_carry(t3, top, c);
	//Two reduction steps, each clearing the lowest limb. c4 is the carry out of t3.
	uint64_t c4 = 0;
	uint64_t m = t0 * ninv;
	lo = m * nlo;
	hi = __umul64hi(m, nlo);
	c = 0;
	add_carry(t0, lo, c);
	uint64_t h = hi;
	lo = m * nhi;
	hi = __umul64hi(m, nhi);
	add_carry(t1, h, c);
	hi += c;
	c = 0;
	add_carry(t1, lo, c);
	add_carry(t2, hi, c);
	add_carry(t3, 0, c);
	c4 += c;
	m = t1 * ninv;
	lo = m * nlo;
	hi = __umul64hi(m, nlo);
	c = 0;
	add_carry(t1, lo, c);
	h = hi;
	lo = m * nhi;
	hi = __umul64hi(m, nhi);
	add_carry(t2, h, c);
	hi += c;
	c = 0;
	add_carry(t2, lo, c);
	add_carry(t3, hi, c);
	c4 += c;
	alo = t2;
	ahi = t3;
	reduce_once128(alo, ahi, c4, nlo, nhi);
}

//a = a b / 2^128 mod n for a, b < n and odd n of two limbs: the product, and then the two reduction steps of
//montgomery_square128.
__device__ void montgomery_multiply128(uint64_t& alo, uint64_t& ahi, uint64_t blo, uint64_t bhi, uint64_t nlo, uint64_t nhi, uint64_t ninv)
{
	uint64_t t0 = alo * blo, t1 = __umul64hi(alo, blo);
	uint64_t t2 = ahi * bhi, t3 = __umul64hi(ahi, bhi);
	uint64_t lo = alo * bhi, hi = __umul64hi(alo, bhi);
	uint64_t c = 0;
	add_carry(t1, lo, c);
	add_carry(t2, hi, c);
	add_carry(t3, 0, c);
	lo = ahi * blo;
	hi = __umul64hi(ahi, blo);
	c = 0;
	add_carry(t1, lo, c);
	add_carry(t2, hi, c);
	add_carry(t3, 0, c);
	uint64_t c4 = 0;
	uint64_t m = t0 * ninv;
	lo = m * nlo;
	hi = __umul64hi(m, nlo);
	c = 0;
	add_carry(t0, lo, c);
	uint64_t h = hi;
	lo = m * nhi;
	hi = __umul64hi(m, nhi);
	add_carry(t1, h, c);
	hi += c;
	c = 0;
	add_carry(t1, lo, c);
	add_carry(t2, hi, c);
	add_carry(t3, 0, c);
	c4 += c;
	m = t1 * ninv;
	lo = m * nlo;
	hi = __umul64hi(m, nlo);
	c = 0;
	add_carry(t1, lo, c);
	h = hi;
	lo = m * nhi;
	hi = __umul64hi(m, nhi);
	add_carry(t2, h, c);
	hi += c;
	c = 0;
	add_carry(t2, lo, c);
	add_carry(t3, hi, c);
	c4 += c;
	alo = t2;
	ahi = t3;
	reduce_once128(alo, ahi, c4, nlo, nhi);
}

//gcd(a, n) for an odd n of two limbs (at most), by the binary algorithm in registers: n for a = 0.
__device__ void gcd128_odd(uint64_t alo, uint64_t ahi, uint64_t nlo, uint64_t nhi, uint64_t& glo, uint64_t& ghi)
{
	glo = nlo;
	ghi = nhi;
	while ((alo | ahi) != 0)
	{
		//a without its trailing zeros
		if (alo == 0)
		{
			alo = ahi;
			ahi = 0;
		}
		const int z = __ffsll((long long)alo) - 1;
		if (z != 0)
		{
			alo = (alo >> z) | (ahi << (64 - z));
			ahi >>= z;
		}
		//Both odd: the larger minus the smaller.
		if (ahi < ghi || (ahi == ghi && alo < glo))
		{
			const uint64_t tlo = alo, thi = ahi;
			alo = glo;
			ahi = ghi;
			glo = tlo;
			ghi = thi;
		}
		const uint64_t borrow = (alo < glo);
		alo -= glo;
		ahi -= ghi + borrow;
	}
}

__device__ __forceinline__ void double_mod128(uint64_t& lo, uint64_t& hi, uint64_t nlo, uint64_t nhi)
{
	const uint64_t carry = hi >> 63;
	hi = (hi << 1) | (lo >> 63);
	lo <<= 1;
	reduce_once128(lo, hi, carry, nlo, nhi);
}

//Strong probable prime to base 2, for odd n, 2^64 <= n < 2^128.
__device__ bool sprp2_128(uint64_t nlo, uint64_t nhi)
{
	const uint64_t ninv = montgomery_inverse64(nlo);
	//one = 2^128 mod n, by doubling 2^(bits - 1) < n up to 2^128.
	const int top = 63 - __clzll((long long)nhi);
	uint64_t one_lo = 0, one_hi = 1ULL << top;
	for (int i = top + 64; i < 128; i++)
	{
		double_mod128(one_lo, one_hi, nlo, nhi);
	}
	const uint64_t minus_lo = nlo - one_lo;
	const uint64_t minus_hi = nhi - one_hi - (nlo < one_lo);

	//n - 1 = d 2^s
	uint64_t dlo = nlo - 1, dhi = nhi;
	int s;
	if (dlo != 0)
	{
		s = __ffsll((long long)dlo) - 1;
		dlo = (dlo >> s) | ((s != 0) ? dhi << (64 - s) : 0);
		dhi >>= s;
	}
	else
	{
		s = 64 + __ffsll((long long)dhi) - 1;
		dlo = dhi >> (s - 64);
		dhi = 0;
	}
	const int d_top = (dhi != 0) ? 127 - __clzll((long long)dhi) : 63 - __clzll((long long)dlo);

	uint64_t xlo = one_lo, xhi = one_hi;
	for (int i = d_top; i >= 0; i--)
	{
		montgomery_square128(xlo, xhi, nlo, nhi, ninv);
		const uint64_t bit = (i >= 64) ? (dhi >> (i - 64)) & 1 : (dlo >> i) & 1;
		if (bit)
		{
			double_mod128(xlo, xhi, nlo, nhi);
		}
	}
	if ((xlo == one_lo && xhi == one_hi) || (xlo == minus_lo && xhi == minus_hi))
	{
		return true;
	}
	for (int i = 1; i < s; i++)
	{
		montgomery_square128(xlo, xhi, nlo, nhi, ninv);
		if (xlo == minus_lo && xhi == minus_hi)
		{
			return true;
		}
	}
	return false;
}

template <int N> __device__ bool is_prime_limbs(const uint64_t* n);

//is_probable_prime of Smooth_factor.cpp, for numbers of up to two limbs: exact below 2^32, and a strong probable prime test to
//base 2 above. It decides whether a cofactor is worth splitting, and most cofactors that pass are primes: one test is all the
//time it gets. What is accepted as a large prime goes through is_large_prime.
__device__ bool is_probable_prime128(uint64_t lo, uint64_t hi)
{
	if ((lo & 1) == 0)
	{
		return hi == 0 && lo == 2;
	}
	if (hi != 0)
	{
		return sprp2_128(lo, hi);
	}
	if (lo < (1ULL << 32))
	{
		return is_prime32(lo);
	}
	return sprp2_64(lo);
}

//Whether p is a prime, exactly: for the large primes of a relation. Those of 2^32 and more (a large prime bound of more than 32
//bits) take the bases of is_prime_limbs after base 2, since a pseudoprime to base 2 would be written as a prime.
__device__ bool is_large_prime(uint64_t p)
{
	if (p < (1ULL << 32))
	{
		return (p & 1) ? is_prime32(p) : (p == 2);
	}
	return (p & 1) && sprp2_64(p) && is_prime_limbs<1>(&p);
}

__device__ __forceinline__ int bits64(uint64_t x)
{
	return (x == 0) ? 0 : 64 - __clzll((long long)x);
}

//Check_two_primes of Batch_smooth.
__device__ unsigned char check_two_primes(uint64_t p, uint64_t q, const Leaf_check& check, uint64_t* lp)
{
	if (bits64(p) > check.one_lp_bits || bits64(q) > check.one_lp_bits)
	{
		return LEAF_NOT_SMOOTH;
	}
	if (!is_large_prime(p) || !is_large_prime(q))
	{
		return LEAF_NOT_SMOOTH;
	}
	lp[0] = (p < q) ? p : q;
	lp[1] = (p < q) ? q : p;
	return LEAF_SMOOTH;
}

//The cofactors that rho splits are listed for k_rho (rho_list, rho_count: those of up to 63 bits; rho_list2, rho_count2: the
//larger ones, of up to two limbs, if that list is given), and are LEAF_TINYQS until then: rho takes long, and a few of them
//would hold up most blocks.
__global__ void k_classify(const uint64_t* __restrict__ c, size_t stride, const uint32_t* __restrict__ size, size_t count, Leaf_check check,
	const unsigned char* __restrict__ zero, unsigned char* __restrict__ result, uint64_t* __restrict__ lp, uint32_t* __restrict__ rho_list,
	uint32_t* __restrict__ rho_count, uint32_t* __restrict__ rho_list2, uint32_t* __restrict__ rho_count2)
{
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
	{
		const uint32_t n = size[i];
		const uint64_t* x = c + i * stride;
		const int bits = (n == 0) ? 1 : 64 * ((int)n - 1) + bits64(x[n - 1]);
		const uint64_t lo = (n > 0) ? x[0] : 0, hi = (n > 1) ? x[1] : 0;
		uint64_t primes[2] = { 0, 0 };
		unsigned char r;
		if (zero != NULL && zero[i])
		{
			r = LEAF_NOT_SMOOTH; //The value of the pair is 0 (k_leaf_values).
		}
		else if (bits > check.max_cofactor_bits)
		{
			//Can still have three large primes, if composite and at least fblim^3.
			const bool at_least_min = (n > 2) || hi > check.three_lp_min[1] || (hi == check.three_lp_min[1] && lo >= check.three_lp_min[0]);
			if (bits <= check.three_lp_max_bits && at_least_min)
			{
				r = (n > 2) ? LEAF_CHECK_ON_CPU : (is_probable_prime128(lo, hi) ? LEAF_NOT_SMOOTH : LEAF_CANDIDATE);
			}
			else
			{
				r = LEAF_NOT_SMOOTH;
			}
		}
		else if (bits > check.two_lp_min_bits)
		{
			if (n > 2)
			{
				r = LEAF_CHECK_ON_CPU;
			}
			else if (is_probable_prime128(lo, hi))
			{
				r = LEAF_NOT_SMOOTH;
			}
			else
			{
				r = LEAF_TINYQS;
				if (bits <= 63 && (lo & 1))
				{
					rho_list[atomicAdd(rho_count, 1u)] = (uint32_t)i;
				}
				else if (rho_list2 != NULL && (lo & 1))
				{
					//Of 64 bits or more (large primes of more than 31 bits): split with two limbs.
					rho_list2[atomicAdd(rho_count2, 1u)] = (uint32_t)i;
				}
			}
		}
		else if (bits > check.one_lp_bits)
		{
			r = LEAF_NOT_SMOOTH;
		}
		else if (n == 1 && lo == 1)
		{
			r = LEAF_SMOOTH;
		}
		else if (n == 1 && lo > check.max_batch_prime && is_large_prime(lo))
		{
			primes[0] = lo; //bits <= one_lp_bits, so it is one limb
			r = LEAF_SMOOTH;
		}
		else
		{
			r = LEAF_CHECK_ON_CPU; //factored on the CPU, rarely needed
		}
		result[i] = r;
		lp[2 * i] = primes[0];
		lp[2 * i + 1] = primes[1];
	}
}

//Factoring of the smooth leaves for the output: the value of a leaf without its large primes is factored as by factor_general of
//Smooth_factor.cpp, by trial division and Pollard rho, with a thread per value (see k_factor_start below). The factors found are
//primes below 2^32, so the factorization is the one that factor_general finds. A value that this does not factor (more than
//FACTOR_LIMBS limbs after its large primes, or more than FACTOR_MAX factors) is factored on the CPU.
#define FACTOR_MAX 40 //the most factors of a value factored on the GPU
#define FACTOR_LIMBS 4 //the most limbs of a value factored on the GPU, and of the leaves
#define FACTOR_TRIAL_BITS 13 //the primes below 2^this are found by trial division
#define FACTOR_TRIAL_PRIMES 1027 //the odd primes below 2^FACTOR_TRIAL_BITS
#define FACTOR_POOL_PER_LEAF 2 //the room for factors in a batch, per leaf at first (usually a few percent of the leaves are smooth)
#define FACTOR_POOL_PER_VALUE 20 //and per value where every leaf is smooth (a norm of 200 bits has about 12 prime factors)

//x / d in place, for odd d that divides x (n limbs), by Hensel division. Returns the size of the quotient.
__device__ int divide_exact(uint64_t* x, int n, uint64_t d)
{
	const uint64_t inverse = 0 - montgomery_inverse64(d); //1 / d mod 2^64
	uint64_t borrow = 0;
	for (int k = 0; k < n; k++)
	{
		const uint64_t a = x[k];
		const uint64_t s = a - borrow;
		const uint64_t q = s * inverse;
		x[k] = q;
		borrow = __umul64hi(q, d) + (a < borrow); //q d = s + 2^64 umulhi(q, d), as q d = s mod 2^64
	}
	while (n > 0 && x[n - 1] == 0)
	{
		n--;
	}
	return n;
}

//Strong probable prime test to base b, for odd n < 2^32 that b < 2^32 does not divide, with Montgomery arithmetic.
__device__ bool sprp32(uint64_t n, uint64_t b)
{
	const uint64_t ninv = montgomery_inverse64(n);
	const uint64_t one = (0 - n) % n; //2^64 mod n
	const uint64_t minus_one = n - one;
	const uint64_t base = b * one % n; //less than 2^64, as both are below 2^32
	const int s = __ffsll((long long)(n - 1)) - 1;
	const uint64_t d = (n - 1) >> s;
	uint64_t x = one;
	for (int i = 63 - __clzll((long long)d); i >= 0; i--)
	{
		x = montgomery_multiply64(x, x, n, ninv);
		if ((d >> i) & 1)
		{
			x = montgomery_multiply64(x, base, n, ninv);
		}
	}
	if (x == one || x == minus_one)
	{
		return true;
	}
	for (int i = 1; i < s; i++)
	{
		x = montgomery_multiply64(x, x, n, ninv);
		if (x == minus_one)
		{
			return true;
		}
	}
	return false;
}

//is_prime32 (Miller-Rabin with the bases 2, 7 and 61, exact below 2^32), with Montgomery arithmetic, for odd n < 2^32.
__device__ bool is_odd_prime32(uint64_t n)
{
	if (n < 3)
	{
		return false;
	}
	const uint64_t bases[3] = { 2, 7, 61 };
	for (int b = 0; b < 3; b++)
	{
		if (n == bases[b])
		{
			return true;
		}
		if (n % bases[b] == 0 || !sprp32(n, bases[b]))
		{
			return false;
		}
	}
	return true;
}

//Numbers of up to FACTOR_LIMBS limbs, with their size n (the top limb nonzero, 0 limbs for 0), for the values of more than 128 bits.

//Whether odd p divides x, with inverse = 1 / p mod 2^64: the Hensel division of divide_exact leaves no borrow exactly then.
__device__ __forceinline__ bool divisible(const uint64_t* x, int n, uint64_t p, uint64_t inverse)
{
	uint64_t borrow = 0;
	for (int k = 0; k < n; k++)
	{
		const uint64_t a = x[k];
		const uint64_t q = (a - borrow) * inverse;
		borrow = __umul64hi(q, p) + (a < borrow);
	}
	return borrow == 0;
}

//c / d in place, for odd d of dn limbs that divides c (cn limbs), by Hensel division. Returns the size of the quotient.
__device__ int divide_exact_limbs(uint64_t* c, int cn, const uint64_t* d, int dn)
{
	if (dn == 1)
	{
		return divide_exact(c, cn, d[0]);
	}
	const uint64_t inverse = 0 - montgomery_inverse64(d[0]);
	const int qn = cn - dn + 1;
	uint64_t q[FACTOR_LIMBS];
	for (int i = 0; i < qn; i++)
	{
		const uint64_t qi = c[i] * inverse;
		q[i] = qi;
		//c -= qi d 2^(64 i)
		uint64_t borrow = 0;
		for (int j = 0; j < dn && i + j < cn; j++)
		{
			const uint64_t lo = qi * d[j], hi = __umul64hi(qi, d[j]);
			const uint64_t a = c[i + j];
			const uint64_t r = a - lo;
			const uint64_t b1 = (a < lo);
			c[i + j] = r - borrow;
			borrow = hi + b1 + (r < borrow);
		}
		for (int j = i + dn; j < cn; j++)
		{
			const uint64_t a = c[j];
			c[j] = a - borrow;
			borrow = (a < borrow);
		}
	}
	for (int i = 0; i < qn; i++)
	{
		c[i] = q[i];
	}
	int n = qn;
	while (n > 0 && c[n - 1] == 0)
	{
		n--;
	}
	return n;
}

//x >>= bits, for bits < 64 n, with the limbs above the new size zero. Returns the new size.
__device__ int shift_right_limbs(uint64_t* x, int n, int bits)
{
	const int words = bits / 64, b = bits % 64;
	for (int k = 0; k + words < n; k++)
	{
		const uint64_t low = x[k + words] >> b;
		const uint64_t high = (b != 0 && k + words + 1 < n) ? x[k + words + 1] << (64 - b) : 0;
		x[k] = low | high;
	}
	for (int k = (n - words > 0) ? n - words : 0; k < n; k++)
	{
		x[k] = 0;
	}
	n -= words;
	while (n > 0 && x[n - 1] == 0)
	{
		n--;
	}
	return n;
}

//The N-limb arithmetic of rho, modulo an odd n of N limbs (the top one nonzero), for numbers below n.

//hi:t = a b + t + carry, the new carry being hi.
__device__ __forceinline__ void multiply_add(uint64_t a, uint64_t b, uint64_t& t, uint64_t& carry)
{
	uint64_t lo = a * b, hi = __umul64hi(a, b);
	lo += t;
	hi += (lo < t);
	lo += carry;
	hi += (lo < carry);
	t = lo;
	carry = hi;
}

//x >= n
template <int N> __device__ __forceinline__ bool at_least(const uint64_t* x, const uint64_t* n)
{
	for (int k = N - 1; k > 0; k--)
	{
		if (x[k] != n[k])
		{
			return x[k] > n[k];
		}
	}
	return x[0] >= n[0];
}

//x -= n, returning the borrow.
template <int N> __device__ __forceinline__ uint64_t subtract_limbs(uint64_t* x, const uint64_t* n)
{
	uint64_t borrow = 0;
	for (int k = 0; k < N; k++)
	{
		const uint64_t a = x[k];
		const uint64_t r = a - n[k];
		const uint64_t b1 = (a < n[k]);
		x[k] = r - borrow;
		borrow = b1 + (r < borrow);
	}
	return borrow;
}

//a = a b / 2^(64 N) mod n, by Montgomery multiplication (CIOS).
template <int N> __device__ void montgomery_multiply_limbs(uint64_t* a, const uint64_t* b, const uint64_t* n, uint64_t ninv)
{
	uint64_t t[N + 1];
	for (int k = 0; k <= N; k++)
	{
		t[k] = 0;
	}
	for (int i = 0; i < N; i++)
	{
		//t += a b_i
		uint64_t carry = 0;
		for (int j = 0; j < N; j++)
		{
			multiply_add(a[j], b[i], t[j], carry);
		}
		t[N] += carry;
		uint64_t top = (t[N] < carry);
		//t = (t + m n) / 2^64, where m makes the lowest limb zero.
		const uint64_t m = t[0] * ninv;
		carry = 0;
		multiply_add(m, n[0], t[0], carry);
		for (int j = 1; j < N; j++)
		{
			multiply_add(m, n[j], t[j], carry);
			t[j - 1] = t[j];
		}
		t[N - 1] = t[N] + carry;
		t[N] = top + (t[N - 1] < carry);
	}
	if (t[N] != 0 || at_least<N>(t, n))
	{
		subtract_limbs<N>(t, n);
	}
	for (int k = 0; k < N; k++)
	{
		a[k] = t[k];
	}
}

//y = y^2 + c mod n
template <int N> __device__ __forceinline__ void rho_step_limbs(uint64_t* y, uint64_t c, const uint64_t* n, uint64_t ninv)
{
	montgomery_multiply_limbs<N>(y, y, n, ninv);
	uint64_t carry = c;
	for (int k = 0; k < N; k++)
	{
		y[k] += carry;
		carry = (y[k] < carry);
	}
	if (carry != 0 || at_least<N>(y, n))
	{
		subtract_limbs<N>(y, n);
	}
}

//d = |a - b|
template <int N> __device__ __forceinline__ void difference_limbs(const uint64_t* a, const uint64_t* b, uint64_t* d)
{
	for (int k = 0; k < N; k++)
	{
		d[k] = a[k];
	}
	if (subtract_limbs<N>(d, b) != 0)
	{
		for (int k = 0; k < N; k++)
		{
			d[k] = b[k];
		}
		subtract_limbs<N>(d, a);
	}
}

//b = gcd(a, b) for odd b, by the binary algorithm. a is changed.
template <int N> __device__ void gcd_limbs(uint64_t* a, uint64_t* b)
{
	for (;;)
	{
		int k = 0;
		while (k < N && a[k] == 0)
		{
			k++;
		}
		if (k == N)
		{
			return;
		}
		shift_right_limbs(a, N, 64 * k + __ffsll((long long)a[k]) - 1);
		if (!at_least<N>(a, b))
		{
			for (int i = 0; i < N; i++)
			{
				const uint64_t t = a[i];
				a[i] = b[i];
				b[i] = t;
			}
		}
		subtract_limbs<N>(a, b);
	}
}

template <int N> __device__ __forceinline__ bool equal_limbs(const uint64_t* a, const uint64_t* b)
{
	bool same = true;
	for (int k = 0; k < N; k++)
	{
		same &= (a[k] == b[k]);
	}
	return same;
}

template <int N> __device__ __forceinline__ bool is_one(const uint64_t* a)
{
	bool one = (a[0] == 1);
	for (int k = 1; k < N; k++)
	{
		one &= (a[k] == 0);
	}
	return one;
}

//The odd primes below 2^FACTOR_TRIAL_BITS for the trial division, and their inverses modulo 2^64.
__device__ uint64_t factor_trial[2 * FACTOR_TRIAL_PRIMES];

//One thread factors one value (a warp with a walk per thread on the same value finds a factor in sqrt(32) times fewer steps, but
//with 32 times the threads). The threads of a warp only run at once while they are in the same part of the code, and a warp
//lasts as long as its slowest thread, so the work is arranged in kernels that each do one thing, on records (Factor_record) that
//hold a value as it is taken apart: k_factor_start divides out the small primes, all threads together; then k_factor_walk<N>
//walks the values of N limbs, for N = 4, 3, 2 and 1 (a value moves on to the next as its factors are taken out), each thread on
//a value of its own with the same steps between the gcds, and taking the next value when one is done, so that all threads walk
//until the values run out; and k_factor_finish gathers the factors.
//
//All prime factors of a value are below a known bound (the primes of the batch check, or the large prime bound of the side), and
//a walk finds a prime p before its cycle and tail are longer than k sqrt(p) with a probability of about 1 - exp(-k^2 / 2). A walk
//that goes on for longer than FACTOR_LIMIT_FACTOR sqrt(bound) therefore shows that the value has no such factor: it is not smooth
//(FACTOR_NOT_SMOOTH), as is one with a prime factor of 2^32 or more, which a primality test shows. The CPU is then not asked to
//look for a factor that is not there.
#define FACTOR_RHO_CONSTANTS 3 //walks with other constants, when a walk finds all prime factors in the same step
#define FACTOR_NOT_SMOOTH -2
#define FACTOR_LIMIT_FACTOR 8
#define FACTOR_STACK 4 //factors found that are not primes (several primes found in the same steps), waiting to be split: rare

//x = 2 x mod n, for x < n.
template <int N> __device__ __forceinline__ void double_mod_limbs(uint64_t* x, const uint64_t* n)
{
	uint64_t carry = 0;
	for (int k = 0; k < N; k++)
	{
		const uint64_t t = x[k];
		x[k] = (t << 1) | carry;
		carry = t >> 63;
	}
	if (carry != 0 || at_least<N>(x, n))
	{
		subtract_limbs<N>(x, n);
	}
}

//x = x + y mod n, for x, y < n.
template <int N> __device__ __forceinline__ void add_mod_limbs(uint64_t* x, const uint64_t* y, const uint64_t* n)
{
	uint64_t carry = 0;
	for (int k = 0; k < N; k++)
	{
		const uint64_t s = x[k] + y[k];
		const uint64_t c1 = (s < y[k]);
		x[k] = s + carry;
		carry = c1 + (x[k] < s);
	}
	if (carry != 0 || at_least<N>(x, n))
	{
		subtract_limbs<N>(x, n);
	}
}

//Strong probable prime to the base b (from 2 to 63), for an odd n of N limbs (the top one nonzero) that b does not divide.
template <int N> __device__ bool sprp_limbs(const uint64_t* n, int b)
{
	const uint64_t ninv = montgomery_inverse64(n[0]);
	//one = 2^(64 N) mod n, by doubling 2^(bits - 1) < n.
	const int top = 63 - __clzll((long long)n[N - 1]);
	uint64_t one[N], minus_one[N], x[N], d[N], t[N];
	for (int k = 0; k < N; k++)
	{
		one[k] = 0;
	}
	one[N - 1] = 1ULL << top;
	for (int i = 64 * (N - 1) + top; i < 64 * N; i++)
	{
		double_mod_limbs<N>(one, n);
	}
	for (int k = 0; k < N; k++)
	{
		minus_one[k] = n[k];
		d[k] = n[k];
	}
	subtract_limbs<N>(minus_one, one);
	//n - 1 = d 2^s
	d[0] -= 1; //n is odd
	int s = 0;
	while (d[s / 64] == 0)
	{
		s += 64;
	}
	s += __ffsll((long long)d[s / 64]) - 1;
	const int dn = shift_right_limbs(d, N, s);
	const int d_top = 64 * (dn - 1) + 63 - __clzll((long long)d[dn - 1]);
	for (int k = 0; k < N; k++)
	{
		x[k] = one[k];
	}
	for (int i = d_top; i >= 0; i--)
	{
		montgomery_multiply_limbs<N>(x, x, n, ninv);
		if ((d[i / 64] >> (i % 64)) & 1)
		{
			//x *= b, by doubling and adding from the top bit of b down.
			for (int k = 0; k < N; k++)
			{
				t[k] = x[k];
			}
			for (int bit = 4 - (b < 32) - (b < 16) - (b < 8) - (b < 4); bit >= 0; bit--)
			{
				double_mod_limbs<N>(x, n);
				if ((b >> bit) & 1)
				{
					add_mod_limbs<N>(x, t, n);
				}
			}
		}
	}
	if (equal_limbs<N>(x, one) || equal_limbs<N>(x, minus_one))
	{
		return true;
	}
	for (int i = 1; i < s; i++)
	{
		montgomery_multiply_limbs<N>(x, x, n, ninv);
		if (equal_limbs<N>(x, minus_one))
		{
			return true;
		}
	}
	return false;
}

//Whether an odd n of N limbs with no prime factor below 2^16 is a prime: a strong probable prime to the bases 2, 3, 5 and 7, and
//for one limb to the primes up to 37 (which leaves no composite below 2^64). Almost every composite fails the first.
template <int N> __device__ bool is_prime_limbs(const uint64_t* n)
{
	const int bases[12] = { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
	for (int k = 0; k < ((N == 1) ? 12 : 4); k++)
	{
		if (!sprp_limbs<N>(n, bases[k]))
		{
			return false;
		}
	}
	return true;
}

//A value being factored: what is left of it (x, of n limbs, odd and without primes below 2^FACTOR_TRIAL_BITS after
//k_factor_start, and composite or of more than 32 bits while it is being split), the factors found, and the composite factors
//found that are still to be split.
struct Factor_record
{
	uint64_t x[FACTOR_LIMBS];
	int n;
	int count;
	int status; //0 while it is being factored, 1 when done, or the result if negative
	int stacked;
	uint64_t f[FACTOR_MAX];
	uint64_t stack[FACTOR_STACK][FACTOR_LIMBS];
	int stack_n[FACTOR_STACK];
};

__device__ __forceinline__ void record_emit(Factor_record& L, uint64_t p)
{
	if (L.count >= FACTOR_MAX)
	{
		L.status = -1;
		return;
	}
	L.f[L.count++] = p;
}

//Whether a number of one limb without prime factors below 2^FACTOR_TRIAL_BITS is a prime (or 1) of at most max_prime (which is
//at least 2^32 - 1): a prime factor of a value, then.
__device__ __forceinline__ bool part_is_prime(uint64_t x, uint64_t max_prime)
{
	if (x < (1ULL << (2 * FACTOR_TRIAL_BITS)))
	{
		return true;
	}
	if (x < (1ULL << 32))
	{
		return is_odd_prime32(x);
	}
	return x <= max_prime && is_prime_limbs<1>(&x);
}

//After x changed: while it is 1 or a prime of at most max_prime, it is done, and the next composite is taken from the stack,
//until a composite, or a number of more than max_prime, is in x, or nothing is left.
__device__ void record_settle(Factor_record& L, uint64_t max_prime)
{
	while (L.status == 0 && L.n <= 1 && part_is_prime(L.x[0], max_prime))
	{
		if (L.n == 1 && L.x[0] > 1)
		{
			record_emit(L, L.x[0]);
		}
		if (L.stacked == 0)
		{
			L.status = (L.status == 0) ? 1 : L.status;
			return;
		}
		L.stacked--;
		for (int k = 0; k < FACTOR_LIMBS; k++)
		{
			L.x[k] = L.stack[L.stacked][k];
		}
		L.n = L.stack_n[L.stacked];
	}
}

//The factor g (N limbs) of x was found: x / g replaces x, and g is a prime factor if it is a prime of at most max_prime, and
//otherwise goes on the stack.
template <int N> __device__ void record_split(Factor_record& L, const uint64_t* g, uint64_t max_prime)
{
	uint64_t d[FACTOR_LIMBS] = { 0, 0, 0, 0 };
	int dn = 0;
	for (int k = 0; k < N; k++)
	{
		d[k] = g[k];
		dn = (g[k] != 0) ? k + 1 : dn;
	}
	L.n = divide_exact_limbs(L.x, L.n, d, dn);
	if (dn == 1 && part_is_prime(d[0], max_prime))
	{
		record_emit(L, d[0]);
	}
	else if (L.stacked < FACTOR_STACK)
	{
		for (int k = 0; k < FACTOR_LIMBS; k++)
		{
			L.stack[L.stacked][k] = d[k];
		}
		L.stack_n[L.stacked] = dn;
		L.stacked++;
	}
	else
	{
		L.status = -1;
	}
	record_settle(L, max_prime);
}

//The arithmetic of a walk modulo n of N limbs: one limb with the 64-bit functions.
template <int N> __device__ __forceinline__ void walk_step(uint64_t* y, const uint64_t* x0, uint64_t* q, uint64_t c, const uint64_t* n, uint64_t ninv)
{
	if (N == 1)
	{
		y[0] = rho_step64(y[0], c, n[0], ninv);
		q[0] = montgomery_multiply64(q[0], (x0[0] > y[0]) ? x0[0] - y[0] : y[0] - x0[0], n[0], ninv);
	}
	else if (N == 2)
	{
		//Two limbs in registers: the same numbers as with the functions for N limbs.
		uint64_t ylo = y[0], yhi = y[1];
		montgomery_square128(ylo, yhi, n[0], n[1], ninv);
		const uint64_t sum = ylo + c;
		const uint64_t carry = (sum < c);
		ylo = sum;
		yhi += carry;
		reduce_once128(ylo, yhi, (uint64_t)(yhi < carry), n[0], n[1]);
		y[0] = ylo;
		y[1] = yhi;
		uint64_t dlo, dhi;
		if (x0[1] > yhi || (x0[1] == yhi && x0[0] >= ylo))
		{
			dlo = x0[0] - ylo;
			dhi = x0[1] - yhi - (x0[0] < ylo);
		}
		else
		{
			dlo = ylo - x0[0];
			dhi = yhi - x0[1] - (ylo < x0[0]);
		}
		uint64_t qlo = q[0], qhi = q[1];
		montgomery_multiply128(qlo, qhi, dlo, dhi, n[0], n[1], ninv);
		q[0] = qlo;
		q[1] = qhi;
	}
	else
	{
		uint64_t d[N];
		rho_step_limbs<N>(y, c, n, ninv);
		difference_limbs<N>(x0, y, d);
		montgomery_multiply_limbs<N>(q, d, n, ninv);
	}
}

//g = gcd(|a - b|, n) if b is not NULL, else gcd(a, n): n for a = 0 (or a = b).
template <int N> __device__ __forceinline__ void walk_gcd(const uint64_t* a, const uint64_t* b, const uint64_t* n, uint64_t* g)
{
	if (N == 1)
	{
		const uint64_t v = (b == NULL) ? a[0] : ((a[0] > b[0]) ? a[0] - b[0] : b[0] - a[0]);
		g[0] = gcd64(v, n[0]);
	}
	else if (N == 2)
	{
		uint64_t dlo = a[0], dhi = a[1];
		if (b != NULL)
		{
			if (a[1] > b[1] || (a[1] == b[1] && a[0] >= b[0]))
			{
				dlo = a[0] - b[0];
				dhi = a[1] - b[1] - (a[0] < b[0]);
			}
			else
			{
				dlo = b[0] - a[0];
				dhi = b[1] - a[1] - (b[0] < a[0]);
			}
		}
		gcd128_odd(dlo, dhi, n[0], n[1], g[0], g[1]);
	}
	else
	{
		uint64_t d[N];
		if (b == NULL)
		{
			for (int k = 0; k < N; k++)
			{
				d[k] = a[k];
			}
		}
		else
		{
			difference_limbs<N>(a, b, d);
		}
		for (int k = 0; k < N; k++)
		{
			g[k] = n[k];
		}
		gcd_limbs<N>(d, g);
	}
}

//The state of the walk of a thread: Pollard-Brent rho, y -> y^2 + c from y = 2, compared with the y at the last power of two of
//steps (x0), the differences multiplied into q, and a gcd every RHO_GCD_INTERVAL steps. A cycle of length up to mark = 2^k is
//found within the steps up to 2 mark, once the tail is at most mark, so a walk of 2 limit steps without a factor ends it.
template <int N> struct Walk
{
	uint64_t n[N], y[N], x0[N], q[N];
	uint64_t ninv, c, steps, mark;

	__device__ __forceinline__ void Start(const uint64_t* value, uint64_t constant)
	{
		for (int k = 0; k < N; k++)
		{
			n[k] = value[k];
			y[k] = x0[k] = q[k] = 0;
		}
		ninv = montgomery_inverse64(n[0]);
		y[0] = x0[0] = 2;
		q[0] = 1;
		c = constant;
		steps = 0;
		mark = 1;
	}

	//RHO_GCD_INTERVAL steps, and then g = gcd(q, n): 1 if no factor was found. If it is n (several factors in these steps, or
	//q became 0), the steps are taken again from where they started, with a gcd after each: g is then n only if all prime
	//factors were found in the same step (or 1, which cannot be), and the walk needs another constant.
	__device__ void Block(uint64_t* g)
	{
		uint64_t saved_y[N], saved_x0[N];
		for (int k = 0; k < N; k++)
		{
			saved_y[k] = y[k];
			saved_x0[k] = x0[k];
		}
		const uint64_t saved_steps = steps, saved_mark = mark;
		for (int i = 0; i < RHO_GCD_INTERVAL; i++)
		{
			walk_step<N>(y, x0, q, c, n, ninv);
			steps++;
			if (steps == mark)
			{
				for (int k = 0; k < N; k++)
				{
					x0[k] = y[k];
				}
				mark *= 2;
			}
		}
		walk_gcd<N>(q, NULL, n, g);
		if (!equal_limbs<N>(g, n))
		{
			return;
		}
		for (int k = 0; k < N; k++)
		{
			y[k] = saved_y[k];
			x0[k] = saved_x0[k];
			g[k] = 0;
		}
		g[0] = 1;
		steps = saved_steps;
		mark = saved_mark;
		uint64_t unused[N];
		for (int k = 0; k < N; k++)
		{
			unused[k] = 0;
		}
		unused[0] = 1;
		for (int i = 0; i < RHO_GCD_INTERVAL && is_one<N>(g); i++)
		{
			walk_step<N>(y, x0, unused, c, n, ninv);
			walk_gcd<N>(x0, y, n, g);
			steps++;
			if (steps == mark)
			{
				for (int k = 0; k < N; k++)
				{
					x0[k] = y[k];
				}
				mark *= 2;
			}
		}
		if (is_one<N>(g))
		{
			for (int k = 0; k < N; k++)
			{
				g[k] = n[k];
			}
		}
	}
};

//The records of the values to factor: record j is value list[j] without its large primes (lp, two per value, or none), with
//its twos and its odd primes below 2^FACTOR_TRIAL_BITS divided out, by all threads together, until what is left is 1 or less than
//the square of the next prime (a prime). Rho does badly on values with many small primes, and what it then splits has few
//factors, each found in at least 2^6 steps. A value that is left as a prime of 2^32 or more is not smooth. Records beyond
//capacity are not set up (their values are left to the CPU).
__global__ void k_factor_start(const uint32_t* __restrict__ list, const uint32_t* __restrict__ list_count, const uint64_t* __restrict__ values, size_t stride,
	const uint32_t* __restrict__ size, const uint64_t* __restrict__ lp, Factor_record* __restrict__ records, uint32_t capacity, uint64_t max_prime)
{
	const uint32_t count = (*list_count < capacity) ? *list_count : capacity;
	for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x)
	{
		const uint32_t i = list[j];
		Factor_record L;
		L.n = (int)size[i];
		L.count = 0;
		L.stacked = 0;
		L.status = (L.n == 0 || L.n > FACTOR_LIMBS) ? -1 : 0;
		for (int k = 0; k < FACTOR_LIMBS; k++)
		{
			L.x[k] = (L.status == 0 && k < L.n) ? values[(size_t)i * stride + k] : 0;
		}
		if (L.status == 0)
		{
			for (int k = 0; k < 2; k++)
			{
				const uint64_t p = (lp != NULL) ? lp[2 * (size_t)i + k] : 0;
				if (p > 1)
				{
					L.n = divide_exact(L.x, L.n, p);
				}
			}
			int twos = 0;
			while (L.x[twos / 64] == 0)
			{
				twos += 64;
			}
			twos += __ffsll((long long)L.x[twos / 64]) - 1;
			if (twos > FACTOR_MAX)
			{
				L.status = -1;
			}
			else
			{
				for (int k = 0; k < twos; k++)
				{
					L.f[L.count++] = 2;
				}
				if (twos > 0)
				{
					L.n = shift_right_limbs(L.x, L.n, twos);
				}
			}
		}
		for (int k = 0; k < FACTOR_TRIAL_PRIMES; k++)
		{
			const uint64_t p = factor_trial[2 * k], inverse = factor_trial[2 * k + 1];
			if (L.status != 0 || (L.n == 1 && L.x[0] < p * p))
			{
				continue;
			}
			while (L.status == 0 && divisible(L.x, L.n, p, inverse))
			{
				record_emit(L, p);
				L.n = divide_exact(L.x, L.n, p);
			}
		}
		record_settle(L, max_prime);
		if (L.status == 0 && (L.n > 1 || L.x[0] >= (1ULL << 32)))
		{
			const bool prime = (L.n == 1) ? is_prime_limbs<1>(L.x) : ((L.n == 2) ? is_prime_limbs<2>(L.x) : ((L.n == 3) ? is_prime_limbs<3>(L.x) : is_prime_limbs<4>(L.x)));
			if (prime)
			{
				L.status = FACTOR_NOT_SMOOTH;
			}
		}
		records[j] = L;
	}
}

#define FACTOR_THREADS 32 //threads in a block of the walks: a warp, so that the values are spread over the GPU
#define FACTOR_VALUES_PER_THREAD 2 //the walks use a thread for this many values (but at least FACTOR_MIN_THREADS), so that most
#define FACTOR_MIN_THREADS 256 //of them are busy until the values run out; the others of the launch return at once

//The walks of the records whose value has N limbs: each thread takes the next such record (next counts those taken), walks until
//the value has fewer limbs or is factored, and takes another. A walk of 2 limit steps without a factor shows that the value is
//not smooth (see above), as does a primality test when a walk has gone a quarter of the way.
template <int N> __global__ void __launch_bounds__(FACTOR_THREADS) k_factor_walk(Factor_record* __restrict__ records, const uint32_t* __restrict__ list_count,
	uint32_t capacity, uint32_t* __restrict__ next, uint64_t limit, uint64_t max_prime)
{
	const uint32_t count = (*list_count < capacity) ? *list_count : capacity;
	const uint32_t wanted = count / FACTOR_VALUES_PER_THREAD;
	if (blockIdx.x * blockDim.x + threadIdx.x >= ((wanted > FACTOR_MIN_THREADS) ? wanted : FACTOR_MIN_THREADS))
	{
		return;
	}
	Factor_record L;
	Walk<N> walk;
	uint32_t j = 0;
	bool have = false, tested = false;
	for (;;)
	{
		if (!have)
		{
			j = atomicAdd(next, 1u);
			if (j >= count)
			{
				break;
			}
			if (records[j].status != 0 || records[j].n != N)
			{
				continue;
			}
			L = records[j];
			walk.Start(L.x, 1);
			have = true;
			tested = false;
		}
		uint64_t g[N];
		walk.Block(g);
		if (is_one<N>(g))
		{
			if (walk.steps >= 2 * limit)
			{
				L.status = FACTOR_NOT_SMOOTH;
			}
			else if (!tested && walk.steps >= limit / 2)
			{
				tested = true;
				if (is_prime_limbs<N>(walk.n))
				{
					L.status = FACTOR_NOT_SMOOTH;
				}
			}
		}
		else if (equal_limbs<N>(g, walk.n))
		{
			//All prime factors in the same step: a walk with another constant. Unless the value is a prime (one a little above
			//the bound, left by a split, whose own cycle closes before the walk is long enough for the test above): not smooth.
			if (!tested)
			{
				tested = true;
				if (is_prime_limbs<N>(walk.n))
				{
					L.status = FACTOR_NOT_SMOOTH;
				}
			}
			if (L.status != 0)
			{
			}
			else if (walk.c >= FACTOR_RHO_CONSTANTS)
			{
				L.status = -1;
			}
			else
			{
				walk.Start(L.x, walk.c + 1);
			}
		}
		else
		{
			record_split<N>(L, g, max_prime);
			if (L.status == 0 && L.n == N)
			{
				walk.Start(L.x, 1);
				tested = false;
			}
		}
		if (L.status != 0 || L.n != N)
		{
			records[j] = L;
			have = false;
		}
	}
}

//k_factor_walk with a warp per record: lane 0 keeps the record, all 32 lanes walk what is left of its value (x) with the constants
//lane + 1 (+ 32 after a walk that finds all prime factors in the same step, up to FACTOR_WARP_CONSTANTS rounds), and the first lane to
//find a factor gives it to lane 0, which splits it off (record_split) and hands the new x to all lanes. As with k_rho_warp, the first
//of 32 walks needs far fewer steps than one walk, and the GPU is kept busy. The factors found are the same primes in any order
//(k_factor_finish sorts them). A value that is a prime above max_prime is not smooth (tested by lane 0 when the walks find all
//factors in the same step, or when they have gone limit / 2 steps), as is one whose walks go 2 limit steps without a factor; one
//whose walks all run out of constants is left to the CPU (-1). Launch with blocks of 32 threads, one warp each.
#define FACTOR_WARP_CONSTANTS 3
template <int N, int LANES> __global__ void __launch_bounds__(32) k_factor_walk_warp(Factor_record* __restrict__ records, const uint32_t* __restrict__ list_count,
	uint32_t capacity, uint32_t* __restrict__ next, uint64_t limit, uint64_t max_prime)
{
	const uint32_t count = (*list_count < capacity) ? *list_count : capacity;
	const cg::thread_block_tile<LANES> tile = cg::tiled_partition<LANES>(cg::this_thread_block());
	const int lane = (int)tile.thread_rank();
	Factor_record L; //in lane 0
	for (;;)
	{
		uint32_t j = 0;
		int take = 0;
		if (lane == 0)
		{
			j = atomicAdd(next, 1u);
			take = (j >= count) ? -1 : ((records[j].status == 0 && records[j].n == N) ? 1 : 0);
		}
		j = tile.shfl(j, 0);
		take = tile.shfl(take, 0);
		if (take < 0)
		{
			return;
		}
		if (take == 0)
		{
			continue;
		}
		if (lane == 0)
		{
			L = records[j];
		}
		uint64_t x[N];
		for (int k = 0; k < N; k++)
		{
			x[k] = records[j].x[k];
		}
		bool tested = false; //(lane 0)
		Walk<N> walk;
		uint64_t constant = 1 + (uint64_t)lane;
		walk.Start(x, constant);
		bool active = true;
		for (;;)
		{
			uint64_t g[N];
			for (int k = 0; k < N; k++)
			{
				g[k] = 0;
			}
			bool hit = false, whole = false;
			if (active)
			{
				walk.Block(g);
				if (is_one<N>(g))
				{
					active = walk.steps < 2 * limit;
				}
				else if (equal_limbs<N>(g, walk.n))
				{
					whole = true;
					constant += LANES;
					active = constant <= LANES * (uint64_t)FACTOR_WARP_CONSTANTS;
					if (active)
					{
						walk.Start(x, constant);
					}
				}
				else
				{
					hit = true;
				}
			}
			const unsigned int hits = tile.ballot(hit);
			const bool any_whole = tile.any(whole);
			const bool any_active = tile.any(active);
			const uint64_t steps0 = tile.shfl(walk.steps, 0);
			//The status of the record after this block of steps, set by lane 0 and given to all lanes.
			int status = 0, n_new = N;
			if (hits != 0)
			{
				const int found = __ffs((int)hits) - 1;
				uint64_t f[N];
				for (int k = 0; k < N; k++)
				{
					f[k] = tile.shfl(g[k], found);
				}
				if (lane == 0)
				{
					record_split<N>(L, f, max_prime);
					status = L.status;
					n_new = L.n;
				}
			}
			else if (lane == 0)
			{
				if ((any_whole || steps0 >= limit / 2) && !tested)
				{
					tested = true;
					if (is_prime_limbs<N>(x))
					{
						L.status = FACTOR_NOT_SMOOTH;
					}
				}
				if (L.status == 0 && !any_active)
				{
					//2 limit steps without a factor, or no constants left.
					L.status = (steps0 >= 2 * limit) ? FACTOR_NOT_SMOOTH : -1;
				}
				status = L.status;
				n_new = L.n;
			}
			status = tile.shfl(status, 0);
			n_new = tile.shfl(n_new, 0);
			if (status != 0 || n_new != N)
			{
				if (lane == 0)
				{
					records[j] = L;
				}
				break;
			}
			if (hits != 0)
			{
				//The new x for all lanes, and new walks.
				for (int k = 0; k < N; k++)
				{
					uint64_t v = 0;
					if (lane == 0)
					{
						v = L.x[k];
					}
					x[k] = tile.shfl(v, 0);
				}
				tested = false;
				constant = 1 + (uint64_t)lane;
				walk.Start(x, constant);
				active = true;
			}
		}
	}
}

#define RHO_WALK_LIMIT (1 << 20) //the cycle length up to which k_rho looks for a factor, as RHO_MAX_ITERATIONS in Smooth_factor.cpp
//(twice that with two limbs, where the primes have up to 34 bits)

//Pollard rho on the cofactors that k_classify listed (odd composites of N limbs: N = 1 for those of up to 63 bits, 2 for the
//larger ones): each thread takes the next of them (next counts those taken), walks until it finds a factor, and takes another,
//as k_factor_walk. The two factors are then checked as large primes (check_two_primes). A cofactor that the walks do not split
//stays LEAF_TINYQS, for the CPU.
template <int N> __global__ void __launch_bounds__(FACTOR_THREADS) k_rho(const uint64_t* __restrict__ c, size_t stride, const uint32_t* __restrict__ rho_list,
	const uint32_t* __restrict__ rho_count, uint32_t* __restrict__ next, Leaf_check check, unsigned char* __restrict__ result, uint64_t* __restrict__ lp)
{
	const uint32_t count = *rho_count;
	const uint32_t wanted = count / FACTOR_VALUES_PER_THREAD;
	if (blockIdx.x * blockDim.x + threadIdx.x >= ((wanted > FACTOR_MIN_THREADS) ? wanted : FACTOR_MIN_THREADS))
	{
		return;
	}
	Walk<N> walk;
	uint32_t i = 0;
	bool have = false;
	for (;;)
	{
		if (!have)
		{
			const uint32_t j = atomicAdd(next, 1u);
			if (j >= count)
			{
				break;
			}
			i = rho_list[j];
			uint64_t n[N];
			for (int k = 0; k < N; k++)
			{
				n[k] = c[(size_t)i * stride + k];
			}
			walk.Start(n, 1); //(a cofactor of exactly 64 bits has a zero top limb here, which the walk allows)
			have = true;
		}
		uint64_t g[N];
		walk.Block(g);
		if (is_one<N>(g))
		{
			have = walk.steps < 2 * (uint64_t)RHO_WALK_LIMIT * N;
		}
		else if (equal_limbs<N>(g, walk.n))
		{
			//All prime factors in the same step: a walk with another constant.
			have = walk.c < FACTOR_RHO_CONSTANTS;
			if (have)
			{
				uint64_t n[N];
				for (int k = 0; k < N; k++)
				{
					n[k] = walk.n[k];
				}
				walk.Start(n, walk.c + 1);
			}
		}
		else
		{
			//The two factors must both be large primes, of one limb.
			uint64_t primes[2] = { 0, 0 };
			unsigned char r = LEAF_NOT_SMOOTH;
			if (N == 1)
			{
				r = check_two_primes(g[0], walk.n[0] / g[0], check, primes);
			}
			else
			{
				uint64_t d[FACTOR_LIMBS] = { 0, 0, 0, 0 }, q[FACTOR_LIMBS] = { 0, 0, 0, 0 };
				int dn = 0;
				for (int k = 0; k < N; k++)
				{
					d[k] = g[k];
					q[k] = walk.n[k];
					dn = (g[k] != 0) ? k + 1 : dn;
				}
				const int qn = divide_exact_limbs(q, N, d, dn);
				if (dn == 1 && qn == 1)
				{
					r = check_two_primes(d[0], q[0], check, primes);
				}
			}
			result[i] = r;
			lp[2 * (size_t)i] = primes[0];
			lp[2 * (size_t)i + 1] = primes[1];
			have = false;
		}
	}
}

//k_rho with a warp per cofactor: its 32 lanes walk the same cofactor with the constants lane + 1 (a lane whose walk finds all
//prime factors in the same step goes on with its constant + 32, up to RHO_WARP_CONSTANTS rounds), and the first lane to find a
//factor ends the walks of the cofactor. One walk takes some 2^15 to 2^17 steps of dependent products, so k_rho ran few long chains
//on an almost idle GPU; the first of 32 walks needs about a sixth of the steps, and the GPU is kept busy. The cofactors have two
//prime factors (both above the factor base bound), so any factor gives the same two primes as k_rho; a cofactor that no walk splits
//within the step limit stays LEAF_TINYQS for the CPU, as before. Launch with blocks of 32 threads, one warp each.
#define RHO_WARP_CONSTANTS 3
template <int N, int LANES> __global__ void __launch_bounds__(32) k_rho_warp(const uint64_t* __restrict__ c, size_t stride, const uint32_t* __restrict__ rho_list,
	const uint32_t* __restrict__ rho_count, uint32_t* __restrict__ next, Leaf_check check, unsigned char* __restrict__ result, uint64_t* __restrict__ lp)
{
	const uint32_t count = *rho_count;
	const cg::thread_block_tile<LANES> tile = cg::tiled_partition<LANES>(cg::this_thread_block());
	const int lane = (int)tile.thread_rank();
	for (;;)
	{
		uint32_t j = 0;
		if (lane == 0)
		{
			j = atomicAdd(next, 1u);
		}
		j = tile.shfl(j, 0);
		if (j >= count)
		{
			return;
		}
		const uint32_t i = rho_list[j];
		uint64_t n[N];
		for (int k = 0; k < N; k++)
		{
			n[k] = c[(size_t)i * stride + k];
		}
		Walk<N> walk;
		uint64_t constant = 1 + (uint64_t)lane;
		walk.Start(n, constant); //(a cofactor of exactly 64 bits has a zero top limb here, which the walk allows)
		bool active = true;
		uint64_t g[N];
		for (int k = 0; k < N; k++)
		{
			g[k] = 0;
		}
		int found = -1;
		for (;;)
		{
			bool hit = false;
			if (active)
			{
				walk.Block(g);
				if (is_one<N>(g))
				{
					active = walk.steps < 2 * (uint64_t)RHO_WALK_LIMIT * N;
				}
				else if (equal_limbs<N>(g, walk.n))
				{
					constant += LANES;
					active = constant <= LANES * (uint64_t)RHO_WARP_CONSTANTS;
					if (active)
					{
						walk.Start(n, constant);
					}
				}
				else
				{
					hit = true;
				}
			}
			const unsigned int hits = tile.ballot(hit);
			if (hits != 0)
			{
				found = __ffs((int)hits) - 1;
				break;
			}
			if (!tile.any(active))
			{
				break;
			}
		}
		if (found < 0)
		{
			continue;
		}
		uint64_t f[N];
		for (int k = 0; k < N; k++)
		{
			f[k] = tile.shfl(g[k], found);
		}
		if (lane != 0)
		{
			continue;
		}
		//The two factors must both be large primes, of one limb.
		uint64_t primes[2] = { 0, 0 };
		unsigned char r = LEAF_NOT_SMOOTH;
		if (N == 1)
		{
			r = check_two_primes(f[0], n[0] / f[0], check, primes);
		}
		else
		{
			uint64_t d[FACTOR_LIMBS] = { 0, 0, 0, 0 }, q[FACTOR_LIMBS] = { 0, 0, 0, 0 };
			int dn = 0;
			for (int k = 0; k < N; k++)
			{
				d[k] = f[k];
				q[k] = n[k];
				dn = (f[k] != 0) ? k + 1 : dn;
			}
			const int qn = divide_exact_limbs(q, N, d, dn);
			if (dn == 1 && qn == 1)
			{
				r = check_two_primes(d[0], q[0], check, primes);
			}
		}
		result[i] = r;
		lp[2 * (size_t)i] = primes[0];
		lp[2 * (size_t)i + 1] = primes[1];
	}
}

//Lanes per value of k_rho_warp and k_factor_walk_warp (8, 16 or 32; NFS_RHO_LANES, NFS_FACTOR_LANES): fewer walks of a value take more
//steps until the first finds a factor, but less work in all (about sqrt(lanes) times one walk), and a warp then walks several values.
static int env_lanes(const char* name, int fallback)
{
	const char* v = getenv(name);
	const int x = (v != NULL) ? atoi(v) : fallback;
	return (x == 8 || x == 16 || x == 32) ? x : fallback;
}
static int rho_lanes()
{
	static const int lanes = env_lanes("NFS_RHO_LANES", 32);
	return lanes;
}
static int factor_lanes()
{
	static const int lanes = env_lanes("NFS_FACTOR_LANES", 32);
	return lanes;
}
template <int N> static void launch_rho_warp(int lanes, unsigned int blocks, cudaStream_t stream, const uint64_t* c, size_t stride, const uint32_t* rho_list,
	const uint32_t* rho_count, uint32_t* next, Leaf_check check, unsigned char* result, uint64_t* lp)
{
	if (lanes == 8)
	{
		k_rho_warp<N, 8><<<blocks, 32, 0, stream>>>(c, stride, rho_list, rho_count, next, check, result, lp);
	}
	else if (lanes == 16)
	{
		k_rho_warp<N, 16><<<blocks, 32, 0, stream>>>(c, stride, rho_list, rho_count, next, check, result, lp);
	}
	else
	{
		k_rho_warp<N, 32><<<blocks, 32, 0, stream>>>(c, stride, rho_list, rho_count, next, check, result, lp);
	}
}
template <int N> static void launch_factor_walk_warp(int lanes, unsigned int blocks, cudaStream_t stream, Factor_record* records, const uint32_t* list_count,
	uint32_t capacity, uint32_t* next, uint64_t limit, uint64_t max_prime)
{
	if (lanes == 8)
	{
		k_factor_walk_warp<N, 8><<<blocks, 32, 0, stream>>>(records, list_count, capacity, next, limit, max_prime);
	}
	else if (lanes == 16)
	{
		k_factor_walk_warp<N, 16><<<blocks, 32, 0, stream>>>(records, list_count, capacity, next, limit, max_prime);
	}
	else
	{
		k_factor_walk_warp<N, 32><<<blocks, 32, 0, stream>>>(records, list_count, capacity, next, limit, max_prime);
	}
}

//ECM (Lenstra's elliptic curve method) for the cofactors of two limbs that k_classify lists for rho (rho_list2): odd composites of
//64 to 128 bits whose prime factors are all above the factor base bound, so two of them for a large prime bound of up to 2^lpb with
//mfb <= 2 lpb. With large primes of 35 to 38 bits rho needs 2^17 to 2^19 dependent steps for a cofactor, and k_rho_warp took most
//of the time of the GPU (44 % of its kernel time for lpb 38). A curve costs a few thousand products, and the curves of the lanes
//are independent work, where the walks of k_rho_warp repeat each other's. Any factor splits the cofactor into the same two primes,
//so the relations are the ones rho finds; a cofactor that no curve splits stays LEAF_TINYQS, for the CPU, as before.
//The curves: Montgomery curves B y^2 = x^3 + A x^2 + x with Suyama's parametrization (sigma = ECM_SIGMA0 + lane + lanes round,
//12 divides the group order), x-only arithmetic in projective coordinates with (A + 2) / 4 as a fraction, so that no inverse is
//needed. Stage 1: the Montgomery ladder with k = the product of the prime powers up to B1. Stage 2: the standard continuation up
//to B2 with giant steps of ECM_D: a prime q = m ECM_D +- j (j coprime to ECM_D, below ECM_D / 2) is found by
//X(m D Q) Z(j Q) - X(j Q) Z(m D Q), multiplied into an accumulator for the m and j where m D - j or m D + j is a prime in (B1, B2].
#define ECM_D 60
#define ECM_BABIES 8 //1, 7, 11, 13, 17, 19, 23, 29
#define ECM_SIGMA0 6
#define ECM_K_WORDS 128 //the bits of k, up to 4096 (B1 up to about 2800)
#define ECM_PLAN_HEADER 4 //k bits, first and last giant step, rounds; then k (ECM_K_WORDS), then a byte per giant step

struct Ecm_num
{
	uint64_t lo, hi;
};

struct Ecm_point
{
	Ecm_num x, z;
};

//Arithmetic modulo an odd n of up to two limbs, in Montgomery form with R = 2^128 (the functions of k_rho for two limbs).
struct Ecm_mod
{
	uint64_t nlo, nhi, ninv;

	__device__ __forceinline__ Ecm_num mul(Ecm_num a, const Ecm_num& b) const
	{
		montgomery_multiply128(a.lo, a.hi, b.lo, b.hi, nlo, nhi, ninv);
		return a;
	}
	__device__ __forceinline__ Ecm_num sqr(Ecm_num a) const
	{
		montgomery_square128(a.lo, a.hi, nlo, nhi, ninv);
		return a;
	}
	__device__ __forceinline__ Ecm_num add(const Ecm_num& a, const Ecm_num& b) const
	{
		uint64_t lo = a.lo + b.lo;
		const uint64_t c = (lo < a.lo);
		const uint64_t t = a.hi + b.hi;
		uint64_t carry = (t < a.hi);
		uint64_t hi = t + c;
		carry |= (hi < t);
		reduce_once128(lo, hi, carry, nlo, nhi);
		return Ecm_num{ lo, hi };
	}
	__device__ __forceinline__ Ecm_num sub(const Ecm_num& a, const Ecm_num& b) const
	{
		uint64_t lo = a.lo - b.lo;
		const uint64_t borrow = (a.lo < b.lo);
		uint64_t hi = a.hi - b.hi - borrow;
		if (a.hi < b.hi || (a.hi == b.hi && borrow))
		{
			const uint64_t l2 = lo + nlo;
			hi += nhi + (l2 < lo);
			lo = l2;
		}
		return Ecm_num{ lo, hi };
	}
	//2 P, with a24 = (A + 2) / 4 = a24n / a24d.
	__device__ __forceinline__ Ecm_point dbl(const Ecm_point& p, const Ecm_num& a24n, const Ecm_num& a24d) const
	{
		const Ecm_num t1 = sqr(add(p.x, p.z));
		const Ecm_num t2 = sqr(sub(p.x, p.z));
		const Ecm_num t3 = sub(t1, t2);
		const Ecm_num w = mul(t2, a24d);
		return Ecm_point{ mul(w, t1), mul(t3, add(w, mul(t3, a24n))) };
	}
	//P + Q, with d = P - Q.
	__device__ __forceinline__ Ecm_point dadd(const Ecm_point& p, const Ecm_point& q, const Ecm_point& d) const
	{
		const Ecm_num a = mul(sub(p.x, p.z), add(q.x, q.z));
		const Ecm_num b = mul(add(p.x, p.z), sub(q.x, q.z));
		return Ecm_point{ mul(d.z, sqr(add(a, b))), mul(d.x, sqr(sub(a, b))) };
	}
	__device__ __forceinline__ Ecm_num gcd_n(const Ecm_num& a) const
	{
		Ecm_num g;
		gcd128_odd(a.lo, a.hi, nlo, nhi, g.lo, g.hi);
		return g;
	}
	__device__ __forceinline__ bool nontrivial(const Ecm_num& g) const
	{
		return !(g.hi == 0 && g.lo == 1) && !(g.lo == nlo && g.hi == nhi);
	}
};

//One curve on n (with r2 = R^2 mod n, one = R mod n): a nontrivial factor of n, or 1 or n.
__device__ Ecm_num ecm_curve(const Ecm_mod& m, const Ecm_num& r2, const Ecm_num& one, uint64_t sigma, const uint32_t* __restrict__ plan)
{
	const int k_bits = (int)plan[0], m_first = (int)plan[1], m_last = (int)plan[2];
	const uint32_t* __restrict__ k = plan + ECM_PLAN_HEADER;
	const unsigned char* __restrict__ pairs = (const unsigned char*)(plan + ECM_PLAN_HEADER + ECM_K_WORDS);

	//Suyama: u = sigma^2 - 5, v = 4 sigma, P = (u^3 : v^3), (A + 2) / 4 = (v - u)^3 (3 u + v) / (16 u^3 v).
	const uint64_t u = sigma * sigma - 5, v = 4 * sigma;
	const Ecm_num U = m.mul(Ecm_num{ u, 0 }, r2), V = m.mul(Ecm_num{ v, 0 }, r2);
	const Ecm_num U3 = m.mul(m.sqr(U), U);
	const Ecm_point P{ U3, m.mul(m.sqr(V), V) };
	const Ecm_num vu = m.sub(V, U);
	const Ecm_num a24n = m.mul(m.mul(m.sqr(vu), vu), m.mul(Ecm_num{ 3 * u + v, 0 }, r2));
	Ecm_num a24d = m.mul(U3, V);
	for (int i = 0; i < 4; i++)
	{
		a24d = m.add(a24d, a24d);
	}

	//Stage 1: the ladder (R1 - R0 = P throughout), from the top bit of k.
	Ecm_point R0 = P, R1 = m.dbl(P, a24n, a24d);
	for (int i = k_bits - 2; i >= 0; i--)
	{
		const bool bit = (__ldg(k + (i >> 5)) >> (i & 31)) & 1;
		if (bit)
		{
			const Ecm_point t = R0;
			R0 = R1;
			R1 = t;
		}
		const Ecm_point s = m.dadd(R0, R1, P);
		R0 = m.dbl(R0, a24n, a24d);
		R1 = s;
		if (bit)
		{
			const Ecm_point t = R0;
			R0 = R1;
			R1 = t;
		}
	}
	const Ecm_point Q = R0;
	const Ecm_num g1 = m.gcd_n(Q.z);
	if (m.nontrivial(g1))
	{
		return g1;
	}

	//Stage 2: the babies j Q for odd j up to 29 coprime to 30 (from the odd multiples), and the giant step G = 60 Q = 31 Q + 29 Q.
	Ecm_point baby[ECM_BABIES];
	const Ecm_point Q2 = m.dbl(Q, a24n, a24d);
	Ecm_point before = Q, odd = m.dadd(Q2, Q, Q); //1 Q and 3 Q
	baby[0] = Q;
	int b = 1;
#pragma unroll
	for (int j = 5; j <= 31; j += 2)
	{
		const Ecm_point next = m.dadd(odd, Q2, before);
		before = odd;
		odd = next;
		if (j == 7 || j == 11 || j == 13 || j == 17 || j == 19 || j == 23 || j == 29)
		{
			baby[b++] = next;
		}
	}
	const Ecm_point G = m.dadd(odd, before, Q2);
	Ecm_point S = G, S_before = G;
	Ecm_num acc = one;
	for (int step = 1; step <= m_last; step++)
	{
		if (step == 2)
		{
			S = m.dbl(G, a24n, a24d);
		}
		else if (step > 2)
		{
			const Ecm_point next = m.dadd(S, G, S_before);
			S_before = S;
			S = next;
		}
		if (step < m_first)
		{
			continue;
		}
		const unsigned int mask = __ldg(pairs + step);
#pragma unroll
		for (int j = 0; j < ECM_BABIES; j++)
		{
			if ((mask >> j) & 1)
			{
				acc = m.mul(acc, m.sub(m.mul(S.x, baby[j].z), m.mul(baby[j].x, S.z)));
			}
		}
	}
	return m.gcd_n(acc);
}

//A tile of LANES threads per cofactor, each lane a curve, up to plan[3] rounds of curves; the warp goes on until none of its tiles
//has a cofactor left. Launch with blocks of 32 threads.
template <int LANES> __global__ void __launch_bounds__(32) k_ecm(const uint64_t* __restrict__ c, size_t stride, const uint32_t* __restrict__ list,
	const uint32_t* __restrict__ list_count, uint32_t* __restrict__ next, Leaf_check check, unsigned char* __restrict__ result, uint64_t* __restrict__ lp,
	const uint32_t* __restrict__ plan)
{
	const uint32_t count = *list_count;
	const cg::thread_block_tile<LANES> tile = cg::tiled_partition<LANES>(cg::this_thread_block());
	const int lane = (int)tile.thread_rank();
	const int rounds = (int)plan[3];
	//A tile without a cofactor computes on this one (an odd number above 2^64) until the warp is done.
	Ecm_mod m;
	m.nlo = 13;
	m.nhi = 1;
	m.ninv = montgomery_inverse64(m.nlo);
	Ecm_num r2{ 1, 0 }, one{ 1, 0 };
	bool have = false, first = true;
	uint32_t i = 0;
	int round = 0;
	for (;;)
	{
		if (!have)
		{
			uint32_t j = 0;
			if (lane == 0)
			{
				j = atomicAdd(next, 1u);
			}
			j = tile.shfl(j, 0);
			if (j < count)
			{
				have = true;
				i = list[j];
				m.nlo = c[(size_t)i * stride];
				m.nhi = c[(size_t)i * stride + 1];
				m.ninv = montgomery_inverse64(m.nlo);
				round = 0;
			}
			if (have || first)
			{
				//one = 2^128 mod n and r2 = 2^256 mod n, by doubling.
				Ecm_num x{ 1, 0 };
				for (int k = 0; k < 256; k++)
				{
					double_mod128(x.lo, x.hi, m.nlo, m.nhi);
					if (k == 127)
					{
						one = x;
					}
				}
				r2 = x;
				first = false;
			}
		}
		if (!__any_sync(0xffffffffu, have))
		{
			return;
		}
		const Ecm_num g = ecm_curve(m, r2, one, ECM_SIGMA0 + (uint64_t)lane + (uint64_t)LANES * (uint64_t)round, plan);
		const unsigned int hits = tile.ballot(have && m.nontrivial(g));
		if (!have)
		{
			continue;
		}
		if (hits == 0)
		{
			have = ++round < rounds;
			continue;
		}
		const int found = __ffs((int)hits) - 1;
		Ecm_num f;
		f.lo = tile.shfl(g.lo, found);
		f.hi = tile.shfl(g.hi, found);
		have = false;
		if (lane != 0)
		{
			continue;
		}
		//The two factors must both be large primes, of one limb.
		uint64_t primes[2] = { 0, 0 };
		unsigned char r = LEAF_NOT_SMOOTH;
		uint64_t d[FACTOR_LIMBS] = { f.lo, f.hi, 0, 0 }, q[FACTOR_LIMBS] = { m.nlo, m.nhi, 0, 0 };
		const int dn = (f.hi != 0) ? 2 : 1;
		const int qn = divide_exact_limbs(q, 2, d, dn);
		if (dn == 1 && qn == 1)
		{
			r = check_two_primes(d[0], q[0], check, primes);
		}
		result[i] = r;
		lp[2 * (size_t)i] = primes[0];
		lp[2 * (size_t)i + 1] = primes[1];
	}
}

//The parameters of ECM for the cofactors of up to max_bits bits (both prime factors above the factor base bound, the smaller of up to
//max_bits / 2 bits): B1 from a table (NFS_ECM_B1 to try others), B2 = ECM_B2_FACTOR B1, rounds of curves (NFS_ECM_ROUNDS).
#define ECM_B2_FACTOR 50
static int ecm_env(const char* name, int fallback, int low, int high)
{
	const char* v = getenv(name);
	const int x = (v != NULL) ? atoi(v) : fallback;
	return (x >= low && x <= high) ? x : fallback;
}
static bool ecm_enabled()
{
	static const bool on = ecm_env("NFS_ECM", 1, 0, 1) != 0;
	return on;
}
static int ecm_lanes()
{
	static const int lanes = env_lanes("NFS_ECM_LANES", 16); //16: lpba 38 64 s vs 66-67 s with 32 (500M pairs, 5090), the same at 34 and 36
	return lanes;
}
static int ecm_default_b1(int max_bits)
{
	return (max_bits <= 64) ? 125 : (max_bits <= 68) ? 165 : (max_bits <= 72) ? 250 : (max_bits <= 76) ? 400 : (max_bits <= 84) ? 700 : 1000;
}

//The plan of a B1 on the current device (made once, kept for the run): see ECM_PLAN_HEADER.
static const uint32_t* ecm_plan(int max_bits)
{
	static std::mutex lock;
	static std::map<std::pair<int, int>, uint32_t*> plans;
	const int B1 = ecm_env("NFS_ECM_B1", ecm_default_b1(max_bits), 20, 2800);
	const int B2 = ECM_B2_FACTOR * B1;
	const int rounds = ecm_env("NFS_ECM_ROUNDS", 4, 1, 1000);
	int device = 0;
	CUDA_CHECK(cudaGetDevice(&device));
	std::lock_guard<std::mutex> guard(lock);
	uint32_t*& plan = plans[std::make_pair(device, B1)];
	if (plan != NULL)
	{
		return plan;
	}
	std::vector<char> composite((size_t)B2 + 1, 0);
	for (int p = 2; (long long)p * p <= B2; p++)
	{
		if (!composite[p])
		{
			for (int q = p * p; q <= B2; q += p)
			{
				composite[q] = 1;
			}
		}
	}
	mpz_class k = 1;
	for (int p = 2; p <= B1; p++)
	{
		if (!composite[p])
		{
			long long power = p;
			while (power * p <= B1)
			{
				power *= p;
			}
			k *= mpz_class((unsigned long)power);
		}
	}
	const int k_bits = (int)mpz_sizeinbase(k.get_mpz_t(), 2);
	const int babies[ECM_BABIES] = { 1, 7, 11, 13, 17, 19, 23, 29 };
	const int m_last = (B2 + ECM_D / 2) / ECM_D;
	std::vector<unsigned char> pairs((size_t)m_last + 1, 0);
	int m_first = m_last;
	for (int q = B1 + 1; q <= B2; q++)
	{
		if (composite[q] || q <= 5)
		{
			continue;
		}
		const int step = (q + ECM_D / 2) / ECM_D;
		const int j = abs(q - step * ECM_D);
		for (int b = 0; b < ECM_BABIES; b++)
		{
			if (babies[b] == j)
			{
				pairs[step] |= (unsigned char)(1u << b);
				m_first = std::min(m_first, step);
			}
		}
	}
	const size_t words = ECM_PLAN_HEADER + ECM_K_WORDS + (pairs.size() + 3) / 4;
	std::vector<uint32_t> host(words, 0);
	host[0] = (uint32_t)k_bits;
	host[1] = (uint32_t)m_first;
	host[2] = (uint32_t)m_last;
	host[3] = (uint32_t)rounds;
	for (int b = 0; b < k_bits; b++)
	{
		if (mpz_tstbit(k.get_mpz_t(), (mp_bitcnt_t)b))
		{
			host[ECM_PLAN_HEADER + b / 32] |= 1u << (b % 32);
		}
	}
	memcpy(host.data() + ECM_PLAN_HEADER + ECM_K_WORDS, pairs.data(), pairs.size());
	CUDA_CHECK(cudaMalloc(&plan, words * sizeof(uint32_t)));
	CUDA_CHECK(cudaMemcpy(plan, host.data(), words * sizeof(uint32_t), cudaMemcpyHostToDevice));
	return plan;
}

static void launch_ecm(int lanes, unsigned int blocks, cudaStream_t stream, const uint64_t* c, size_t stride, const uint32_t* list,
	const uint32_t* list_count, uint32_t* next, Leaf_check check, unsigned char* result, uint64_t* lp, const uint32_t* plan)
{
	if (lanes == 8)
	{
		k_ecm<8><<<blocks, 32, 0, stream>>>(c, stride, list, list_count, next, check, result, lp, plan);
	}
	else if (lanes == 16)
	{
		k_ecm<16><<<blocks, 32, 0, stream>>>(c, stride, list, list_count, next, check, result, lp, plan);
	}
	else
	{
		k_ecm<32><<<blocks, 32, 0, stream>>>(c, stride, list, list_count, next, check, result, lp, plan);
	}
}

//The factors of the records, in increasing order: factor_count[j] of them for record j (-1 if it is left to the CPU,
//FACTOR_NOT_SMOOTH if the value is not smooth), from factor_offset[j] in the pool, which has room for pool_capacity. pool_used
//counts the room they need, also beyond pool_capacity: those that do not fit are left to the CPU, as are the values beyond the
//capacity of the records, and a record that is not done (which cannot be).
__global__ void k_factor_finish(const Factor_record* __restrict__ records, const uint32_t* __restrict__ list_count, uint32_t capacity, int* __restrict__ factor_count,
	uint32_t* __restrict__ factor_offset, uint64_t* __restrict__ pool, uint32_t* __restrict__ pool_used, uint32_t pool_capacity)
{
	const uint32_t count = *list_count;
	for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x)
	{
		int result = -1;
		uint32_t offset = 0;
		if (j < capacity)
		{
			const Factor_record& L = records[j];
			result = (L.status == 1) ? L.count : ((L.status < 0) ? L.status : -1);
			uint64_t f[FACTOR_MAX];
			for (int k = 0; k < result; k++)
			{
				f[k] = L.f[k];
			}
			for (int i = 1; i < result; i++)
			{
				const uint64_t y = f[i];
				int k = i - 1;
				while (k >= 0 && f[k] > y)
				{
					f[k + 1] = f[k];
					k--;
				}
				f[k + 1] = y;
			}
			if (result > 0)
			{
				offset = atomicAdd(pool_used, (uint32_t)result);
				if (offset + result > pool_capacity)
				{
					result = -1;
				}
				for (int k = 0; k < result; k++)
				{
					pool[offset + k] = f[k];
				}
			}
		}
		factor_count[j] = result;
		factor_offset[j] = offset;
	}
}

//The leaves to factor, in any order: LEAF_SMOOTH if they were checked (classes), and otherwise those with cofactor 1, except the
//unused leaves (1).
__global__ void k_list_smooth(const unsigned char* __restrict__ classes, const uint64_t* __restrict__ cofactors, size_t cofactor_stride,
	const uint32_t* __restrict__ cofactor_size, const uint64_t* __restrict__ leaves, size_t stride, const uint32_t* __restrict__ size, size_t count,
	uint32_t* __restrict__ list, uint32_t* __restrict__ list_count)
{
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
	{
		const bool smooth = (classes != NULL) ? classes[i] == LEAF_SMOOTH : (cofactor_size[i] == 1 && cofactors[i * cofactor_stride] == 1);
		if (smooth && !(size[i] == 1 && leaves[i * stride] == 1))
		{
			list[atomicAdd(list_count, 1u)] = (uint32_t)i;
		}
	}
}

//The cycle length up to which the walks look for a prime factor of up to max_prime: a power of two, at least
//FACTOR_LIMIT_FACTOR sqrt(max_prime).
static uint64_t factor_rho_limit(uint64_t max_prime)
{
	uint64_t limit = 1 << 10;
	while ((double)limit * limit < (double)FACTOR_LIMIT_FACTOR * FACTOR_LIMIT_FACTOR * (double)max_prime)
	{
		limit *= 2;
	}
	return limit;
}

//The kernels that factor the listed values on a stream (see above): at most max_count of them, of which the records hold
//capacity. next: four counters for the walks of each of the two rounds, the second of which is for the composite factors that a
//walk left for values of more limbs (rare).
static void launch_factoring(const uint32_t* list, const uint32_t* list_count, size_t max_count, const uint64_t* values, size_t stride, const uint32_t* size,
	const uint64_t* lp, uint64_t limit, uint64_t max_prime, Factor_record* records, uint32_t capacity, uint32_t* next, int* factor_count, uint32_t* factor_offset,
	uint64_t* pool, uint32_t* pool_used, uint32_t pool_capacity, cudaStream_t stream)
{
	const size_t most = (max_count < capacity) ? max_count : capacity;
	const unsigned int start_blocks = (unsigned int)std::min<size_t>(65535, std::max<size_t>(1, (most + FACTOR_THREADS - 1) / FACTOR_THREADS));
	size_t threads = most / FACTOR_VALUES_PER_THREAD;
	threads = (threads > FACTOR_MIN_THREADS) ? threads : FACTOR_MIN_THREADS;
	const unsigned int walk_blocks = (unsigned int)std::min<size_t>(65535, (threads + FACTOR_THREADS - 1) / FACTOR_THREADS);
	//k_factor_walk_warp: a warp (block) per record.
	const unsigned int warp_blocks = (unsigned int)std::min<size_t>(65535, std::max<size_t>(8, most));
	(void)walk_blocks;
	CUDA_CHECK(cudaMemsetAsync(next, 0, 8 * sizeof(uint32_t), stream));
	k_factor_start<<<start_blocks, FACTOR_THREADS, 0, stream>>>(list, list_count, values, stride, size, lp, records, capacity, max_prime);
	for (int round = 0; round < 2; round++)
	{
		launch_factor_walk_warp<4>(factor_lanes(), warp_blocks, stream, records, list_count, capacity, next + 4 * round, limit, max_prime);
		launch_factor_walk_warp<3>(factor_lanes(), warp_blocks, stream, records, list_count, capacity, next + 4 * round + 1, limit, max_prime);
		launch_factor_walk_warp<2>(factor_lanes(), warp_blocks, stream, records, list_count, capacity, next + 4 * round + 2, limit, max_prime);
		launch_factor_walk_warp<1>(factor_lanes(), warp_blocks, stream, records, list_count, capacity, next + 4 * round + 3, limit, max_prime);
	}
	const unsigned int finish_blocks = (unsigned int)std::min<size_t>(65535, std::max<size_t>(1, (max_count + 127) / 128));
	k_factor_finish<<<finish_blocks, 128, 0, stream>>>(records, list_count, capacity, factor_count, factor_offset, pool, pool_used, pool_capacity);
	CUDA_CHECK(cudaGetLastError());
}

#define OTHER_MAX_DEGREE 8 //the largest degree of the other side's polynomial on the GPU
#define OTHER_WIDTH 8 //limbs of the two's complement numbers in which the other side's norms are computed

//x *= u modulo 2^(64 OTHER_WIDTH), which is the two's complement product as long as it fits.
__device__ __forceinline__ void multiply_scalar_wide(uint64_t* x, uint64_t u)
{
	uint64_t carry = 0;
	for (int k = 0; k < OTHER_WIDTH; k++)
	{
		const uint64_t lo = x[k] * u, hi = __umul64hi(x[k], u);
		x[k] = lo + carry;
		carry = hi + (x[k] < lo);
	}
}

__device__ __forceinline__ void negate_wide(uint64_t* x)
{
	uint64_t carry = 1;
	for (int k = 0; k < OTHER_WIDTH; k++)
	{
		x[k] = ~x[k] + carry;
		carry = (x[k] < carry);
	}
}

//|F(a, b)| = |sum c_k a^k b^(d - k)| in sum (OTHER_WIDTH limbs), for coefficients of OTHER_WIDTH limbs each, two's complement,
//from c_0. Returns its size in limbs (0 for 0), or -1 if it may not fit in OTHER_WIDTH limbs (from the sizes of a, b and the
//coefficients).
__device__ int polynomial_value(int64_t a, int64_t b, const uint64_t* __restrict__ coefficients, int degree, int coefficient_bits, uint64_t* sum)
{
	const uint64_t abs_a = (a < 0) ? 0 - (uint64_t)a : (uint64_t)a, abs_b = (b < 0) ? 0 - (uint64_t)b : (uint64_t)b;
	const uint64_t larger = (abs_a > abs_b) ? abs_a : abs_b;
	const int larger_bits = 64 - __clzll((long long)larger);
	if (coefficient_bits + degree * larger_bits + 4 > 64 * OTHER_WIDTH - 1)
	{
		return -1;
	}
	uint64_t term[OTHER_WIDTH];
	for (int k = 0; k < OTHER_WIDTH; k++)
	{
		sum[k] = 0;
	}
	for (int e = 0; e <= degree; e++)
	{
		for (int k = 0; k < OTHER_WIDTH; k++)
		{
			term[k] = coefficients[e * OTHER_WIDTH + k];
		}
		for (int k = 0; k < e; k++)
		{
			multiply_scalar_wide(term, abs_a);
		}
		for (int k = e; k < degree; k++)
		{
			multiply_scalar_wide(term, abs_b);
		}
		if (((a < 0) && (e & 1)) != ((b < 0) && ((degree - e) & 1)))
		{
			negate_wide(term);
		}
		uint64_t carry = 0;
		for (int k = 0; k < OTHER_WIDTH; k++)
		{
			const uint64_t t = sum[k] + term[k];
			const uint64_t c1 = (t < term[k]);
			sum[k] = t + carry;
			carry = c1 + (sum[k] < t);
		}
	}
	if (sum[OTHER_WIDTH - 1] >> 63)
	{
		negate_wide(sum);
	}
	int n = OTHER_WIDTH;
	while (n > 0 && sum[n - 1] == 0)
	{
		n--;
	}
	return n;
}

//The norms |F(a, b)| of the other side of the listed leaves (ab: a and b of each leaf), as numbers of up to FACTOR_LIMBS limbs
//(values, at the stride FACTOR_LIMBS, and sizes, by leaf). Norms that may not fit in OTHER_WIDTH limbs, or do not fit in
//FACTOR_LIMBS, get the size FACTOR_LIMBS + 1, which the factoring leaves to the CPU.
__global__ void k_other_norms(const uint32_t* __restrict__ list, const uint32_t* __restrict__ list_count, const int64_t* __restrict__ ab,
	const uint64_t* __restrict__ coefficients, int degree, int coefficient_bits, uint64_t* __restrict__ values, uint32_t* __restrict__ sizes)
{
	const uint32_t count = *list_count;
	for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += gridDim.x * blockDim.x)
	{
		const uint32_t i = list[j];
		uint64_t sum[OTHER_WIDTH];
		const int n = polynomial_value(ab[2 * (size_t)i], ab[2 * (size_t)i + 1], coefficients, degree, coefficient_bits, sum);
		if (n < 0 || n > FACTOR_LIMBS)
		{
			sizes[i] = FACTOR_LIMBS + 1;
			continue;
		}
		for (int k = 0; k < FACTOR_LIMBS; k++)
		{
			values[(size_t)i * FACTOR_LIMBS + k] = sum[k];
		}
		sizes[i] = (uint32_t)n;
	}
}

//The leaves of a tree from the pairs of a batch: leaf i is |F(a_i, b_i)| for i < pairs, and 1 for the others, at the stride of
//the leaves, which the values fit in (the caller knows from the largest a and b), with its size, and its size in bits. A value of
//0 is no relation, and the trees cannot hold a zero: its leaf is 1, and zero[i] is set, so that k_classify rules it out.
__global__ void k_leaf_values(const int64_t* __restrict__ a, const int64_t* __restrict__ b, size_t pairs, const uint64_t* __restrict__ coefficients, int degree,
	int coefficient_bits, uint64_t* __restrict__ leaves, size_t stride, uint32_t* __restrict__ size, uint32_t* __restrict__ bits, size_t count,
	unsigned char* __restrict__ zero)
{
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
	{
		uint64_t sum[OTHER_WIDTH];
		int n = 0;
		if (i < pairs)
		{
			n = polynomial_value(a[i], b[i], coefficients, degree, coefficient_bits, sum);
		}
		const bool is_zero = (i < pairs && n <= 0);
		if (i >= pairs || n <= 0)
		{
			sum[0] = 1;
			n = 1;
		}
		for (size_t k = 0; k < stride; k++)
		{
			leaves[i * stride + k] = (k < (size_t)n) ? sum[k] : 0;
		}
		size[i] = (uint32_t)n;
		bits[i] = 64 * (uint32_t)(n - 1) + (64 - __clzll((long long)sum[n - 1]));
		zero[i] = is_zero;
	}
}

//The cofactors that the CPU still needs after the checks (LEAF_CANDIDATE, LEAF_TINYQS and LEAF_CHECK_ON_CPU), gathered for the
//copy to the host, in any order: their leaves (list, after their count), sizes and limbs (K each).
__global__ void k_gather_cofactors(const unsigned char* __restrict__ classes, const uint64_t* __restrict__ cofactors, const uint32_t* __restrict__ size, int K,
	size_t count, uint32_t* __restrict__ list, uint32_t* __restrict__ list_count, uint32_t* __restrict__ gathered_size, uint64_t* __restrict__ gathered)
{
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
	{
		const unsigned char c = classes[i];
		if (c == LEAF_CANDIDATE || c == LEAF_TINYQS || c == LEAF_CHECK_ON_CPU)
		{
			const uint32_t j = atomicAdd(list_count, 1u);
			list[j] = (uint32_t)i;
			gathered_size[j] = size[i];
			for (int k = 0; k < K; k++)
			{
				gathered[(size_t)j * K + k] = cofactors[i * K + k];
			}
		}
	}
}

} //namespace

class Gpu_tree_backend : public Cpu_tree_backend
{
public:
	Gpu_tree_backend(int levels, int max_bits_in_input);
	~Gpu_tree_backend();
	mp_bitcnt_t Build_product_tree();
	void Scaled_root(mpz_srcptr prime_product);
	bool Root_value(mpz_ptr root);
	bool Root_matches(mpz_srcptr root);
	bool Set_root_fraction(mpz_srcptr fraction);
	void Set_root_only(bool only) { root_only = only; }
	Pinned<uint64_t> fraction_staging; //for Set_root_fraction
	void Remainder_tree();
	void Leaf_cofactors();
	bool Set_leaf_check(const Leaf_check& check);
	const unsigned char* Leaf_classes();
	const unsigned long long* Leaf_large_primes();
	bool Set_leaf_factoring(unsigned long long max_prime, bool enabled, bool all);
	bool Set_leaf_polynomial(const std::vector<mpz_class>& coefficients);
	bool Set_leaf_pairs(const long long* a, const long long* b, int count);
	bool Leaf_factors_ready();
	int Leaf_factors(int index, const unsigned long long** factors);

private:
	//The nodes of a depth: the product tree, and then the fractions of the remainder tree.
	struct Depth
	{
		Gpu_level level;
		size_t limb_capacity, size_capacity;
		uint32_t* bits; //of the product tree nodes
		size_t bits_capacity;
		uint32_t* transform; //of the nodes, kept from the product tree where the depth uses the NTT
		size_t transform_capacity;
		Ntt_plan plan;
		bool uses_ntt;
	};

	void Set_stride(Depth& d, size_t count, size_t stride);
	void Upload(int depth);
	void Download(int depth);
	void Download_bits(int depth);
	void Shifts(int depth);

	Gpu_ntt* gpu;
	Gpu_root* root;
	Gpu_number fraction; //of the root
	bool root_only = false; //Set_root_only: no transforms kept for the remainder tree
	size_t leaf_limbs; //the most limbs of a leaf
	//The leaves from pairs (Set_leaf_pairs): the polynomial on the GPU (as that of k_other_norms) and on the host, the pairs of the
	//batch, and the leaves whose value is 0.
	uint64_t* leaf_coefficients;
	std::vector<mpz_class> leaf_polynomial;
	int leaf_degree, leaf_coefficient_bits;
	bool pairs; //the leaves of this batch are from pairs
	const long long *host_a, *host_b;
	int pair_count;
	size_t pair_limbs; //that the values of the pairs fit in
	int64_t *pair_a, *pair_b;
	unsigned char* leaf_zero;
	size_t pair_a_capacity, pair_b_capacity, leaf_zero_capacity;
	Gpu_level cofactors; //of the leaves
	size_t cofactor_limb_capacity, cofactor_size_capacity;
	bool checking; //the cofactors, with check
	bool factoring; //the smooth leaves, with Start_factoring
	bool all_smooth; //nearly all leaves are smooth (Set_leaf_factoring), for the memory of their factoring
	Leaf_check check;
	bool classes_valid; //for this batch
	unsigned char* classes; //on the GPU, and host_classes
	size_t classes_capacity;
	uint64_t* large_primes; //on the GPU, two per leaf, and host_large_primes
	size_t large_primes_capacity;
	uint32_t* rho_list; //the leaves for k_rho, and their count at rho_list[0]
	uint32_t* rho_next; //the counters of k_rho
	uint32_t* rho_list2; //the same for the cofactors of two limbs
	size_t rho_list_capacity, rho_next_capacity, rho_list2_capacity;
	cudaStream_t rho_stream; //k_rho runs on a stream of its own, after classified (on the stream of the thread)
	cudaEvent_t classified, rho_done; //k_rho of the batch, which the thread that checks the batch waits for (Leaf_classes)
	bool rho_pending;
	void Finish_rho();
	//The factoring of the smooth leaves, after k_rho on rho_stream: the leaves (factor_list, after their count and the room their
	//factors need in the pool), and for each its number of factors and their offset in the pool (factor_primes).
	uint32_t* factor_list;
	int* factor_counts;
	uint32_t* factor_offsets;
	uint64_t* factor_primes;
	size_t factor_list_capacity, factor_counts_capacity, factor_offsets_capacity, factor_primes_capacity;
	uint32_t factor_pool; //the room in the pool for this batch: FACTOR_POOL_PER_LEAF per leaf, or what the last batch needed
	uint64_t factor_limit; //the cycle length up to which the walks look for a factor (factor_rho_limit)
	Factor_record* factor_records; //of the leaves being factored (launch_factoring), and the counters of its walks
	uint32_t* factor_next;
	size_t factor_records_capacity, factor_next_capacity, record_capacity;
	cudaEvent_t factored;
	bool factors_pending, factors_valid;
	void Start_factoring(int K);
	std::vector<uint32_t> host_factor_list, host_factor_offsets;
	std::vector<unsigned long long> host_factor_primes;
	std::vector<int> host_factor_counts, host_factor_entry; //host_factor_entry: the entry of each leaf in the list, or -1
	Pinned<unsigned char> host_classes;
	Pinned<unsigned long long> host_large_primes;
	//The cofactors that the CPU needs, gathered on the GPU (k_gather_cofactors): their leaves (after their count), sizes and limbs.
	uint32_t *gather_list, *gather_sizes;
	uint64_t* gather_limbs;
	size_t gather_list_capacity, gather_sizes_capacity, gather_limbs_capacity;
	Pinned<uint32_t> host_gather_list;
	std::vector<Depth> depth_data;
	uint32_t* parent_transform;
	size_t parent_transform_capacity;
	uint32_t* pair_transform;
	size_t pair_transform_capacity;
	Gpu_level scratch_level; //cyclic products, and exact truncated products
	size_t scratch_limb_capacity, scratch_size_capacity;
	uint32_t *shift, *precision;
	size_t shift_capacity, precision_capacity;
	Pinned<uint64_t> host_limbs;
	Pinned<uint32_t> host_sizes;
	std::vector<uint32_t> host_words;
};

//The table of factor_trial, once.
static void set_trial_primes()
{
	static std::once_flag done;
	std::call_once(done, []
	{
		const uint32_t limit = 1 << FACTOR_TRIAL_BITS;
		std::vector<bool> composite(limit, false);
		std::vector<uint64_t> table;
		for (uint32_t i = 3; i < limit; i += 2)
		{
			if (composite[i])
			{
				continue;
			}
			uint64_t inverse = i; //1 / i mod 2^64, by Newton iteration from 3 bits
			for (int k = 0; k < 5; k++)
			{
				inverse *= 2 - i * inverse;
			}
			table.push_back(i);
			table.push_back(inverse);
			for (uint32_t j = i * i; j < limit; j += 2 * i)
			{
				composite[j] = true;
			}
		}
		if (table.size() != 2 * FACTOR_TRIAL_PRIMES)
		{
			fprintf(stderr, "Gpu_tree_backend: %zu odd primes below 2^%d\n", table.size() / 2, FACTOR_TRIAL_BITS);
			exit(3);
		}
		CUDA_CHECK(cudaMemcpyToSymbol(factor_trial, table.data(), table.size() * sizeof(uint64_t)));
	});
}

Gpu_tree_backend::Gpu_tree_backend(int levels, int max_bits_in_input) : Cpu_tree_backend(new Gpu_tree_products, levels, max_bits_in_input, false)
{
	//The root is the product of all leaves, and the products of the tree need a transform for it: of at most 2^NTT_MAX_LOG_LENGTH
	//coefficients of 64 bits. Stop here if the tree is too large for that, since the tree itself has no fallback.
	if (((unsigned long long)max_bits_in_input << (levels - 1)) + 4096 > ((unsigned long long)NTT_MAX_COEFFICIENT_BITS << NTT_MAX_LOG_LENGTH))
	{
		fprintf(stderr, "A tree of %d levels of relation values of up to %d bits is too large for the GPU transforms. Use fewer levels (treelevels in the polynomial file).\n",
			levels, max_bits_in_input);
		exit(3);
	}
	gpu_start();
	set_trial_primes();
	gpu = &static_cast<Gpu_tree_products*>(products)->gpu;
	root = new Gpu_root(gpu);
	depth_data.resize(levels);
	for (int d = 0; d < levels; d++)
	{
		Depth& x = depth_data[d];
		x.level.limbs = NULL;
		x.level.size = NULL;
		x.level.stride = 0;
		x.level.count = (size_t)1 << d;
		x.limb_capacity = x.size_capacity = x.bits_capacity = x.transform_capacity = 0;
		x.bits = NULL;
		x.transform = NULL;
		x.uses_ntt = false;
		reserve(x.level.size, x.size_capacity, x.level.count);
		reserve(x.bits, x.bits_capacity, x.level.count);
	}
	parent_transform = pair_transform = NULL;
	parent_transform_capacity = pair_transform_capacity = 0;
	scratch_level.limbs = NULL;
	scratch_level.size = NULL;
	scratch_limb_capacity = scratch_size_capacity = 0;
	shift = precision = NULL;
	shift_capacity = precision_capacity = 0;
	leaf_limbs = 1;
	leaf_coefficients = NULL;
	leaf_degree = leaf_coefficient_bits = 0;
	pairs = false;
	host_a = host_b = NULL;
	pair_count = 0;
	pair_limbs = 0;
	pair_a = pair_b = NULL;
	leaf_zero = NULL;
	pair_a_capacity = pair_b_capacity = leaf_zero_capacity = 0;
	cofactors.limbs = NULL;
	cofactors.size = NULL;
	cofactors.stride = 0;
	cofactors.count = 0;
	cofactor_limb_capacity = cofactor_size_capacity = 0;
	checking = false;
	factoring = false;
	all_smooth = false;
	gather_list = gather_sizes = NULL;
	gather_limbs = NULL;
	gather_list_capacity = gather_sizes_capacity = gather_limbs_capacity = 0;
	classes_valid = false;
	classes = NULL;
	large_primes = NULL;
	rho_list = NULL;
	rho_next = NULL;
	rho_list2 = NULL;
	classes_capacity = large_primes_capacity = rho_list_capacity = rho_next_capacity = rho_list2_capacity = 0;
	CUDA_CHECK(cudaStreamCreateWithFlags(&rho_stream, cudaStreamNonBlocking));
	CUDA_CHECK(cudaEventCreateWithFlags(&classified, cudaEventDisableTiming));
	CUDA_CHECK(cudaEventCreateWithFlags(&rho_done, cudaEventDisableTiming | cudaEventBlockingSync));
	rho_pending = false;
	factor_list = NULL;
	factor_counts = NULL;
	factor_offsets = NULL;
	factor_primes = NULL;
	factor_list_capacity = factor_counts_capacity = factor_offsets_capacity = factor_primes_capacity = 0;
	factor_pool = 0;
	factor_limit = factor_rho_limit(1ULL << 32);
	factor_records = NULL;
	factor_next = NULL;
	factor_records_capacity = factor_next_capacity = record_capacity = 0;
	CUDA_CHECK(cudaEventCreateWithFlags(&factored, cudaEventDisableTiming | cudaEventBlockingSync));
	factors_pending = factors_valid = false;
}

Gpu_tree_backend::~Gpu_tree_backend()
{
	//The kernels in the background read the leaves and the cofactors: wait for them before anything is freed.
	if (rho_pending)
	{
		cudaEventSynchronize(rho_done);
	}
	if (factors_pending)
	{
		cudaEventSynchronize(factored);
	}
	delete root;
	for (Depth& x : depth_data)
	{
		cudaFree(x.level.limbs);
		cudaFree(x.level.size);
		cudaFree(x.bits);
		cudaFree(x.transform);
	}
	cudaFree(parent_transform);
	cudaFree(pair_transform);
	cudaFree(scratch_level.limbs);
	cudaFree(scratch_level.size);
	cudaFree(shift);
	cudaFree(precision);
	cudaFree(cofactors.limbs);
	cudaFree(cofactors.size);
	cudaEventDestroy(factored);
	cudaFree(gather_list);
	cudaFree(gather_sizes);
	cudaFree(gather_limbs);
	cudaFree(factor_list);
	cudaFree(factor_counts);
	cudaFree(factor_offsets);
	cudaFree(factor_primes);
	cudaFree(factor_records);
	cudaFree(factor_next);
	cudaFree(leaf_coefficients);
	cudaFree(pair_a);
	cudaFree(pair_b);
	cudaFree(leaf_zero);
	cudaEventDestroy(rho_done);
	cudaEventDestroy(classified);
	cudaStreamDestroy(rho_stream);
	cudaFree(classes);
	cudaFree(large_primes);
	cudaFree(rho_list);
	cudaFree(rho_next);
	cudaFree(rho_list2);
}

bool Gpu_tree_backend::Set_leaf_check(const Leaf_check& leaf_check)
{
	check = leaf_check;
	checking = true;
	return true;
}

//The results of k_rho, in the thread that checks the batch: by then it is usually done.
void Gpu_tree_backend::Finish_rho()
{
	if (!rho_pending)
	{
		return;
	}
	gpu_start();
	CUDA_CHECK(cudaEventSynchronize(rho_done));
	host_classes.resize(num_leaves);
	host_large_primes.resize(2 * (size_t)num_leaves);
	CUDA_CHECK(cudaMemcpy(host_classes.data(), classes, num_leaves, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(host_large_primes.data(), large_primes, 2 * (size_t)num_leaves * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	rho_pending = false;
}

const unsigned char* Gpu_tree_backend::Leaf_classes()
{
	Finish_rho();
	return classes_valid ? host_classes.data() : NULL;
}

const unsigned long long* Gpu_tree_backend::Leaf_large_primes()
{
	Finish_rho();
	return classes_valid ? host_large_primes.data() : NULL;
}

bool Gpu_tree_backend::Set_leaf_factoring(unsigned long long max_prime, bool enabled, bool all)
{
	factoring = enabled;
	all_smooth = all;
	factor_limit = factor_rho_limit((max_prime > 0 && max_prime < (1ULL << 32)) ? max_prime : (1ULL << 32));
	return true;
}

//The factoring of the smooth leaves on rho_stream, after what is already on it (k_rho) and on the stream of the thread (the
//cofactors), a warp per leaf.
void Gpu_tree_backend::Start_factoring(int K)
{
	Depth& leaves = depth_data[levels - 1];
	CUDA_CHECK(cudaEventRecord(classified, 0));
	CUDA_CHECK(cudaStreamWaitEvent(rho_stream, classified, 0));
	//Room for the factors: FACTOR_POOL_PER_LEAF per leaf, where a few percent of the leaves are smooth, and FACTOR_POOL_PER_VALUE
	//per leaf if all are, or what the last batch needed.
	const uint32_t least_pool = (all_smooth ? FACTOR_POOL_PER_VALUE : FACTOR_POOL_PER_LEAF) * (uint32_t)num_leaves;
	factor_pool = (factor_pool > least_pool) ? factor_pool : least_pool;
	reserve(factor_list, factor_list_capacity, (size_t)num_leaves + 2);
	reserve(factor_counts, factor_counts_capacity, (size_t)num_leaves);
	reserve(factor_offsets, factor_offsets_capacity, (size_t)num_leaves);
	reserve(factor_primes, factor_primes_capacity, (size_t)factor_pool);
	CUDA_CHECK(cudaMemsetAsync(factor_list, 0, 2 * sizeof(uint32_t), rho_stream));
	k_list_smooth<<<grid_size_leaves(num_leaves), 128, 0, rho_stream>>>(checking ? classes : NULL, cofactors.limbs, K, cofactors.size, leaves.level.limbs,
		leaves.level.stride, leaves.level.size, num_leaves, factor_list + 2, factor_list);
	//Records for a sixteenth of the leaves (or for all of them, if all are smooth: the tree of the other side's norms), or as
	//many as the last batch needed.
	const size_t least_records = all_smooth ? (size_t)num_leaves : std::max<size_t>(4096, (size_t)num_leaves / 16);
	record_capacity = (record_capacity > least_records) ? record_capacity : least_records;
	reserve(factor_records, factor_records_capacity, record_capacity);
	reserve(factor_next, factor_next_capacity, 8);
	launch_factoring(factor_list + 2, factor_list, (size_t)num_leaves, leaves.level.limbs, leaves.level.stride, leaves.level.size, checking ? large_primes : NULL,
		factor_limit, (1ULL << 32) - 1, factor_records, (uint32_t)record_capacity, factor_next, factor_counts, factor_offsets, factor_primes, factor_list + 1,
		factor_pool, rho_stream);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(factored, rho_stream));
	factors_pending = true;
}

//The factors of the smooth leaves, in the thread that checks the batch, which waits for them when it writes the relations.
bool Gpu_tree_backend::Leaf_factors_ready()
{
	if (!factors_pending)
	{
		return factors_valid;
	}
	gpu_start();
	CUDA_CHECK(cudaEventSynchronize(factored));
	uint32_t header[2]; //the number of leaves listed, and the room their factors need
	CUDA_CHECK(cudaMemcpy(header, factor_list, sizeof(header), cudaMemcpyDeviceToHost));
	const uint32_t count = header[0];
	host_factor_list.resize(count);
	host_factor_counts.resize(count);
	host_factor_offsets.resize(count);
	host_factor_primes.resize((header[1] < factor_pool) ? header[1] : factor_pool);
	if (count > 0)
	{
		CUDA_CHECK(cudaMemcpy(host_factor_list.data(), factor_list + 2, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemcpy(host_factor_counts.data(), factor_counts, count * sizeof(int), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemcpy(host_factor_offsets.data(), factor_offsets, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemcpy(host_factor_primes.data(), factor_primes, host_factor_primes.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	}
	if (header[1] > factor_pool)
	{
		//The pool was too small, and the CPU factors the leaves that did not fit. Room for all of them in the next batch.
		factor_pool = header[1] + header[1] / 4;
	}
	if (count > record_capacity)
	{
		//The same for the records.
		record_capacity = (size_t)count + count / 4;
	}
	host_factor_entry.assign(num_leaves, -1);
	for (uint32_t j = 0; j < count; j++)
	{
		host_factor_entry[host_factor_list[j]] = (int)j;
	}
	factors_pending = false;
	factors_valid = true;
	return true;
}

int Gpu_tree_backend::Leaf_factors(int index, const unsigned long long** factors)
{
	const int j = factors_valid ? host_factor_entry[index] : -1;
	if (j < 0)
	{
		return -1;
	}
	*factors = host_factor_primes.data() + host_factor_offsets[j];
	return host_factor_counts[j];
}

//The polynomial of the leaves on the GPU, as numbers of OTHER_WIDTH limbs in two's complement (see create_gpu_other_side_factoring).
bool Gpu_tree_backend::Set_leaf_polynomial(const std::vector<mpz_class>& coefficients)
{
	const int degree = (int)coefficients.size() - 1;
	if (!checking || degree < 1 || degree > OTHER_MAX_DEGREE)
	{
		return false;
	}
	int bits = 0;
	std::vector<uint64_t> words((size_t)(degree + 1) * OTHER_WIDTH, 0);
	for (int e = 0; e <= degree; e++)
	{
		mpz_srcptr c = coefficients[e].get_mpz_t();
		const int c_bits = (int)mpz_sizeinbase(c, 2);
		if (c_bits + degree * 32 + 4 > 64 * OTHER_WIDTH - 1)
		{
			return false; //too large even for a and b of 32 bits
		}
		bits = (c_bits > bits) ? c_bits : bits;
		uint64_t* x = &words[(size_t)e * OTHER_WIDTH];
		for (size_t k = 0; k < mpz_size(c); k++)
		{
			x[k] = mpz_getlimbn(c, k);
		}
		if (mpz_sgn(c) < 0)
		{
			uint64_t carry = 1;
			for (int k = 0; k < OTHER_WIDTH; k++)
			{
				x[k] = ~x[k] + carry;
				carry = (x[k] < carry);
			}
		}
	}
	gpu_start();
	cudaFree(leaf_coefficients);
	CUDA_CHECK(cudaMalloc(&leaf_coefficients, words.size() * sizeof(uint64_t)));
	CUDA_CHECK(cudaMemcpy(leaf_coefficients, words.data(), words.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
	leaf_polynomial = coefficients;
	leaf_degree = degree;
	leaf_coefficient_bits = bits;
	return true;
}

//The pairs of the next batch. Their values are at most sum |c_k| A^k B^(d - k) for |a| <= A and |b| <= B, which gives the limbs
//of the leaves; false if that may not fit in the numbers of k_leaf_values, or is too large for the kernel of the leaves.
bool Gpu_tree_backend::Set_leaf_pairs(const long long* a, const long long* b, int count)
{
	pairs = false;
	if (leaf_coefficients == NULL || count < 0 || count > num_leaves)
	{
		return false;
	}
	unsigned long long largest_a = 1, largest_b = 1;
	for (int i = 0; i < count; i++)
	{
		const unsigned long long abs_a = (a[i] < 0) ? 0 - (unsigned long long)a[i] : (unsigned long long)a[i];
		const unsigned long long abs_b = (b[i] < 0) ? 0 - (unsigned long long)b[i] : (unsigned long long)b[i];
		largest_a = (abs_a > largest_a) ? abs_a : largest_a;
		largest_b = (abs_b > largest_b) ? abs_b : largest_b;
	}
	const unsigned long long larger = (largest_a > largest_b) ? largest_a : largest_b;
	int larger_bits = 0;
	while (larger_bits < 64 && (larger >> larger_bits) != 0)
	{
		larger_bits++;
	}
	if (leaf_coefficient_bits + leaf_degree * larger_bits + 4 > 64 * OTHER_WIDTH - 1)
	{
		return false;
	}
	mpz_class bound = 0, term, power_a = 1, A, B;
	mpz_import(A.get_mpz_t(), 1, -1, sizeof(unsigned long long), 0, 0, &largest_a);
	mpz_import(B.get_mpz_t(), 1, -1, sizeof(unsigned long long), 0, 0, &largest_b);
	for (int k = 0; k <= leaf_degree; k++)
	{
		mpz_pow_ui(term.get_mpz_t(), B.get_mpz_t(), (unsigned long)(leaf_degree - k));
		term *= power_a;
		term *= abs(leaf_polynomial[k]);
		bound += term;
		power_a *= A;
	}
	const size_t limbs = (mpz_sizeinbase(bound.get_mpz_t(), 2) + 63) / 64;
	if (Gpu_ntt::Leaf_kernel_limbs((int)limbs) == 0)
	{
		return false;
	}
	host_a = a;
	host_b = b;
	pair_count = count;
	pair_limbs = limbs;
	pairs = true;
	return true;
}

void Gpu_tree_backend::Set_stride(Depth& d, size_t count, size_t stride)
{
	d.level.stride = stride;
	d.level.count = count;
	reserve(d.level.limbs, d.limb_capacity, count * stride);
}

//Copy the nodes of a depth from the CPU to the GPU.
//The numbers are copied as wide as the largest of them (the stride can have room to spare, as for the leaves), into the scratch
//level, and spread out to the stride on the GPU.
void Gpu_tree_backend::Upload(int depth)
{
	Depth& d = depth_data[depth];
	const int first = (1 << depth) - 1;
	const size_t count = d.level.count, stride = d.level.stride;
	size_t width = 1;
	for (size_t r = 0; r < count; r++)
	{
		const size_t n = mpz_size(node[first + r].get_mpz_t());
		width = (n > width) ? n : width;
	}
	if (width > stride)
	{
		fprintf(stderr, "Gpu_tree_backend: a node of %zu limbs does not fit in %zu\n", width, stride);
		exit(3);
	}
	host_limbs.resize(count * width);
	host_sizes.resize(count);
	for (size_t r = 0; r < count; r++)
	{
		mpz_srcptr a = node[first + r].get_mpz_t();
		const size_t n = mpz_size(a);
		uint64_t* x = host_limbs.data() + r * width;
		memcpy(x, a->_mp_d, n * sizeof(uint64_t));
		memset(x + n, 0, (width - n) * sizeof(uint64_t));
		host_sizes[r] = (uint32_t)n;
	}
	reserve(scratch_level.limbs, scratch_limb_capacity, count * width);
	CUDA_CHECK(cudaMemsetAsync(d.level.limbs, 0, count * stride * sizeof(uint64_t)));
	CUDA_CHECK(cudaMemcpy(scratch_level.limbs, host_limbs.data(), host_limbs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy2DAsync(d.level.limbs, stride * sizeof(uint64_t), scratch_level.limbs, width * sizeof(uint64_t), width * sizeof(uint64_t), count,
		cudaMemcpyDeviceToDevice));
	CUDA_CHECK(cudaMemcpy(d.level.size, host_sizes.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

//Copy the numbers of a depth from the GPU to the CPU.
void Gpu_tree_backend::Download(int depth)
{
	Depth& d = depth_data[depth];
	const int first = (1 << depth) - 1;
	const size_t count = d.level.count, stride = d.level.stride;
	host_limbs.resize(count * stride);
	host_sizes.resize(count);
	CUDA_CHECK(cudaMemcpy(host_limbs.data(), d.level.limbs, host_limbs.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(host_sizes.data(), d.level.size, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
	for (size_t r = 0; r < count; r++)
	{
		mpz_ptr a = node[first + r].get_mpz_t();
		size_t n = host_sizes[r];
		if (a->_mp_alloc < (int)n)
		{
			mpz_realloc2(a, n * GMP_LIMB_BITS);
		}
		memcpy(a->_mp_d, host_limbs.data() + r * stride, n * sizeof(uint64_t));
		a->_mp_size = (int)n;
	}
}

void Gpu_tree_backend::Download_bits(int depth)
{
	Depth& d = depth_data[depth];
	const int first = (1 << depth) - 1;
	host_words.resize(d.level.count);
	gpu->Bits(d.level, d.bits, 0);
	CUDA_CHECK(cudaMemcpy(host_words.data(), d.bits, d.level.count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
	for (size_t r = 0; r < d.level.count; r++)
	{
		node_bits[first + r] = host_words[r];
	}
}

mp_bitcnt_t Gpu_tree_backend::Build_product_tree()
{
	gpu_start();
	//The leaves, with room for their fractions too.
	const int leaf_depth = levels - 1;
	size_t max_leaf = 1;
	if (pairs)
	{
		//Computed on the GPU from the pairs.
		Depth& leaves = depth_data[leaf_depth];
		max_leaf = pair_limbs;
		Set_stride(leaves, num_leaves, max_leaf + 1);
		reserve(pair_a, pair_a_capacity, (size_t)num_leaves);
		reserve(pair_b, pair_b_capacity, (size_t)num_leaves);
		reserve(leaf_zero, leaf_zero_capacity, (size_t)num_leaves);
		if (pair_count > 0)
		{
			CUDA_CHECK(cudaMemcpy(pair_a, host_a, (size_t)pair_count * sizeof(int64_t), cudaMemcpyHostToDevice));
			CUDA_CHECK(cudaMemcpy(pair_b, host_b, (size_t)pair_count * sizeof(int64_t), cudaMemcpyHostToDevice));
		}
		k_leaf_values<<<grid_size_leaves(num_leaves), 128>>>(pair_a, pair_b, (size_t)pair_count, leaf_coefficients, leaf_degree, leaf_coefficient_bits,
			leaves.level.limbs, leaves.level.stride, leaves.level.size, leaves.bits, (size_t)num_leaves, leaf_zero);
		CUDA_CHECK(cudaGetLastError());
		host_words.resize(num_leaves);
		CUDA_CHECK(cudaMemcpy(host_words.data(), leaves.bits, (size_t)num_leaves * sizeof(uint32_t), cudaMemcpyDeviceToHost));
		for (int i = 0; i < num_leaves; i++)
		{
			node_bits[first_leaf + i] = host_words[i];
		}
	}
	else
	{
		for (int i = first_leaf; i < first_leaf + num_leaves; i++)
		{
			node_bits[i] = mpz_sizeinbase(node[i].get_mpz_t(), 2);
			size_t n = mpz_size(node[i].get_mpz_t());
			max_leaf = (n > max_leaf) ? n : max_leaf;
		}
		Set_stride(depth_data[leaf_depth], num_leaves, max_leaf + 1);
		Upload(leaf_depth);
		gpu->Bits(depth_data[leaf_depth].level, depth_data[leaf_depth].bits, 0);
	}
	leaf_limbs = max_leaf;

	for (int depth = levels - 2; depth >= 0; depth--)
	{
		Depth& children = depth_data[depth + 1];
		Depth& parents = depth_data[depth];
		const size_t count = parents.level.count;
		children.uses_ntt = tree_level_plan(children.plan, &node_bits[(1 << (depth + 1)) - 1], children.level.count, guard);
		if (children.uses_ntt)
		{
			const Ntt_plan& p = children.plan;
			const size_t T = p.Length();
			//The transforms of the children are kept for the remainder tree, except those of the leaves.
			uint32_t* X;
			if (depth + 1 <= levels - 2 && !root_only)
			{
				reserve(children.transform, children.transform_capacity, (size_t)p.primes * 2 * count * T);
				X = children.transform;
			}
			else
			{
				reserve(pair_transform, pair_transform_capacity, (size_t)p.primes * 2 * count * T);
				X = pair_transform;
			}
			reserve(parent_transform, parent_transform_capacity, (size_t)p.primes * count * T);
			Set_stride(parents, count, Gpu_ntt::Combine_limbs(p));
			gpu->Forward(p, children.level, X, 0);
			gpu->Combine_products(p, PRODUCTS_ADJACENT, NULL, X, parent_transform, count, false, parents.level, 0);
		}
		else
		{
			Set_stride(parents, count, 2 * children.level.stride);
			gpu->School_products(children.level, parents.level, 0);
		}
		Download_bits(depth);
	}
	return node_bits[0];
}

//The root stays on the GPU: the fraction of the root replaces the product there.
void Gpu_tree_backend::Scaled_root(mpz_srcptr prime_product)
{
	gpu_start();
	Depth& top = depth_data[0];
	const size_t limbs = (size_t)((node_bits[0] + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS);
	root->Compute(fraction, top.level.limbs, limbs, node_bits[0], node_bits[0] + guard, prime_product);
	if (fraction.n > top.level.stride)
	{
		Set_stride(top, 1, fraction.n);
	}
	CUDA_CHECK(cudaMemcpy(top.level.limbs, fraction.d, fraction.n * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
	if (fraction.n < top.level.stride)
	{
		//The fraction can be shorter than the root was.
		CUDA_CHECK(cudaMemsetAsync(top.level.limbs + fraction.n, 0, (top.level.stride - fraction.n) * sizeof(uint64_t), 0));
	}
	gpu->Size(top.level.limbs, fraction.n, top.level.size, NULL, 0);
	if (levels < 3)
	{
		Download(0); //The leaves are below the root.
	}
}

//The root of the product tree, from the GPU.
bool Gpu_tree_backend::Root_value(mpz_ptr result)
{
	gpu_start();
	const size_t limbs = (size_t)((node_bits[0] + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS);
	if (result->_mp_alloc < (int)limbs + 1)
	{
		mpz_realloc2(result, (limbs + 1) * GMP_LIMB_BITS);
	}
	CUDA_CHECK(cudaMemcpy(result->_mp_d, depth_data[0].level.limbs, limbs * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	size_t n = limbs;
	while (n > 0 && result->_mp_d[n - 1] == 0)
	{
		n--;
	}
	result->_mp_size = (int)n;
	return true;
}

#define ROOT_MATCH_LIMBS 32
bool Gpu_tree_backend::Root_matches(mpz_srcptr root)
{
	gpu_start();
	if ((mp_bitcnt_t)mpz_sizeinbase(root, 2) != node_bits[0] || mpz_sgn(root) <= 0)
	{
		return false;
	}
	const size_t limbs = mpz_size(root);
	const size_t k = std::min<size_t>(ROOT_MATCH_LIMBS, limbs);
	uint64_t low[ROOT_MATCH_LIMBS], high[ROOT_MATCH_LIMBS];
	CUDA_CHECK(cudaMemcpy(low, depth_data[0].level.limbs, k * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(high, depth_data[0].level.limbs + (limbs - k), k * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	return memcmp(low, root->_mp_d, k * sizeof(uint64_t)) == 0 && memcmp(high, root->_mp_d + (limbs - k), k * sizeof(uint64_t)) == 0;
}

//The fraction of the root from a Root_service, in place of Scaled_root: it replaces the product on the GPU, as there.
bool Gpu_tree_backend::Set_root_fraction(mpz_srcptr f)
{
	gpu_start();
	Depth& top = depth_data[0];
	const size_t n = (mpz_size(f) > 0) ? mpz_size(f) : 1;
	if (n > top.level.stride)
	{
		Set_stride(top, 1, n);
	}
	CUDA_CHECK(cudaMemsetAsync(top.level.limbs, 0, top.level.stride * sizeof(uint64_t), 0));
	if (mpz_size(f) > 0)
	{
		//Through page-locked memory, which copies at full speed.
		fraction_staging.resize(mpz_size(f));
		memcpy(fraction_staging.data(), f->_mp_d, mpz_size(f) * sizeof(uint64_t));
		CUDA_CHECK(cudaMemcpy(top.level.limbs, fraction_staging.data(), mpz_size(f) * sizeof(uint64_t), cudaMemcpyHostToDevice));
	}
	gpu->Size(top.level.limbs, n, top.level.size, NULL, 0);
	if (levels < 3)
	{
		Download(0); //The leaves are below the root.
	}
	return true;
}

__global__ void k_shifts(const uint32_t* __restrict__ parent_bits, const uint32_t* __restrict__ node_bits, size_t count, uint32_t guard, uint32_t* __restrict__ shift,
	uint32_t* __restrict__ precision)
{
	for (size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x; r < count; r += (size_t)gridDim.x * blockDim.x)
	{
		shift[r] = parent_bits[r / 2] - node_bits[r];
		precision[r] = parent_bits[r / 2] + guard;
	}
}

//The shifts and precisions of the middle products of the nodes of a depth: precision = parent bits + guard, and
//shift = parent bits - node bits, from the sizes of the product tree on the GPU.
void Gpu_tree_backend::Shifts(int depth)
{
	const size_t count = (size_t)1 << depth;
	reserve(shift, shift_capacity, count);
	reserve(precision, precision_capacity, count);
	const unsigned int blocks = (unsigned int)((count + 255) / 256 < 65536 ? (count + 255) / 256 : 65536);
	k_shifts<<<blocks, 256>>>(depth_data[depth - 1].bits, depth_data[depth].bits, count, (uint32_t)guard, shift, precision);
	CUDA_CHECK(cudaGetLastError());
}

void Gpu_tree_backend::Remainder_tree()
{
	gpu_start();
	if (levels < 3)
	{
		return; //The root is the parent of the leaves, and is on the CPU.
	}
	for (int depth = 1; depth <= levels - 2; depth++)
	{
		Depth& nodes = depth_data[depth];
		Depth& parents = depth_data[depth - 1];
		const size_t count = nodes.level.count;
		Shifts(depth);
		if (nodes.uses_ntt)
		{
			const Ntt_plan& p = nodes.plan;
			const size_t T = p.Length();
			reserve(parent_transform, parent_transform_capacity, (size_t)p.primes * (count / 2) * T);
			reserve(pair_transform, pair_transform_capacity, (size_t)p.primes * count * T);
			const size_t combine_limbs = Gpu_ntt::Combine_limbs(p);
			reserve(scratch_level.limbs, scratch_limb_capacity, count * combine_limbs);
			reserve(scratch_level.size, scratch_size_capacity, count);
			scratch_level.stride = combine_limbs;
			scratch_level.count = count;
			gpu->Forward(p, parents.level, parent_transform, 0);
			gpu->Combine_products(p, PRODUCTS_SWAP, parent_transform, nodes.transform, pair_transform, count, true, scratch_level, 0);
			gpu->Extract_middle(scratch_level, shift, precision, parents.level.size, 2, nodes.level, 0);
		}
		else
		{
			//The exact truncated products need the nodes themselves, so they are written to the scratch level, which then
			//takes the place of the nodes.
			reserve(scratch_level.limbs, scratch_limb_capacity, count * nodes.level.stride);
			reserve(scratch_level.size, scratch_size_capacity, count);
			scratch_level.stride = nodes.level.stride;
			scratch_level.count = count;
			gpu->School_middle(parents.level, nodes.level, shift, precision, scratch_level, 0);
			std::swap(nodes.level.limbs, scratch_level.limbs);
			std::swap(nodes.level.size, scratch_level.size);
			std::swap(nodes.limb_capacity, scratch_limb_capacity);
			std::swap(nodes.size_capacity, scratch_size_capacity);
		}
	}
}

void Gpu_tree_backend::Leaf_cofactors()
{
	gpu_start();
	Depth& leaves = depth_data[levels - 1];
	Depth& parents = depth_data[levels - 2];
	const int K = Gpu_ntt::Leaf_kernel_limbs((int)leaf_limbs);
	if (K != 0)
	{
		reserve(cofactors.limbs, cofactor_limb_capacity, (size_t)num_leaves * K);
		reserve(cofactors.size, cofactor_size_capacity, (size_t)num_leaves);
		cofactors.stride = K;
		cofactors.count = num_leaves;
		if (gpu->Leaf_cofactors(parents.level, parents.bits, leaves.level, leaves.bits, (int)leaf_limbs, (uint32_t)guard, MAX_SQUARINGS_IN_CHECK, cofactors, 0))
		{
			classes_valid = checking;
			factors_pending = factors_valid = false;
			if (checking)
			{
				reserve(classes, classes_capacity, (size_t)num_leaves);
				reserve(large_primes, large_primes_capacity, 2 * (size_t)num_leaves);
				reserve(rho_list, rho_list_capacity, (size_t)num_leaves + 1);
				CUDA_CHECK(cudaMemsetAsync(rho_list, 0, sizeof(uint32_t)));
				//Cofactors of two large primes of 64 bits or more (large primes of 32 bits or more) have a list of their own.
				const bool wide = check.max_cofactor_bits > 63 && K >= 2;
				if (wide)
				{
					reserve(rho_list2, rho_list2_capacity, (size_t)num_leaves + 1);
					CUDA_CHECK(cudaMemsetAsync(rho_list2, 0, sizeof(uint32_t)));
				}
				k_classify<<<grid_size_leaves(num_leaves), 128>>>(cofactors.limbs, K, cofactors.size, num_leaves, check, pairs ? leaf_zero : NULL, classes,
					large_primes, rho_list + 1, rho_list, wide ? rho_list2 + 1 : NULL, wide ? rho_list2 : NULL);
				CUDA_CHECK(cudaGetLastError());
			}
			//The cofactors as numbers: only those that the CPU still needs, if they were checked (the classes and large primes are
			//copied after k_rho, by Finish_rho); otherwise all.
			size_t count = num_leaves;
			const uint32_t* leaf = NULL;
			if (checking)
			{
				reserve(gather_list, gather_list_capacity, (size_t)num_leaves + 1);
				reserve(gather_sizes, gather_sizes_capacity, (size_t)num_leaves);
				reserve(gather_limbs, gather_limbs_capacity, (size_t)num_leaves * K);
				CUDA_CHECK(cudaMemsetAsync(gather_list, 0, sizeof(uint32_t)));
				k_gather_cofactors<<<grid_size_leaves(num_leaves), 128>>>(classes, cofactors.limbs, cofactors.size, K, num_leaves, gather_list + 1, gather_list,
					gather_sizes, gather_limbs);
				CUDA_CHECK(cudaGetLastError());
				uint32_t gathered = 0;
				CUDA_CHECK(cudaMemcpy(&gathered, gather_list, sizeof(uint32_t), cudaMemcpyDeviceToHost));
				count = gathered;
				host_gather_list.resize(count);
				if (count > 0)
				{
					CUDA_CHECK(cudaMemcpy(host_gather_list.data(), gather_list + 1, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
				}
				leaf = host_gather_list.data();
			}
			host_limbs.resize(count * K);
			host_sizes.resize(count);
			if (count > 0)
			{
				CUDA_CHECK(cudaMemcpy(host_limbs.data(), checking ? gather_limbs : cofactors.limbs, count * K * sizeof(uint64_t), cudaMemcpyDeviceToHost));
				CUDA_CHECK(cudaMemcpy(host_sizes.data(), checking ? gather_sizes : cofactors.size, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
			}
			parallel_for((int)count, 4096, [&](int j)
			{
				mpz_ptr a = cofactor[(leaf != NULL) ? leaf[j] : j].get_mpz_t();
				const int n = (int)host_sizes[j];
				if (a->_mp_alloc < n)
				{
					mpz_realloc2(a, n * GMP_LIMB_BITS);
				}
				memcpy(a->_mp_d, host_limbs.data() + (size_t)j * K, n * sizeof(uint64_t));
				a->_mp_size = n;
			});
			if (checking)
			{
				//Rho on the cofactors that need it, which is slow on the GPU (long chains of dependent products) but uses few of its
				//multiprocessors: the thread that checks the batch waits for it, so that this one can go on with the next batch. Until
				//then those cofactors are LEAF_TINYQS, and they are among the ones copied above.
				CUDA_CHECK(cudaEventRecord(classified, 0));
				CUDA_CHECK(cudaStreamWaitEvent(rho_stream, classified, 0));
				reserve(rho_next, rho_next_capacity, 2);
				CUDA_CHECK(cudaMemsetAsync(rho_next, 0, 2 * sizeof(uint32_t), rho_stream));
				const unsigned int rho_blocks = (unsigned int)std::min<size_t>(8192, std::max<size_t>(8, (size_t)num_leaves / (FACTOR_VALUES_PER_THREAD * FACTOR_THREADS)));
				launch_rho_warp<1>(rho_lanes(), rho_blocks, rho_stream, cofactors.limbs, K, rho_list + 1, rho_list, rho_next, check, classes, large_primes);
				if (check.max_cofactor_bits > 63 && K >= 2)
				{
					//The cofactors of two limbs with ECM (NFS_ECM=0: rho, as before).
					if (ecm_enabled())
					{
						launch_ecm(ecm_lanes(), rho_blocks, rho_stream, cofactors.limbs, K, rho_list2 + 1, rho_list2, rho_next + 1, check, classes, large_primes,
							ecm_plan(check.max_cofactor_bits));
					}
					else
					{
						launch_rho_warp<2>(rho_lanes(), rho_blocks, rho_stream, cofactors.limbs, K, rho_list2 + 1, rho_list2, rho_next + 1, check, classes, large_primes);
					}
				}
				CUDA_CHECK(cudaGetLastError());
				CUDA_CHECK(cudaEventRecord(rho_done, rho_stream));
				rho_pending = true;
			}
			if (factoring)
			{
				//Then the factoring of the smooth leaves for the output, after rho on the same stream.
				Start_factoring(K);
			}
			return;
		}
	}
	//Large leaves: on the CPU, from the fractions of their parents. Their cofactors are not checked here.
	classes_valid = false;
	factors_pending = factors_valid = false;
	Download(levels - 2);
	Cpu_tree_backend::Leaf_cofactors();
}

#define OTHER_JOB_CAPACITY 4096 //norms of a job for which the memory is allocated up front (a batch of 2^19 relations has about 1500)

//The factoring of the other side's norms of the relations found, as jobs apart from the trees: a job (the relations found in a batch)
//is copied to the GPU, and its norms computed and factored (k_other_norms, launch_factoring), on a stream of its own,
//so that the jobs of several batches run at once. A norm takes several splits by Pollard rho, which take
//tens of ms while the trees keep the GPU busy, so the results are only waited for when the relations are written, and the batches
//go on meanwhile. Submit is called by one thread, and Results by one thread, in the order of the jobs.
class Gpu_other_side_factoring : public Other_side_factoring
{
public:
	Gpu_other_side_factoring(const std::vector<uint64_t>& words, int degree, int coefficient_bits);
	~Gpu_other_side_factoring();
	int Submit(const long long* a, const long long* b, int count);
	int Submit_values(const unsigned long long* limbs, const unsigned int* sizes, int count);
	void Results(int job, std::vector<int>& counts, std::vector<unsigned int>& offsets, std::vector<unsigned long long>& primes);
	void Set_prime_bits(int bits);

private:
	uint64_t factor_limit, max_prime;
	struct Job
	{
		cudaStream_t stream;
		cudaEvent_t done;
		bool busy; //submitted, and its results not taken yet
		int count;
		Pinned<int64_t> host_ab; //a and b of the norms
		Pinned<uint64_t> host_values; //or the values themselves (Submit_values)
		Pinned<uint32_t> host_sizes;
		Pinned<uint32_t> host_header; //the number of norms, and the room their factors need in the pool
		Pinned<int> host_counts;
		Pinned<uint32_t> host_offsets;
		Pinned<uint64_t> host_primes;
		int64_t* ab;
		uint64_t* values;
		uint32_t *header, *list, *sizes, *offsets;
		uint64_t* primes;
		int* counts;
		Factor_record* records;
		uint32_t* next; //the counters of the walks
		size_t capacity; //norms
	};
	void Reserve(Job& j, size_t count);
	int Launch(const long long* a, const long long* b, const unsigned long long* limbs, const unsigned int* sizes, int count);
	Job jobs[OTHER_JOBS];
	long long submitted, taken;
	std::mutex lock;
	std::condition_variable changed;
	uint64_t* coefficients;
	int degree, coefficient_bits;
};

void Gpu_other_side_factoring::Set_prime_bits(int bits)
{
	//Primes below 2^32 are found in any case, as before, also if the bound says less (a polynomial file with a large prime bound
	//that is lower than the one the relations were sieved with): the walks are as long as primes of 32 bits need, or of the bound.
	const int most = (bits > 32 && bits <= 62) ? bits : 32;
	factor_limit = factor_rho_limit(1ULL << most);
	max_prime = (1ULL << most) - 1;
}

Gpu_other_side_factoring::Gpu_other_side_factoring(const std::vector<uint64_t>& words, int degree, int coefficient_bits)
	: submitted(0), taken(0), degree(degree), coefficient_bits(coefficient_bits)
{
	factor_limit = factor_rho_limit(1ULL << 32);
	max_prime = (1ULL << 32) - 1;
	gpu_start();
	set_trial_primes();
	CUDA_CHECK(cudaMalloc(&coefficients, words.size() * sizeof(uint64_t)));
	CUDA_CHECK(cudaMemcpy(coefficients, words.data(), words.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
	//At the highest priority, which was a few percent faster: the jobs are small, and their results are waited for.
	int least_priority = 0, greatest_priority = 0;
	CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
	for (Job& j : jobs)
	{
		CUDA_CHECK(cudaStreamCreateWithPriority(&j.stream, cudaStreamNonBlocking, greatest_priority));
		CUDA_CHECK(cudaEventCreateWithFlags(&j.done, cudaEventDisableTiming | cudaEventBlockingSync));
		j.busy = false;
		j.count = 0;
		j.ab = NULL;
		j.values = NULL;
		j.header = j.list = j.sizes = j.offsets = NULL;
		j.primes = NULL;
		j.counts = NULL;
		j.records = NULL;
		j.capacity = 0;
		CUDA_CHECK(cudaMalloc(&j.header, 2 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&j.next, 8 * sizeof(uint32_t)));
		j.host_header.resize(2);
		Reserve(j, OTHER_JOB_CAPACITY);
	}
	//The coefficients too are on the GPU before the first job.
	CUDA_CHECK(cudaDeviceSynchronize());
}

//Room for count norms in a job, their factors, and the list of them (0, 1, ...), which k_other_norms and the factoring take.
//The memory is allocated up front, so that it is not freed and allocated while the GPU is busy.
void Gpu_other_side_factoring::Reserve(Job& j, size_t count)
{
	if (count <= j.capacity)
	{
		return;
	}
	cudaFree(j.ab);
	cudaFree(j.values);
	cudaFree(j.list);
	cudaFree(j.sizes);
	cudaFree(j.offsets);
	cudaFree(j.primes);
	cudaFree(j.counts);
	cudaFree(j.records);
	CUDA_CHECK(cudaMalloc(&j.records, count * sizeof(Factor_record)));
	CUDA_CHECK(cudaMalloc(&j.ab, 2 * count * sizeof(int64_t)));
	CUDA_CHECK(cudaMalloc(&j.values, count * FACTOR_LIMBS * sizeof(uint64_t)));
	CUDA_CHECK(cudaMalloc(&j.list, count * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&j.sizes, count * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&j.offsets, count * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&j.primes, count * FACTOR_POOL_PER_VALUE * sizeof(uint64_t)));
	CUDA_CHECK(cudaMalloc(&j.counts, count * sizeof(int)));
	std::vector<uint32_t> identity(count);
	for (size_t i = 0; i < count; i++)
	{
		identity[i] = (uint32_t)i;
	}
	//On the stream of the job, and waited for: cudaMemcpy from memory that is not page-locked can return before the data is on the
	//GPU, and the kernels of the job (on its own stream) then read a list that is not there yet.
	CUDA_CHECK(cudaMemcpyAsync(j.list, identity.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice, j.stream));
	CUDA_CHECK(cudaStreamSynchronize(j.stream));
	j.host_ab.resize(2 * count);
	j.host_values.resize(count * FACTOR_LIMBS);
	j.host_sizes.resize(count);
	j.host_counts.resize(count);
	j.host_offsets.resize(count);
	j.host_primes.resize(count * FACTOR_POOL_PER_VALUE);
	j.capacity = count;
}

Gpu_other_side_factoring::~Gpu_other_side_factoring()
{
	for (Job& j : jobs)
	{
		cudaStreamSynchronize(j.stream);
		cudaFree(j.ab);
		cudaFree(j.values);
		cudaFree(j.header);
		cudaFree(j.list);
		cudaFree(j.sizes);
		cudaFree(j.offsets);
		cudaFree(j.primes);
		cudaFree(j.counts);
		cudaFree(j.records);
		cudaFree(j.next);
		cudaEventDestroy(j.done);
		cudaStreamDestroy(j.stream);
	}
	cudaFree(coefficients);
}

//Start a job: the norms of the relations (a, b) and their factors, FACTOR_POOL_PER_VALUE each on average at most. Waits for the oldest job's results to be
//taken if all OTHER_JOBS are in use. Returns the number of the job.
int Gpu_other_side_factoring::Submit(const long long* a, const long long* b, int count)
{
	return Launch(a, b, NULL, NULL, count);
}

int Gpu_other_side_factoring::Submit_values(const unsigned long long* limbs, const unsigned int* sizes, int count)
{
	return Launch(NULL, NULL, limbs, sizes, count);
}

//A job of the norms of (a, b), or (if a is NULL) of the values given.
int Gpu_other_side_factoring::Launch(const long long* a, const long long* b, const unsigned long long* limbs, const unsigned int* sizes, int count)
{
	std::unique_lock<std::mutex> guard(lock);
	changed.wait(guard, [&] { return submitted - taken < OTHER_JOBS; });
	const long long number = submitted;
	Job& j = jobs[number % OTHER_JOBS];
	guard.unlock();

	gpu_start();
	Reserve(j, (size_t)count + count / 4);
	j.count = count;
	for (int i = 0; i < count && a != NULL; i++)
	{
		j.host_ab[2 * (size_t)i] = a[i];
		j.host_ab[2 * (size_t)i + 1] = b[i];
	}
	if (a == NULL && count > 0)
	{
		memcpy(j.host_values.data(), limbs, (size_t)count * FACTOR_LIMBS * sizeof(uint64_t));
		memcpy(j.host_sizes.data(), sizes, (size_t)count * sizeof(uint32_t));
	}
	j.host_header[0] = (uint32_t)count;
	j.host_header[1] = 0;
	if (count > 0)
	{
		const uint32_t pool = (uint32_t)count * FACTOR_POOL_PER_VALUE; //values whose factors do not fit are left to the CPU
		CUDA_CHECK(cudaMemcpyAsync(j.header, j.host_header.data(), 2 * sizeof(uint32_t), cudaMemcpyHostToDevice, j.stream));
		if (a != NULL)
		{
			CUDA_CHECK(cudaMemcpyAsync(j.ab, j.host_ab.data(), 2 * (size_t)count * sizeof(int64_t), cudaMemcpyHostToDevice, j.stream));
			k_other_norms<<<(count + 127) / 128, 128, 0, j.stream>>>(j.list, j.header, j.ab, coefficients, degree, coefficient_bits, j.values, j.sizes);
		}
		else
		{
			CUDA_CHECK(cudaMemcpyAsync(j.values, j.host_values.data(), (size_t)count * FACTOR_LIMBS * sizeof(uint64_t), cudaMemcpyHostToDevice, j.stream));
			CUDA_CHECK(cudaMemcpyAsync(j.sizes, j.host_sizes.data(), (size_t)count * sizeof(uint32_t), cudaMemcpyHostToDevice, j.stream));
		}
		launch_factoring(j.list, j.header, (size_t)count, j.values, FACTOR_LIMBS, j.sizes, NULL, factor_limit, max_prime, j.records, (uint32_t)j.capacity, j.next,
			j.counts, j.offsets, j.primes, j.header + 1, pool, j.stream);
		CUDA_CHECK(cudaMemcpyAsync(j.host_counts.data(), j.counts, (size_t)count * sizeof(int), cudaMemcpyDeviceToHost, j.stream));
		CUDA_CHECK(cudaMemcpyAsync(j.host_offsets.data(), j.offsets, (size_t)count * sizeof(uint32_t), cudaMemcpyDeviceToHost, j.stream));
		CUDA_CHECK(cudaMemcpyAsync(j.host_header.data(), j.header, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, j.stream));
	}
	CUDA_CHECK(cudaEventRecord(j.done, j.stream));

	guard.lock();
	j.busy = true;
	submitted++;
	return (int)(number % (1LL << 30));
}

//The factors of the norms of a job, in the order they were submitted: for norm i, counts[i] of them (or -1 if it was not factored)
//from offsets[i] in primes, in increasing order. The jobs must be taken in the order they were submitted.
void Gpu_other_side_factoring::Results(int job, std::vector<int>& counts, std::vector<unsigned int>& offsets, std::vector<unsigned long long>& primes)
{
	Job& j = jobs[(taken % (1LL << 30)) % OTHER_JOBS];
	if (job != (int)(taken % (1LL << 30)) || !j.busy)
	{
		fprintf(stderr, "Gpu_other_side_factoring: results of job %d taken out of order\n", job);
		exit(3);
	}
	gpu_start();
	CUDA_CHECK(cudaEventSynchronize(j.done));
	counts.assign(j.host_counts.data(), j.host_counts.data() + j.count);
	offsets.assign(j.host_offsets.data(), j.host_offsets.data() + j.count);
	//The factors that the job found: the part of the pool that is used.
	const size_t used = (j.count > 0) ? std::min<size_t>(j.host_header[1], (size_t)j.count * FACTOR_POOL_PER_VALUE) : 0;
	if (used > 0)
	{
		CUDA_CHECK(cudaMemcpy(j.host_primes.data(), j.primes, used * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	}
	primes.assign(j.host_primes.data(), j.host_primes.data() + used);
	{
		std::lock_guard<std::mutex> guard(lock);
		j.busy = false;
		taken++;
	}
	changed.notify_all();
}

//The polynomial of the other side, as numbers of OTHER_WIDTH limbs in two's complement, if it is small enough: k_other_norms then
//computes the norms for a and b of up to (64 OTHER_WIDTH - 5 - coefficient bits) / degree bits.
Other_side_factoring* create_gpu_other_side_factoring(const std::vector<mpz_class>& coefficients)
{
	const int degree = (int)coefficients.size() - 1;
	if (degree < 1 || degree > OTHER_MAX_DEGREE)
	{
		return NULL;
	}
	int bits = 0;
	std::vector<uint64_t> words((size_t)(degree + 1) * OTHER_WIDTH, 0);
	for (int e = 0; e <= degree; e++)
	{
		mpz_srcptr c = coefficients[e].get_mpz_t();
		const int c_bits = (int)mpz_sizeinbase(c, 2);
		if (c_bits + degree * 32 + 4 > 64 * OTHER_WIDTH - 1)
		{
			return NULL; //too large even for a and b of 32 bits
		}
		bits = (c_bits > bits) ? c_bits : bits;
		uint64_t* x = &words[(size_t)e * OTHER_WIDTH];
		for (size_t k = 0; k < mpz_size(c); k++)
		{
			x[k] = mpz_getlimbn(c, k);
		}
		if (mpz_sgn(c) < 0)
		{
			uint64_t carry = 1;
			for (int k = 0; k < OTHER_WIDTH; k++)
			{
				x[k] = ~x[k] + carry;
				carry = (x[k] < carry);
			}
		}
	}
	return new Gpu_other_side_factoring(words, degree, bits);
}

//The GPU used, chosen by gpu_init. Each host thread has its own current device, so the threads that use the GPU set it first
//(gpu_start).
static int gpu_device = -1;
static thread_local bool gpu_device_set = false;

bool gpu_init(int device)
{
	int count = 0;
	cudaError_t error = cudaGetDeviceCount(&count);
	if (error != cudaSuccess || count == 0)
	{
		printf("This is the GPU build of NFS_factory, but no CUDA GPU was found (%s).\n", (error != cudaSuccess) ? cudaGetErrorString(error) : "no devices");
		printf("Use the CPU build (NFS_factory) on this computer, or set backend: mpir in the polynomial file.\n");
		return false;
	}
	if (device < 0 || device >= count)
	{
		printf("There is no GPU %d: this computer has %d CUDA GPU%s, numbered from 0.\n", device, count, (count > 1) ? "s" : "");
		return false;
	}
	cudaDeviceProp properties;
	CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
	CUDA_CHECK(cudaSetDevice(device));
	//The threads that wait for the GPU sleep instead of spinning, which leaves the CPU to the threads that check the batches
	//(the waits get a little longer).
	CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
	cudaFuncAttributes attributes;
	cudaError_t image = cudaFuncGetAttributes(&attributes, k_list_smooth);
	if (image != cudaSuccess)
	{
		printf("GPU %d (%s) has compute capability %d.%d, which this build of NFS_factory has no code for.\n", device, properties.name, properties.major, properties.minor);
		return false;
	}
	gpu_device = device;
	gpu_device_set = true;
	printf("GPU %d: %s, compute capability %d.%d, %.1f GB.\n", device, properties.name, properties.major, properties.minor, properties.totalGlobalMem / 1e9);
	return true;
}

//Before a thread uses the GPU.
static void gpu_start()
{
	if (gpu_device < 0 && !gpu_init(0))
	{
		exit(3);
	}
	if (!gpu_device_set)
	{
		CUDA_CHECK(cudaSetDevice(gpu_device));
		gpu_device_set = true;
	}
}

//The product of n factors on the GPU, for the prime products: a product tree whose leaves are products of up to
//PRODUCT_LEAF_FACTORS factors, computed on the CPU, with one batched step per depth as in Build_product_tree: schoolbook
//products for small nodes and NTT products above. A depth beyond the longest transform is finished on the CPU.
#define PRODUCT_LEAF_FACTORS 16
void gpu_product_list(const uint32_t* factors, size_t n, mpz_class& result)
{
	gpu_start();
	const size_t leaves = (n + PRODUCT_LEAF_FACTORS - 1) / PRODUCT_LEAF_FACTORS;
	size_t count = 2;
	while (count < leaves)
	{
		count *= 2;
	}
	const size_t leaf_stride = PRODUCT_LEAF_FACTORS / 2 + 1;
	std::vector<uint64_t> host_limbs(count * leaf_stride, 0);
	std::vector<uint32_t> host_sizes(count, 1);
	for (size_t r = 0; r < count; r++)
	{
		mp_limb_t* a = (mp_limb_t*)host_limbs.data() + r * leaf_stride;
		mp_size_t size = 1;
		a[0] = 1;
		for (size_t k = r * PRODUCT_LEAF_FACTORS; k < n && k < (r + 1) * PRODUCT_LEAF_FACTORS; k++)
		{
			mp_limb_t carry = mpn_mul_1(a, a, size, factors[k]);
			if (carry != 0)
			{
				a[size++] = carry;
			}
		}
		host_sizes[r] = (uint32_t)size;
	}

	Gpu_ntt gpu;
	Gpu_level level[2];
	size_t limb_capacity[2] = { 0, 0 }, size_capacity[2] = { 0, 0 }, bits_capacity = 0, x_capacity = 0, y_capacity = 0;
	uint32_t *bits = NULL, *X = NULL, *Y = NULL;
	for (int k = 0; k < 2; k++)
	{
		level[k].limbs = NULL;
		level[k].size = NULL;
	}
	reserve(level[0].limbs, limb_capacity[0], host_limbs.size());
	reserve(level[0].size, size_capacity[0], count);
	level[0].stride = leaf_stride;
	level[0].count = count;
	CUDA_CHECK(cudaMemcpy(level[0].limbs, host_limbs.data(), host_limbs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(level[0].size, host_sizes.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice));

	int cur = 0;
	while (level[cur].count > 1)
	{
		Gpu_level& children = level[cur];
		Gpu_level& parents = level[1 - cur];
		const size_t pairs = children.count / 2;
		reserve(bits, bits_capacity, children.count);
		gpu.Bits(children, bits, 0);
		std::vector<uint32_t> host_bits(children.count);
		CUDA_CHECK(cudaMemcpy(host_bits.data(), bits, children.count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
		const uint32_t max_bits = *std::max_element(host_bits.begin(), host_bits.end());
		reserve(parents.size, size_capacity[1 - cur], pairs);
		parents.count = pairs;
		Ntt_plan plan;
		if (max_bits < TREE_NTT_MIN_CHILD_BITS)
		{
			parents.stride = 2 * children.stride;
			reserve(parents.limbs, limb_capacity[1 - cur], pairs * parents.stride);
			gpu.School_products(children, parents, 0);
		}
		else if (ntt_plan_product(plan, max_bits, max_bits))
		{
			const size_t T = plan.Length();
			reserve(X, x_capacity, (size_t)plan.primes * children.count * T);
			reserve(Y, y_capacity, (size_t)plan.primes * pairs * T);
			parents.stride = Gpu_ntt::Combine_limbs(plan);
			reserve(parents.limbs, limb_capacity[1 - cur], pairs * parents.stride);
			gpu.Forward(plan, children, X, 0);
			gpu.Combine_products(plan, PRODUCTS_ADJACENT, NULL, X, Y, pairs, false, parents, 0);
		}
		else
		{
			break; //Beyond the longest transform.
		}
		cur = 1 - cur;
	}

	//The numbers of the last depth, multiplied on the CPU if there is more than one.
	Gpu_level& top = level[cur];
	host_limbs.resize(top.count * top.stride);
	host_sizes.resize(top.count);
	CUDA_CHECK(cudaMemcpy(host_limbs.data(), top.limbs, host_limbs.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(host_sizes.data(), top.size, top.count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
	std::vector<mpz_class> part(top.count);
	for (size_t r = 0; r < top.count; r++)
	{
		mpz_import(part[r].get_mpz_t(), host_sizes[r], -1, sizeof(uint64_t), 0, 0, host_limbs.data() + r * top.stride);
	}
	for (size_t width = 1; width < top.count; width *= 2)
	{
		for (size_t r = 0; r + width < top.count; r += 2 * width)
		{
			part[r] *= part[r + width];
		}
	}
	result = part[0];

	for (int k = 0; k < 2; k++)
	{
		cudaFree(level[k].limbs);
		cudaFree(level[k].size);
	}
	cudaFree(bits);
	cudaFree(X);
	cudaFree(Y);
}

//As many trees as fit in 70 % of the free memory of the GPU (the rest is left for the second stage, the products of the setup,
//and other programs), less memory.reserve (for the batch check of the other side's norms, which comes later), from 1 to
//memory.max_slots. A tree takes about 20 to 25 bytes per bit of its leaves, measured for 17 to 21 levels, and about 150 bytes per
//leaf for the checks of the cofactors and the factoring of the relations found; with a large prime product, memory.slot_extra
//more per batch. The fixed memory of a large prime product (memory.fixed) comes out of the 30 % first, of which at least 8 % stay
//free (unless memory.keep_headroom). For alim 2^32 (a prime product of 5 Gbit) on an RTX 5090 and 4090, measured: 14.6 GB and
//3.2 GB per batch of 21 levels with superroot, 6 GB and 6.1 GB per batch without.
static double gpu_free_bytes(double* total)
{
	gpu_start();
	size_t free_bytes = 0, total_bytes = 0;
	if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
	{
		return -1;
	}
	if (total != NULL)
	{
		*total = (double)total_bytes;
	}
	return (double)free_bytes;
}

static double gpu_tree_bytes(int levels, int max_bits_in_input, const Gpu_plan_memory& memory)
{
	return (memory.bytes_per_bit * max_bits_in_input + 150.0) * (double)((size_t)1 << (levels - 1)) + 64e6 + memory.slot_extra;
}

static double gpu_usable_bytes(double free_bytes, const Gpu_plan_memory& memory)
{
	const double headroom = memory.keep_headroom ? 0.3 * free_bytes : std::max(0.3 * free_bytes - memory.fixed, 0.08 * free_bytes);
	return free_bytes - headroom - memory.reserve - memory.fixed;
}

int gpu_trees_that_fit(int levels, int max_bits_in_input, const Gpu_plan_memory& memory)
{
	const double free_bytes = gpu_free_bytes(NULL);
	if (free_bytes < 0)
	{
		return 1;
	}
	const double usable = gpu_usable_bytes(free_bytes, memory);
	return (usable > 0) ? (int)std::min(1e6, usable / gpu_tree_bytes(levels, max_bits_in_input, memory)) : 0;
}

int gpu_pipeline(int levels, int max_bits_in_input, bool report, const Gpu_plan_memory& memory)
{
	double total_bytes = 0;
	const double free_bytes = gpu_free_bytes(&total_bytes);
	if (free_bytes < 0)
	{
		return 2;
	}
	const double tree_bytes = gpu_tree_bytes(levels, max_bits_in_input, memory);
	const double usable = gpu_usable_bytes(free_bytes, memory);
	int trees = (usable > 0) ? (int)std::min(1e6, usable / tree_bytes) : 0;
	if (trees < 1 && report)
	{
		printf("GPU: %.1f GB free may not be enough for a tree of about %.2f GB%s; treelevels in the polynomial file can make it smaller.\n", free_bytes / 1e9, tree_bytes / 1e9,
			(memory.fixed >= 1e9) ? " and the prime product" : "");
	}
	trees = (trees < 1) ? 1 : ((trees > memory.max_slots) ? memory.max_slots : trees);
	if (report)
	{
		char fixed[64] = "";
		if (memory.fixed >= 1e9)
		{
			snprintf(fixed, sizeof fixed, " and %.1f GB for the prime product", memory.fixed / 1e9);
		}
		printf("GPU: %.1f of %.1f GB free, about %.2f GB per tree%s: %d batches in progress at once.\n", free_bytes / 1e9, total_bytes / 1e9, tree_bytes / 1e9, fixed, trees);
	}
	return trees;
}

Tree_backend* create_gpu_tree_backend(int levels, int max_bits_in_input)
{
	gpu_start();
	return new Gpu_tree_backend(levels, max_bits_in_input);
}

#define SUPER_EXTRA_GUARD 16 //guard bits of the tree over the roots beyond those of the batches' trees (its own few truncations)
//The most bits of the roots of one tree over roots (see Super_worker): 2^31, or 2^NFS_SUPER_LOG_BITS (28 to 31).
static mp_bitcnt_t super_max_bits()
{
	static const mp_bitcnt_t bits = []
	{
		const char* v = getenv("NFS_SUPER_LOG_BITS");
		const int x = (v != NULL) ? atoi(v) : 31;
		return (mp_bitcnt_t)1 << std::max(28, std::min(31, x));
	}();
	return bits;
}
#define SUPER_MAX_BITS super_max_bits()
//The scaled remainder tree over the roots of a group of batches, on the GPU (superroot): the product tree of the roots, the fraction
//of its root from the prime product (Gpu_root::Compute, which takes the large products to the large NTT), and the fractions of the
//nodes down to the leaves, each from its parent's times its sibling, keeping bits(node) + guard bits, as in the batches' trees
//(Cpu_tree_backend::Remainder_pair). Only the roots go to the GPU and the fractions of the leaves (the batches) come back.
class Gpu_super
{
public:
	//On a stream of the highest priority: the trees over roots are long chains of dependent steps, which otherwise wait behind
	//the kernels of the batches' trees and checks.
	Gpu_super() : root(&ntt)
	{
		int least = 0, greatest = 0;
		CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
		CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest));
		root.Set_stream(stream);
	}
	~Gpu_super()
	{
		cudaStreamSynchronize(stream);
		cudaStreamDestroy(stream);
	}

	//out[i] = floor((P mod X_i) 2^(bits(X_i) + guard) / X_i), or one less, for the roots X_i.
	void Fractions(const std::vector<const mpz_class*>& roots, mpz_srcptr P, mp_bitcnt_t guard, std::vector<mpz_class>& out)
	{
		gpu_start();
		const int K = (int)roots.size();
		int leaves = 2, L = 2;
		while (leaves < K)
		{
			leaves *= 2;
			L++;
		}
		const mp_bitcnt_t G = guard + SUPER_EXTRA_GUARD;
		//The numbers stay allocated from group to group (cudaFree would wait for the whole GPU).
		if ((int)node.size() < L)
		{
			node.resize(L);
			frac.resize(L);
		}
		std::vector<std::vector<mp_bitcnt_t>> bits(L);
		for (int d = 0; d < L; d++)
		{
			while ((int)node[d].size() < (1 << d))
			{
				node[d].emplace_back(new Gpu_number);
				frac[d].emplace_back(new Gpu_number);
			}
			bits[d].assign(1 << d, 0);
		}
		mpz_class one = 1;
		for (int i = 0; i < leaves; i++)
		{
			mpz_srcptr v = (i < K) ? roots[i]->get_mpz_t() : one.get_mpz_t();
			root.From_mpz(*node[L - 1][i], v, 1);
			bits[L - 1][i] = mpz_sizeinbase(v, 2);
		}
		for (int d = L - 2; d >= 0; d--)
		{
			for (int i = 0; i < (1 << d); i++)
			{
				Gpu_number& c0 = *node[d + 1][2 * i];
				Gpu_number& c1 = *node[d + 1][2 * i + 1];
				root.Multiply(*node[d][i], c0.d, c0.n, c1.d, c1.n);
				bits[d][i] = root.Bits(node[d][i]->d, node[d][i]->n);
			}
		}
		const mp_bitcnt_t xb = bits[0][0];
		root.Compute(*frac[0][0], node[0][0]->d, (size_t)((xb + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS), xb, xb + G, P);
		for (int d = 1; d < L; d++)
		{
			for (int i = 0; i < (1 << d); i++)
			{
				const Gpu_number& y = *frac[d - 1][i / 2];
				const Gpu_number& sib = *node[d][i ^ 1];
				root.Multiply(product, y.d, y.n, sib.d, sib.n);
				const mp_bitcnt_t pb = bits[d - 1][i / 2], cb = bits[d][i];
				Gpu_number& f = *frac[d][i];
				f.Resize((size_t)((cb + G + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS) + 1);
				ntt.Shift(f.d, f.n, product.d, product.n, (long long)(pb - cb), cb + G, false, stream);
			}
		}
		out.resize(K);
		for (int i = 0; i < K; i++)
		{
			const mp_bitcnt_t cb = bits[L - 1][i];
			t.Resize((size_t)((cb + guard + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS) + 1);
			ntt.Shift(t.d, t.n, frac[L - 1][i]->d, frac[L - 1][i]->n, (long long)SUPER_EXTRA_GUARD, cb + guard, false, stream);
			root.To_mpz(out[i].get_mpz_t(), t.d, t.n);
		}
		CUDA_CHECK(cudaStreamSynchronize(stream));
	}

private:
	Gpu_ntt ntt;
	Gpu_root root;
	cudaStream_t stream;
	std::vector<std::vector<std::unique_ptr<Gpu_number>>> node, frac;
	Gpu_number product, t;
};

//------------------------------------------------------------------------------------------------------------- Root_service
namespace
{

//The products of the scaled remainder tree over the roots of a group of batches: the large ones on the GPU with the large NTT
//(Big_engine, shared with Gpu_root, one product at a time), the others with MPIR. result may be a or b.
class Big_tree_products : public Tree_products
{
public:
	~Big_tree_products()
	{
		cudaFree(da);
		cudaFree(db);
		cudaFree(dout);
	}

	void Multiply(mpz_ptr result, mpz_srcptr a, mpz_srcptr b)
	{
		const size_t na = mpz_size(a), nb = mpz_size(b);
		if (na == 0 || nb == 0)
		{
			mpz_set_ui(result, 0);
			return;
		}
		const bool negative = (mpz_sgn(a) < 0) != (mpz_sgn(b) < 0);
		if (!Gpu_product(result, a, na, b, nb, false, 0))
		{
			mpz_mul(result, a, b);
			return;
		}
		if (negative)
		{
			mpz_neg(result, result);
		}
	}

	mp_bitcnt_t Product_mod(mpz_ptr result, mpz_srcptr y, mpz_srcptr x, mp_bitcnt_t min_L)
	{
		mp_bitcnt_t need = min_L;
		need = std::max<mp_bitcnt_t>(need, mpz_sizeinbase(y, 2));
		need = std::max<mp_bitcnt_t>(need, mpz_sizeinbase(x, 2));
		const int n = big_log((size_t)((need + GMP_LIMB_BITS - 1) / GMP_LIMB_BITS));
		const mp_bitcnt_t L = (mp_bitcnt_t)GMP_LIMB_BITS << n;
		if (mpz_sgn(y) == 0 || mpz_sgn(x) == 0)
		{
			mpz_set_ui(result, 0);
			return L;
		}
		if (!Gpu_product(result, y, mpz_size(y), x, mpz_size(x), true, n))
		{
			//modulo 2^L - 1 on the CPU
			mpz_class t, hi;
			mpz_mul(t.get_mpz_t(), y, x);
			while (mpz_sizeinbase(t.get_mpz_t(), 2) > L)
			{
				mpz_tdiv_q_2exp(hi.get_mpz_t(), t.get_mpz_t(), L);
				mpz_tdiv_r_2exp(t.get_mpz_t(), t.get_mpz_t(), L);
				t += hi;
			}
			mpz_set(result, t.get_mpz_t());
		}
		//2^L - 1 is 0
		mpz_class m;
		mpz_ui_pow_ui(m.get_mpz_t(), 2, L);
		m -= 1;
		if (mpz_cmp(result, m.get_mpz_t()) == 0)
		{
			mpz_set_ui(result, 0);
		}
		return L;
	}

	void Middle_product_pair(mpz_ptr result0, mpz_ptr result1, mpz_srcptr y, mpz_srcptr x0, mpz_srcptr x1, mp_bitcnt_t shift0, mp_bitcnt_t shift1, mp_bitcnt_t precision)
	{
		mpz_class t;
		Multiply(t.get_mpz_t(), y, x0);
		mpz_tdiv_r_2exp(t.get_mpz_t(), t.get_mpz_t(), precision);
		mpz_tdiv_q_2exp(result0, t.get_mpz_t(), shift0);
		Multiply(t.get_mpz_t(), y, x1);
		mpz_tdiv_r_2exp(t.get_mpz_t(), t.get_mpz_t(), precision);
		mpz_tdiv_q_2exp(result1, t.get_mpz_t(), shift1);
	}

private:
	uint64_t *da = nullptr, *db = nullptr, *dout = nullptr;
	size_t cap_a = 0, cap_b = 0, cap_out = 0;

	//result = |a| |b| (linear), or modulo 2^(64 2^n) - 1 (cyclic), on the GPU; false if the product is small or beyond the engine.
	bool Gpu_product(mpz_ptr result, mpz_srcptr a, size_t na, mpz_srcptr b, size_t nb, bool cyclic, int n)
	{
		if (!cyclic)
		{
			n = big_log(na + nb);
		}
		if (n < BIG_NTT_MIN_LOG || na < 256 || nb < 256)
		{
			return false;
		}
		Big_engine& g = big_engine();
		std::lock_guard<std::mutex> guard(g.lock);
		if (n > g.nF && !g.Reserve(n))
		{
			return false;
		}
		const size_t nout = cyclic ? ((size_t)1 << n) : na + nb;
		reserve(da, cap_a, na);
		reserve(db, cap_b, nb);
		reserve(dout, cap_out, nout);
		CUDA_CHECK(cudaMemcpy(da, a->_mp_d, na * sizeof(uint64_t), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMemcpy(db, b->_mp_d, nb * sizeof(uint64_t), cudaMemcpyHostToDevice));
		g.E.fwd(db, (long)nb, bigntt::NOF, n, g.T, cudaStreamPerThread);
		g.E.mul(da, (long)na, bigntt::NOF, g.T, n, dout, (long)nout, cyclic, cudaStreamPerThread);
		CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
		if (result->_mp_alloc < (int)nout + 1)
		{
			mpz_realloc2(result, (nout + 1) * GMP_LIMB_BITS);
		}
		CUDA_CHECK(cudaMemcpy(result->_mp_d, dout, nout * sizeof(uint64_t), cudaMemcpyDeviceToHost));
		size_t m = nout;
		while (m > 0 && result->_mp_d[m - 1] == 0)
		{
			m--;
		}
		result->_mp_size = (int)m;
		return true;
	}
};

//The scaled remainder tree over the roots of a group (its leaves), with more guard bits, and the fractions of its leaves.
class Super_tree : public Cpu_tree_backend
{
public:
	Super_tree(int levels, mp_bitcnt_t g) : Cpu_tree_backend(new Big_tree_products, levels, 64, false)
	{
		guard = g;
	}

	//The fraction of leaf i scaled by 2^(bits(N_i) + guard), after Scaled_root and Remainder_tree, as in Leaf_cofactors.
	void Leaf_fraction(int leaf, mpz_ptr out)
	{
		const int i = first_leaf + leaf;
		const int parent = (i - 1) / 2;
		const int sibling = (i % 2 == 1) ? i + 1 : i - 1;
		products->Multiply(out, node[parent].get_mpz_t(), node[sibling].get_mpz_t());
		mpz_tdiv_r_2exp(out, out, node_bits[parent] + guard);
		mpz_tdiv_q_2exp(out, out, node_bits[parent] - node_bits[i]);
	}
};

class Root_service_impl : public Root_service
{
public:
	Root_service_impl(const std::vector<mpz_class>& coefficients, mpz_srcptr prime_product, int levels, mp_bitcnt_t guard, int group, int threads,
		Tree_backend* builder)
		: coefficients(coefficients), guard(guard), group(std::max(1, group)), builder(builder)
	{
		(void)levels;
		mpz_set(P.get_mpz_t(), prime_product);
		if (builder != NULL)
		{
			workers.emplace_back([this] { Root_worker(true); });
		}
		for (int i = 0; i < ((builder != NULL) ? threads : std::max(1, threads)); i++)
		{
			workers.emplace_back([this] { Root_worker(false); });
		}
		const char* st = getenv("NFS_SUPER_THREADS");
		const int super_threads = std::max(1, std::min(4, (st != NULL) ? atoi(st) : 1));
		for (int i = 0; i < super_threads; i++)
		{
			supers.emplace_back([this] { Super_worker(); });
		}
	}

	~Root_service_impl()
	{
		fprintf(stderr, "superroot: %lld batches; roots %.1f s (CPU, all threads), trees over the roots %.1f s (GPU thread), the check waited %.1f s for fractions\n",
			next_ticket, root_seconds, super_seconds, wait_seconds);
		{
			std::lock_guard<std::mutex> l(m);
			stopping = true;
		}
		cv.notify_all();
		for (std::thread& t : workers)
		{
			t.join();
		}
		for (std::thread& t : supers)
		{
			t.join();
		}
		delete builder;
	}

	long long Submit(const long long* a, const long long* b, int count)
	{
		std::unique_ptr<Job> j(new Job);
		j->a.assign(a, a + count);
		j->b.assign(b, b + count);
		std::lock_guard<std::mutex> l(m);
		const long long t = next_ticket++;
		jobs[t] = std::move(j);
		root_queue.push_back(t);
		cv.notify_all();
		return t;
	}

	void Flush()
	{
		std::lock_guard<std::mutex> l(m);
		flushed = true;
		cv.notify_all();
	}

	void Fraction(long long ticket, mpz_class& fraction, mpz_class& root)
	{
		const auto t0 = std::chrono::steady_clock::now();
		std::unique_lock<std::mutex> l(m);
		cv.wait(l, [&] { return jobs.count(ticket) && jobs[ticket]->fraction_done; });
		wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		Job& j = *jobs[ticket];
		mpz_swap(fraction.get_mpz_t(), j.fraction.get_mpz_t());
		mpz_swap(root.get_mpz_t(), j.root.get_mpz_t());
		jobs.erase(ticket);
	}

private:
	struct Job
	{
		std::vector<long long> a, b;
		mpz_class root, fraction;
		bool root_done = false, fraction_done = false;
	};
	std::vector<mpz_class> coefficients;
	mpz_class P;
	mp_bitcnt_t guard;
	int group;
	std::mutex m;
	std::condition_variable cv;
	std::map<long long, std::unique_ptr<Job>> jobs;
	std::deque<long long> root_queue;
	long long next_ticket = 0, group_start = 0;
	bool flushed = false, stopping = false;
	double root_seconds = 0, super_seconds = 0, wait_seconds = 0;
	std::vector<std::thread> workers, supers;
	Tree_backend* builder; //for the roots on the GPU (owned), or NULL

	//|F(a, b)| for each pair (0 is 1, as the trees have it), and their product: the root of the batch's product tree.
	void Compute_root(Job& j)
	{
		const size_t count = j.a.size();
		std::vector<mpz_class> v(std::max<size_t>(1, count));
		const int d = (int)coefficients.size() - 1;
		mpz_class bp;
		for (size_t i = 0; i < count; i++)
		{
			mpz_ptr x = v[i].get_mpz_t();
			mpz_set(x, coefficients[d].get_mpz_t());
			mpz_set_ui(bp.get_mpz_t(), 1);
			for (int k = d - 1; k >= 0; k--)
			{
				mpz_mul_si(x, x, (long)j.a[i]);
				mpz_mul_si(bp.get_mpz_t(), bp.get_mpz_t(), (long)j.b[i]);
				if (mpz_sgn(coefficients[k].get_mpz_t()) != 0)
				{
					mpz_addmul(x, coefficients[k].get_mpz_t(), bp.get_mpz_t());
				}
			}
			mpz_abs(x, x);
			if (mpz_sgn(x) == 0)
			{
				mpz_set_ui(x, 1);
			}
		}
		if (count == 0)
		{
			v[0] = 1;
		}
		for (size_t n = std::max<size_t>(1, count); n > 1; n = (n + 1) / 2)
		{
			for (size_t i = 0; 2 * i < n; i++)
			{
				if (2 * i + 1 < n)
				{
					mpz_mul(v[i].get_mpz_t(), v[2 * i].get_mpz_t(), v[2 * i + 1].get_mpz_t());
				}
				else if (i != 2 * i)
				{
					mpz_swap(v[i].get_mpz_t(), v[2 * i].get_mpz_t());
				}
			}
		}
		mpz_swap(j.root.get_mpz_t(), v[0].get_mpz_t());
	}

	//On the GPU (gpu: with builder, whose product tree gives the same root as the batch's tree) or on the CPU (Compute_root).
	void Root_worker(bool gpu)
	{
		if (gpu)
		{
			gpu_start();
		}
		for (;;)
		{
			long long t;
			Job* j;
			{
				std::unique_lock<std::mutex> l(m);
				cv.wait(l, [&] { return stopping || !root_queue.empty(); });
				if (stopping)
				{
					return;
				}
				t = root_queue.front();
				root_queue.pop_front();
				j = jobs[t].get();
			}
			const auto t0 = std::chrono::steady_clock::now();
			if (gpu && builder->Set_leaf_pairs(j->a.data(), j->b.data(), (int)j->a.size()))
			{
				builder->Build_product_tree();
				builder->Root_value(j->root.get_mpz_t());
			}
			else
			{
				Compute_root(*j);
			}
			const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			{
				std::lock_guard<std::mutex> l(m);
				root_seconds += dt;
				j->root_done = true;
				std::vector<long long>().swap(j->a);
				std::vector<long long>().swap(j->b);
			}
			cv.notify_all();
		}
	}

	//The groups in order: K batches, or fewer at the end (after Flush), once all their roots are there.
	void Super_worker()
	{
		gpu_start(); //this thread's GPU is the one chosen with -gpu, not device 0
		std::unique_ptr<Gpu_super> gpu_super; //of this thread
		for (;;)
		{
			long long first, count;
			std::vector<Job*> g;
			{
				std::unique_lock<std::mutex> l(m);
				cv.wait(l, [&]
				{
					if (stopping)
					{
						return true;
					}
					const long long available = next_ticket - group_start;
					if (available <= 0 || (available < group && !flushed))
					{
						return false;
					}
					const long long n = std::min<long long>(group, available);
					for (long long t = group_start; t < group_start + n; t++)
					{
						if (!jobs.count(t) || !jobs[t]->root_done)
						{
							return false;
						}
					}
					return true;
				});
				if (stopping)
				{
					return;
				}
				first = group_start;
				count = std::min<long long>(group, next_ticket - group_start);
				for (long long t = first; t < first + count; t++)
				{
					g.push_back(jobs[t].get());
				}
				group_start = first + count; //claimed: another Super_worker takes the next group
			}
			int leaves = 2, levels = 2;
			while (leaves < (int)count)
			{
				leaves *= 2;
				levels++;
			}
			std::vector<mpz_class> fractions;
			const auto super_t0 = std::chrono::steady_clock::now();
			{
				std::vector<const mpz_class*> roots;
				for (int i = 0; i < (int)count; i++)
				{
					roots.push_back(&g[i]->root);
				}
				if (!gpu_super)
				{
					gpu_super.reset(new Gpu_super);
				}

				//The sizes in bits of the numbers on the GPU are 32-bit counts (Gpu_ntt::Size), and the root step handles numbers of
				//up to twice the root: a tree over roots of more than SUPER_MAX_BITS in all is split into trees of fewer roots. Also
				//below the prime product: a product of roots larger than it took the root step's path for a root much larger than
				//the prime product (root_truncation), whose fractions lost relations here (alim 9e8 and 1.5e9 for x^5 with 21 levels:
				//8 to 9 % of them), and much more memory; and a tree over roots does not pay there.
				const mp_bitcnt_t p_bits = mpz_sizeinbase(P.get_mpz_t(), 2);
				const mp_bitcnt_t max_bits = std::min<mp_bitcnt_t>(SUPER_MAX_BITS, (p_bits > 65536) ? p_bits - 65536 : 1);
				size_t first_root = 0;
				while (first_root < roots.size())
				{
					size_t end = first_root;
					mp_bitcnt_t sum = 0;
					while (end < roots.size() && (end == first_root || sum + mpz_sizeinbase(roots[end]->get_mpz_t(), 2) < max_bits))
					{
						sum += mpz_sizeinbase(roots[end]->get_mpz_t(), 2);
						end++;
					}
					std::vector<const mpz_class*> part(roots.begin() + first_root, roots.begin() + end);
					std::vector<mpz_class> part_fractions;
					gpu_super->Fractions(part, P.get_mpz_t(), guard, part_fractions);
					for (mpz_class& f : part_fractions)
					{
						fractions.emplace_back();
						mpz_swap(fractions.back().get_mpz_t(), f.get_mpz_t());
					}
					first_root = end;
				}
			}
			{
				std::lock_guard<std::mutex> l(m);
				super_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - super_t0).count();
				for (int i = 0; i < count; i++)
				{
					mpz_swap(g[i]->fraction.get_mpz_t(), fractions[i].get_mpz_t());
					g[i]->fraction_done = true;
				}
			}
			cv.notify_all();
		}
	}
};
}

Root_service* create_root_service(const std::vector<mpz_class>& coefficients, mpz_srcptr prime_product, int levels, mp_bitcnt_t guard, int group,
	int threads, Tree_backend* builder)
{
	gpu_start();
	return new Root_service_impl(coefficients, prime_product, levels, guard, group, threads, builder);
}
