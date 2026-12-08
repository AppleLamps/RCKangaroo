// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#include "defs.h"
#include "RCGpuUtils.h"

//imp2 table points for KernelA
__device__ __constant__ u64 jmp2_table[8 * JMP_CNT];
//precomputed 2^i * G points for KernelGen (i = 0..191)
__device__ __constant__ u64 g_pow2_table[192 * 8];


#define BLOCK_CNT	gridDim.x
#define BLOCK_X		blockIdx.x
#define THREAD_X	threadIdx.x

//coalescing
#define LOAD_VAL_256(dst, ptr, group) { *((int4*)&(dst)[0]) = *((int4*)&(ptr)[BLOCK_SIZE * 4 * Kparams.BlockCnt * (group)]); *((int4*)&(dst)[2]) = *((int4*)&(ptr)[BLOCK_SIZE * 4 * Kparams.BlockCnt * (group) + 2]); }
#define SAVE_VAL_256(ptr, src, group) { *((int4*)&(ptr)[BLOCK_SIZE * 4 * Kparams.BlockCnt * (group)]) = *((int4*)&(src)[0]); *((int4*)&(ptr)[BLOCK_SIZE * 4 * Kparams.BlockCnt * (group) + 2]) = *((int4*)&(src)[2]); }


extern __shared__ u64 LDS[]; 

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


//this kernel performs main jumps
extern "C" __launch_bounds__(BLOCK_SIZE, 1)
__global__ void KernelA(const TKparams Kparams)
{
	u64 PartStride = PNT_GROUP_CNT * (Kparams.BlockCnt * 256 * 32); //in bytes
	u64* L2x = Kparams.L2 + 4 * (THREAD_X + BLOCK_SIZE * BLOCK_X);
	u64* L2y = L2x + PartStride / 8;
	u64* L2s = L2y + PartStride / 8;
	//list of distances of performed jumps for KernelB
	u16* jlist = (u16*)(Kparams.JumpsList + (u64)BLOCK_X * (STEP_CNT + MD_LEN) * PNT_GROUP_CNT * BLOCK_SIZE / 4); //one rec is 2b so u64(8)/4=2
	jlist += THREAD_X;
	//list of last visited points for KernelC
	u64* x_last0 = Kparams.LastPnts + 4 * (THREAD_X + BLOCK_SIZE * BLOCK_X);
	u64* y_last0 = x_last0 + PartStride / 8;
      
	u64* jmp1_table = LDS; //32KB


	int i = THREAD_X;
	while (i < JMP_CNT)
    {	
		*(int4*)&jmp1_table[8 * i + 0] = *(int4*)&Kparams.Jumps1[12 * i + 0];
		*(int4*)&jmp1_table[8 * i + 2] = *(int4*)&Kparams.Jumps1[12 * i + 2];
		*(int4*)&jmp1_table[8 * i + 4] = *(int4*)&Kparams.Jumps1[12 * i + 4];
		*(int4*)&jmp1_table[8 * i + 6] = *(int4*)&Kparams.Jumps1[12 * i + 6];
		i += BLOCK_SIZE;
    }

    __syncthreads(); 

	__align__(16) u64 x[4], y[4], tmp[4], tmp2[4];
	u32 jmp_ind;

	u32 L1S2 = Kparams.L1S2[BLOCK_X * BLOCK_SIZE + THREAD_X];

    for (int step_ind = 0; step_ind < STEP_CNT; step_ind++)
    {
        __align__(16) u64 inverse[5];
		u64* jmp_table;
		__align__(16) u64 jmp_x[4];
		__align__(16) u64 jmp_y[4];
		
		//first group
		LOAD_VAL_256(x, L2x, 0);
		jmp_ind = (u32)x[0] & JMP_MASK;
		jmp_table = ((L1S2 >> 0) & 1) ? jmp2_table : jmp1_table;
		Copy_int4_x2(jmp_x, jmp_table + 8 * jmp_ind);
		SubModP(inverse, x, jmp_x);
		SAVE_VAL_256(L2s, inverse, 0);
		//the rest
		for (int group = 1; group < PNT_GROUP_CNT; group++)
		{
			LOAD_VAL_256(x, L2x, group);
			jmp_ind = (u32)x[0] & JMP_MASK;
			jmp_table = ((L1S2 >> group) & 1) ? jmp2_table : jmp1_table;
			Copy_int4_x2(jmp_x, jmp_table + 8 * jmp_ind);
			SubModP(tmp, x, jmp_x);
			MulModP(inverse, inverse, tmp);
			if (group < PNT_GROUP_CNT - 1)
			{
				SAVE_VAL_256(L2s, inverse, group);
			}
		}

		InvModP((u32*)inverse);
        for (int group = PNT_GROUP_CNT - 1; group >= 0; group--)
        {
            __align__(16) u64 x0[4];
            __align__(16) u64 y0[4];
            __align__(16) u64 dxs[4];

			if (group == PNT_GROUP_CNT - 1)
			{
				Copy_u64_x4(x0, x);
			}
			else
			{
				LOAD_VAL_256(x0, L2x, group);
			}
            LOAD_VAL_256(y0, L2y, group);
			jmp_ind = (u32)x0[0] & JMP_MASK;
			jmp_table = ((L1S2 >> group) & 1) ? jmp2_table : jmp1_table;
			Copy_int4_x2(jmp_x, jmp_table + 8 * jmp_ind);
			Copy_int4_x2(jmp_y, jmp_table + 8 * jmp_ind + 4);
			u32 inv_flag = (u32)y0[0] & 1;
			if (inv_flag)
			{
				jmp_ind |= INV_FLAG;
				NegModP(jmp_y);
			}
            if (group)
            {
				LOAD_VAL_256(tmp, L2s, group - 1);
				SubModP(tmp2, x0, jmp_x);
				MulModP(dxs, tmp, inverse);
				MulModP(inverse, inverse, tmp2);
            }
			else
				Copy_u64_x4(dxs, inverse);

			SubModP(tmp2, y0, jmp_y);
			MulModP(tmp, tmp2, dxs);
			SqrModP(tmp2, tmp);

			SubModP(x, tmp2, jmp_x);
			SubModP(x, x, x0); 
			SAVE_VAL_256(L2x, x, group); 

			SubModP(y, x0, x);
			MulModP(y, y, tmp);
			SubModP(y, y, y0);
			SAVE_VAL_256(L2y, y, group);

			if (((L1S2 >> group) & 1) == 0) //normal mode, check L1S2 loop
			{
				u32 jmp_next = (u32)x[0] & JMP_MASK;
				jmp_next |= ((u32)y[0] & 1) ? 0 : INV_FLAG; //inverted
				L1S2 |= (jmp_ind == jmp_next) ? (1u << group) : 0; //loop L1S2 detected
			}
			else
			{
				L1S2 &= ~(1u << group);
				jmp_ind |= JMP2_FLAG;
			}
	
			if ( (((u32*)x)[7] & Kparams.dp_mask) == 0)
			{
				u32 kang_ind = (THREAD_X + BLOCK_X * BLOCK_SIZE) + group * (Kparams.BlockCnt * BLOCK_SIZE);
				u32 ind = Kparams.DPTable[kang_ind];
				Kparams.DPTable[kang_ind] = ind + 1;
				ind = min(ind, DPTABLE_MAX_CNT - 1);
				int4* dst = (int4*)(Kparams.DPTable + Kparams.KangCnt + (kang_ind * DPTABLE_MAX_CNT + ind) * 4);
				dst[0] = ((int4*)x)[0];
				jmp_ind |= DP_FLAG;
			}

			st_cs_b16(&jlist[group * 256], jmp_ind);

			if (step_ind + MD_LEN >= STEP_CNT) //store last kangs to be able to find loop exit point
			{
				int n = step_ind + MD_LEN - STEP_CNT;
				u64* x_last = x_last0 + n * 2 * PartStride / 8;
				u64* y_last = y_last0 + n * 2 * PartStride / 8;
				SAVE_VAL_256(x_last, x, group);
				SAVE_VAL_256(y_last, y, group);
			}
			
        }
		jlist += PNT_GROUP_CNT * BLOCK_SIZE;
    } 

	Kparams.L1S2[BLOCK_X * BLOCK_SIZE + THREAD_X] = L1S2;
} 

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__device__ __forceinline__ void BuildDP(const TKparams& Kparams, int kang_ind, u64* d)
{
	int ind = atomicAdd(Kparams.DPTable + kang_ind, 0x10000);
	ind >>= 16;
	if (ind >= DPTABLE_MAX_CNT)
		return;
	int4 rx = *(int4*)(Kparams.DPTable + Kparams.KangCnt + (kang_ind * DPTABLE_MAX_CNT + ind) * 4);
	u32 pos = atomicAdd(Kparams.DPs_out, 1);
	pos = min(pos, MAX_DP_CNT - 1);
	u32* DPs = Kparams.DPs_out + 4 + pos * GPU_DP_SIZE / 4;
	*(int4*)&DPs[0] = rx;
	*(int4*)&DPs[4] = ((int4*)d)[0];
	*(u64*)&DPs[8] = d[2];
	DPs[10] = kang_ind;
}

//we compare 64bit, so chance to detect false loop is about 1/2^60 which is quite ok
__device__ __forceinline__ bool ProcessJumpDistance(u32 step_ind, u32 d_cur, u64* d, u32 kang_ind, u64* jmp_d, const TKparams& Kparams, u64* table, u32* cur_ind, u8 iter)
{
	__align__(16) u64 jmp[3];
	((int4*)(jmp))[0] = ((int4*)(jmp_d + 2 * (d_cur & JMP_MASK_ADV)))[0];
	jmp[2] = *(jmp_d + (d_cur & JMP_MASK_ADV) + 8 * JMP_CNT);

	Add192to192(d, jmp);

	//check in table
	int found_ind = iter + MD_LEN - 4;

	while (1)
	{
		if (table[found_ind % MD_LEN] == d[0])
			break;
		found_ind -= 2;
		if (table[found_ind % MD_LEN] == d[0])
			break;
		found_ind -= 2;
		if (table[found_ind % MD_LEN] == d[0])
			break;
		found_ind = iter;
		if (table[found_ind] == d[0])
			break;
		found_ind = -1;
		break;
	}

	table[iter] = d[0];
	*cur_ind = (iter + 1) % MD_LEN;

	if (d_cur & DP_FLAG)
		BuildDP(Kparams, kang_ind, d);

	if (found_ind < 0)	
		return false;

	u32 LoopSize = (iter + MD_LEN - found_ind) % MD_LEN;
	if (!LoopSize)
		LoopSize = MD_LEN;
	atomicAdd(Kparams.dbg_buf + LoopSize, 1); //dbg

	//calc index in LastPnts
	u32 ind_LastPnts = MD_LEN - 1 - ((STEP_CNT - 1 - step_ind) % LoopSize);
	u32 ind = atomicAdd(Kparams.LoopedKangs, 1);
	Kparams.LoopedKangs[2 + ind] = kang_ind | (ind_LastPnts << 28);
	return true;
}

#define DO_ITER(iter) {\
	u32 cur_dAB = jlist[THREAD_X]; \
	u16 cur_dA = cur_dAB & 0xFFFF; \
	u16 cur_dB = cur_dAB >> 16; \
	if (!LoopedA) \
		LoopedA = ProcessJumpDistance(step_ind, cur_dA, dA, kang_ind, jmp_d, Kparams, RegsA, &cur_indA, iter); \
	if (!LoopedB) \
		LoopedB = ProcessJumpDistance(step_ind, cur_dB, dB, kang_ind2, jmp_d, Kparams, RegsB, &cur_indB, iter); \
	jlist += BLOCK_SIZE * PNT_GROUP_CNT / 2; \
	step_ind++; \
}

//this kernel counts distances and detects loops Size>2
//Loops Level1 statistics for JMP_CNT=512: L1S2 = 1/1024 (so one loop every 1024 jumps), L1S4 = L1S2/1024, L1S6 = L1S4/256, L1S8 = L1S6/158, L1S10 = L1S8/82. L1S12 = L1S10/50. 
// For RTX4090 at 8HG/s for 24 hours and JMP_CNT=512: jumps = 691200bln, L1S2 = 682bln, L1S4 = 666mln, L1S6 = 2.6mln, L1S8 = 16.5k, L1S10 = 201. L1S12 = 4.
// I don't see any reasons to catch L1S12 because we have 786432 kangs, if we lose 4 kangs every day, we lose 1460 kangs a year which is about 0.19%.
// This degradation depends only on speed of a single kangaroo, so it's about the same for all 40xx/50xx GPUs.
// Since we lose kangs gradually, for a year we lose 0.19/2 = 0.1% of speed, so you should catch L1S12 only if you are going to solve same point for decades.
// Or you can check all kangs for L1S12 on CPU once a day and restart looped kangs.
// Level2 loops are very rare (about every 2^30 jumps) and they have even size too so they will be handled by the same code. We don't know what loop level we catch so we use JmpTable3 for escaping.
// Minimal loop that we cannot handle is L1S4 + Jump3 + L1S4 = 2^50 (we catch it but cannot escape because it includes JmpTable3), 
// so if we try to solve 140bits (2^70 jumps) with single card (2^20 kangs, every kang will do 2^50 jumps) we will have a problem. But if we use 100cards it will be ok.
// note that kang speed is about 20K/sec so even 2^40 for every kang will take 1.5 years (0.1% chance to loop), 2^50 would take 1500 years.
// Also, if you are in doubts, it's a good idea to check all kangs on CPU once a day and restart looped kangs (and check how many kangs are looped because large number is bad).
extern "C" __launch_bounds__(BLOCK_SIZE, 1)
__global__ void KernelB(const TKparams Kparams)
{
	u64* jmp_d = LDS; //48KB, 192bit(24bytes) dists (pos and neg, table1 and table2)

	//coalesced 128-bit copy of 48KB into LDS
	int4* dst_lds = (int4*)jmp_d;
	const int4* src_gmem = (const int4*)Kparams.JmpDists12;
	for (int idx = THREAD_X; idx < JMP_CNT * 6; idx += BLOCK_SIZE)
		dst_lds[idx] = src_gmem[idx];

	u32* jlist0 = (u32*)(Kparams.JumpsList + (u64)BLOCK_X * (STEP_CNT + MD_LEN) * PNT_GROUP_CNT * BLOCK_SIZE / 4);

	__syncthreads();

	u64 RegsA[MD_LEN], RegsB[MD_LEN];

	//we process two kangs at once
	for (u32 gr_ind2 = 0; gr_ind2 < PNT_GROUP_CNT / 2; gr_ind2++)
	{	
		#pragma unroll
		for (int i = 0; i < MD_LEN; i++)
		{
			RegsA[i] = Kparams.LoopTable[MD_LEN * BLOCK_SIZE * PNT_GROUP_CNT * BLOCK_X + 2 * MD_LEN * BLOCK_SIZE * gr_ind2 + i * BLOCK_SIZE + THREAD_X];
			RegsB[i] = Kparams.LoopTable[MD_LEN * BLOCK_SIZE * PNT_GROUP_CNT * BLOCK_X + 2 * MD_LEN * BLOCK_SIZE * gr_ind2 + (i + MD_LEN) * BLOCK_SIZE + THREAD_X];
		}
		u32 cur_indA = 0;
		u32 cur_indB = 0;

		u32* jlist = jlist0 + gr_ind2 * BLOCK_SIZE;

//calc original kang_ind
		u32 tind = (THREAD_X + gr_ind2 * BLOCK_SIZE); //0..3071
		u32 thr_ind = (2 * tind) % 256; // 0..255	 1tind will handle 2src_thr

		u32 gr_ind = tind / 128; // 0..23    1tind will handle 2src_thr

		u32 kang_ind = (BLOCK_X * BLOCK_SIZE + thr_ind) + gr_ind * (Kparams.BlockCnt * BLOCK_SIZE);
		u32 kang_ind2 = kang_ind + 1;

		__align__(16) u64 dA[4], dB[4];

		((int4*)dA)[0] = *(const int4*)&Kparams.dists[kang_ind * 4];
		dA[2] = Kparams.dists[kang_ind * 4 + 2];
		((int4*)dB)[0] = *(const int4*)&Kparams.dists[kang_ind2 * 4];
		dB[2] = Kparams.dists[kang_ind2 * 4 + 2];

		bool LoopedA = false;
		bool LoopedB = false;
		u32 step_ind = 0;
		while (step_ind < STEP_CNT)
		{
			DO_ITER(0);
			DO_ITER(1);
			DO_ITER(2);
			DO_ITER(3);
			DO_ITER(4);
			DO_ITER(5);
			DO_ITER(6);
			DO_ITER(7);
			DO_ITER(8);
			DO_ITER(9);
		}

		*(int4*)&Kparams.dists[kang_ind * 4] = ((int4*)dA)[0];
		Kparams.dists[kang_ind * 4 + 2] = dA[2];
		*(int4*)&Kparams.dists[kang_ind2 * 4] = ((int4*)dB)[0];
		Kparams.dists[kang_ind2 * 4 + 2] = dB[2];

		//store so cur_ind is 0 at next loading
		#pragma unroll
		for (int i = 0; i < MD_LEN; i++)
		{
			int ind = (i + MD_LEN - cur_indA) % MD_LEN;
			Kparams.LoopTable[MD_LEN * BLOCK_SIZE * PNT_GROUP_CNT * BLOCK_X + 2 * MD_LEN * BLOCK_SIZE * gr_ind2 + ind * BLOCK_SIZE + THREAD_X] = RegsA[i];
			ind = (i + MD_LEN - cur_indB) % MD_LEN;
			Kparams.LoopTable[MD_LEN * BLOCK_SIZE * PNT_GROUP_CNT * BLOCK_X + 2 * MD_LEN * BLOCK_SIZE * gr_ind2 + (ind + MD_LEN) * BLOCK_SIZE + THREAD_X] = RegsB[i];
		}
	}
}

//this kernel performs single jump3 for looped kangs
extern "C" __launch_bounds__(BLOCK_SIZE, 1)
__global__ void KernelC(const TKparams Kparams)
{
	u32 loop_cnt = Kparams.LoopedKangs[0];
	//skip 48KB LDS load and sync entirely on blocks with no work
	if ((u32)BLOCK_X * BLOCK_SIZE >= loop_cnt)
		return;

	u64 PartStride = (u64)PNT_GROUP_CNT * (u64)Kparams.BlockCnt * 256ull * 32ull;
	u64* jmp3_table = LDS; //48KB

	//coalesced 128-bit load of Jumps3 into shared memory
	int4* dst_lds = (int4*)jmp3_table;
	const int4* src_gmem = (const int4*)Kparams.Jumps3;
	for (int idx = THREAD_X; idx < JMP_CNT * 6; idx += BLOCK_SIZE)
		dst_lds[idx] = src_gmem[idx];

	__syncthreads();

	u32 stride = (u32)BLOCK_CNT * BLOCK_SIZE;
	for (u32 ind = (u32)BLOCK_X * BLOCK_SIZE + THREAD_X; ind < loop_cnt; ind += stride)
	{
		u32 entry = Kparams.LoopedKangs[2 + ind];
		u32 kang_ind = entry & 0x0FFFFFFF;
		u32 last_ind = entry >> 28;

		__align__(16) u64 x0[4], x[4];
		__align__(16) u64 y0[4], y[4];
		__align__(16) u64 jmp_x[4];
		__align__(16) u64 jmp_y[4];
		__align__(16) u64 inverse[5];
		u64 tmp[4], tmp2[4];

		u64* x_last0 = Kparams.LastPnts + 4ull * kang_ind;
		u64* y_last0 = x_last0 + PartStride / 8;

		u64* x_last = x_last0 + (u64)last_ind * 2 * PartStride / 8;
		u64* y_last = y_last0 + (u64)last_ind * 2 * PartStride / 8;
		LOAD_VAL_256(x0, x_last, 0);
		LOAD_VAL_256(y0, y_last, 0);

		u32 jmp_ind = (u32)x0[0] & JMP_MASK;
		Copy_int4_x2(jmp_x, jmp3_table + 12 * jmp_ind);
		Copy_int4_x2(jmp_y, jmp3_table + 12 * jmp_ind + 4);
		SubModP(inverse, x0, jmp_x);
		InvModP((u32*)inverse);

		u32 inv_flag = (u32)y0[0] & 1;
		if (inv_flag)
			NegModP(jmp_y);

		SubModP(tmp, y0, jmp_y);
		MulModP(tmp2, tmp, inverse);
		SqrModP(tmp, tmp2);

		SubModP(x, tmp, jmp_x);
		SubModP(x, x, x0);
		SubModP(y, x0, x);
		MulModP(y, y, tmp2);
		SubModP(y, y, y0);

		//save kang (128-bit vectorized stores)
		u64* dst_x = Kparams.L2 + 4ull * kang_ind;
		u64* dst_y = dst_x + PartStride / 8;
		((int4*)dst_x)[0] = ((int4*)x)[0];
		((int4*)dst_x)[1] = ((int4*)x)[1];
		((int4*)dst_y)[0] = ((int4*)y)[0];
		((int4*)dst_y)[1] = ((int4*)y)[1];

		//add distance
		__align__(16) u64 d[4];
		u64* dst_d = Kparams.dists + 4ull * kang_ind;
		((int4*)d)[0] = ((int4*)dst_d)[0];
		d[2] = dst_d[2];
		if (inv_flag)
			Sub192from192(d, jmp3_table + 12 * jmp_ind + 8)
		else
			Add192to192(d, jmp3_table + 12 * jmp_ind + 8);
		((int4*)dst_d)[0] = ((int4*)d)[0];
		dst_d[2] = d[2];
	}
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__device__ __forceinline__ void AddPointMixed(u64* X1, u64* Y1, u64* Z1, u64* x2, u64* y2)
{
	__align__(16) u64 Z1Z1[4], U2[4], S2[4], H[4], R[4], H2[4], H3[4], U1H2[4], tmp[4], X3[4];
	SqrModP(Z1Z1, Z1);
	MulModP(U2, x2, Z1Z1);
	MulModP(tmp, Z1, Z1Z1);
	MulModP(S2, y2, tmp);

	SubModP(H, U2, X1);
	SubModP(R, S2, Y1);

	SqrModP(H2, H);
	MulModP(H3, H, H2);
	MulModP(U1H2, X1, H2);

	SqrModP(tmp, R);
	SubModP(tmp, tmp, H3);
	SubModP(tmp, tmp, U1H2);
	SubModP(X3, tmp, U1H2);

	SubModP(tmp, U1H2, X3);
	MulModP(tmp, tmp, R);
	MulModP(S2, Y1, H3);
	SubModP(Y1, tmp, S2);

	MulModP(Z1, Z1, H);
	Copy_u64_x4(X1, X3);
}

//this kernel calculates start points of kangs using precomputed 2^i*G and Jacobian coordinates (1 InvModP per kang)
extern "C" __launch_bounds__(BLOCK_SIZE, 1)
__global__ void KernelGen(const TKparams Kparams)
{
	u64 PartStride = (u64)PNT_GROUP_CNT * (u64)Kparams.BlockCnt * 256ull * 32ull;
	u64* L2x = Kparams.L2 + 4 * (THREAD_X + BLOCK_SIZE * BLOCK_X);
	u64* L2y = L2x + PartStride / 8;
	u64* L2d = L2y + PartStride / 8;

	for (u32 group = 0; group < PNT_GROUP_CNT; group++)
	{
		__align__(16) u64 x0[4], y0[4], d[4];
		__align__(16) u64 X[4], Y[4], Z[5];
		__align__(16) u64 tx[4], ty[4];
		__align__(16) u64 zinv2[4], zinv3[4];

		LOAD_VAL_256(x0, L2x, group)
		LOAD_VAL_256(y0, L2y, group)
		LOAD_VAL_256(d, L2d, group)

		bool first = true;
		bool isZOne = true;
		int n = 2;
		while ((n >= 0) && !d[n])
			n--;
		if (n < 0)
			continue; //error
		int max_bit = 64 * n + (63 - __clzll(d[n]));
		for (int i = 0; i <= max_bit; i++)
		{
			if ((d[i >> 6] >> (i & 63)) & 1ull)
			{
				Copy_int4_x2(tx, g_pow2_table + 8 * i);
				Copy_int4_x2(ty, g_pow2_table + 8 * i + 4);
				if (first)
				{
					first = false;
					Copy_u64_x4(X, tx);
					Copy_u64_x4(Y, ty);
					Z[0] = 1; Z[1] = 0; Z[2] = 0; Z[3] = 0;
				}
				else
				{
					isZOne = false;
					AddPointMixed(X, Y, Z, tx, ty);
				}
			}
		}

		if (!Kparams.IsGenMode && (x0[0] | x0[1] | x0[2] | x0[3] | y0[0] | y0[1] | y0[2] | y0[3]))
		{
			isZOne = false;
			AddPointMixed(X, Y, Z, x0, y0);
		}

		if (!isZOne)
		{
			InvModP((u32*)Z);
			SqrModP(zinv2, Z);
			MulModP(zinv3, zinv2, Z);
			MulModP(X, X, zinv2);
			MulModP(Y, Y, zinv3);
		}

		SAVE_VAL_256(L2x, X, group)
		SAVE_VAL_256(L2y, Y, group)
	}
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Native Turbo-PTX KernelA (Producer-Consumer Warp-Batched Inversion + 45-IMAD SqrAddModP + SaveRegs + 96KB SMEM Jumps12)
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

struct U256_PTX { u32 w[8]; };

// Cold noinline wrapper so producer hot loop never allocates InvModP's 288-bit workspace in registers.
__device__ __noinline__ void InvModP_PTX_Cold(u32 res[9])
{
	InvModP_PTX_Inline(res);
}

__device__ __forceinline__ void shfl_xor_u256(u32 dst[8], const u32 src[8], int laneMask)
{
	#pragma unroll
	for (int k = 0; k < 8; k++)
		dst[k] = __shfl_xor_sync(0xFFFFFFFFu, src[k], laneMask);
}

__device__ __forceinline__ void shfl_idx_u256(u32 dst[8], const u32 src[8], int srcLane)
{
	#pragma unroll
	for (int k = 0; k < 8; k++)
		dst[k] = __shfl_sync(0xFFFFFFFFu, src[k], srcLane);
}

// Warp-uniform switch accessors keep half-group 0 X coordinates strictly in hardware registers (zero local spills).
__device__ __forceinline__ void load_sx12(u32 dst[8], int g,
	const U256_PTX& s0, const U256_PTX& s1, const U256_PTX& s2, const U256_PTX& s3,
	const U256_PTX& s4, const U256_PTX& s5, const U256_PTX& s6, const U256_PTX& s7,
	const U256_PTX& s8, const U256_PTX& s9, const U256_PTX& s10, const U256_PTX& s11)
{
	switch (g)
	{
		case 0:  Copy256_u32(dst, s0.w);  break;
		case 1:  Copy256_u32(dst, s1.w);  break;
		case 2:  Copy256_u32(dst, s2.w);  break;
		case 3:  Copy256_u32(dst, s3.w);  break;
		case 4:  Copy256_u32(dst, s4.w);  break;
		case 5:  Copy256_u32(dst, s5.w);  break;
		case 6:  Copy256_u32(dst, s6.w);  break;
		case 7:  Copy256_u32(dst, s7.w);  break;
		case 8:  Copy256_u32(dst, s8.w);  break;
		case 9:  Copy256_u32(dst, s9.w);  break;
		case 10: Copy256_u32(dst, s10.w); break;
		default: Copy256_u32(dst, s11.w); break;
	}
}

__device__ __forceinline__ void store_sx12(int g, const u32 src[8],
	U256_PTX& s0, U256_PTX& s1, U256_PTX& s2, U256_PTX& s3,
	U256_PTX& s4, U256_PTX& s5, U256_PTX& s6, U256_PTX& s7,
	U256_PTX& s8, U256_PTX& s9, U256_PTX& s10, U256_PTX& s11)
{
	switch (g)
	{
		case 0:  Copy256_u32(s0.w, src);  break;
		case 1:  Copy256_u32(s1.w, src);  break;
		case 2:  Copy256_u32(s2.w, src);  break;
		case 3:  Copy256_u32(s3.w, src);  break;
		case 4:  Copy256_u32(s4.w, src);  break;
		case 5:  Copy256_u32(s5.w, src);  break;
		case 6:  Copy256_u32(s6.w, src);  break;
		case 7:  Copy256_u32(s7.w, src);  break;
		case 8:  Copy256_u32(s8.w, src);  break;
		case 9:  Copy256_u32(s9.w, src);  break;
		case 10: Copy256_u32(s10.w, src); break;
		default: Copy256_u32(s11.w, src); break;
	}
}

__device__ __forceinline__ void load_j12_u256(u32 dst[8], const uint4* s_j12, u32 idx_lo)
{
	uint4 lo = s_j12[idx_lo];
	uint4 hi = s_j12[idx_lo + JMP_CNT];
	dst[0] = lo.x; dst[1] = lo.y; dst[2] = lo.z; dst[3] = lo.w;
	dst[4] = hi.x; dst[5] = hi.y; dst[6] = hi.z; dst[7] = hi.w;
}

// Bank-conflict-free SMEM prefix storage for Consumer 8->1 Montgomery (7 * 8 * 256 * 4B = 56 KB << 98 KB).
__device__ __forceinline__ void st_smem_c(u32* s_c, int k, u32 tid, const u32 v[8])
{
	u32 base = (u32)k * (8u * BLOCK_SIZE) + tid;
	#pragma unroll
	for (int j = 0; j < 8; j++)
		s_c[base + (u32)j * BLOCK_SIZE] = v[j];
}

__device__ __forceinline__ void ld_smem_c(u32 v[8], const u32* s_c, int k, u32 tid)
{
	u32 base = (u32)k * (8u * BLOCK_SIZE) + tid;
	#pragma unroll
	for (int j = 0; j < 8; j++)
		v[j] = s_c[base + (u32)j * BLOCK_SIZE];
}

__device__ __forceinline__ void turbo_calc_to_inv(
	int half_idx, u32 prod_out[8], u32 L1S2,
	const uint4* s_j12, u32* L2x_base, u32 GrStride_u32, u32 PartStride_u32,
	const U256_PTX& sx0, const U256_PTX& sx1, const U256_PTX& sx2, const U256_PTX& sx3,
	const U256_PTX& sx4, const U256_PTX& sx5, const U256_PTX& sx6, const U256_PTX& sx7,
	const U256_PTX& sx8, const U256_PTX& sx9, const U256_PTX& sx10, const U256_PTX& sx11)
{
	constexpr int HALF_G = PNT_GROUP_CNT / 2; // 12
	u32* L2c_base = L2x_base + 2u * PartStride_u32;
	u32 x[8], jmp_x[8], dx[8];
	for (int g = 0; g < HALF_G; g++)
	{
		int group = half_idx * HALF_G + g;
		if (half_idx == 0)
			load_sx12(x, g, sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11);
		else
			ld_cg_256(x, L2x_base + (u32)group * GrStride_u32);

		u32 jmp_idx = x[0] & JMP_MASK;
		u32 base = (((L1S2 >> group) & 1u) ? (3u * 2u * JMP_CNT) : 0u) + jmp_idx;
		load_j12_u256(jmp_x, s_j12, base);
		SubModP_PTX(dx, jmp_x, x);
		if (g == 0)
			Copy256_u32(prod_out, dx);
		else
			MulModP_PTX(prod_out, prod_out, dx);

		if (g < HALF_G - 1)
			st_cg_256(L2c_base + (u32)group * GrStride_u32, prod_out);
	}
}

__device__ __forceinline__ void turbo_send_to_inv(
	const u32 prod[8], u32 saveA[8], u32 saveB[8], u32 saveC[8],
	bool local_inv_mode, u32 lane, u32 cid, u32 warp_in_block, u32 oct_in_warp, bool is_oct_leader,
	u8* InvBase, u32* s_local_Q)
{
	u32 p[8], q[8], Q[8];
	shfl_xor_u256(saveC, prod, 1);
	MulModP_PTX(p, saveC, prod);
	shfl_xor_u256(saveB, p, 2);
	MulModP_PTX(q, saveB, p);
	shfl_xor_u256(saveA, q, 4);
	MulModP_PTX(Q, saveA, q);

	if (!local_inv_mode)
	{
		u32* tail_ptr = (u32*)(InvBase + 0x0080u);
		u32* queue    = (u32*)(InvBase + 0x2400u);
		u32* mbox_out = (u32*)(InvBase + 0x22400u);
		if (is_oct_leader)
			st_cg_256(mbox_out + cid * 32u + oct_in_warp * 8u, Q);
		__threadfence();
		__syncwarp(0xFFFFFFFFu);
		if (lane == 0u)
		{
			u32 tail = atomicAdd(tail_ptr, 1u);
			u32 gen = tail >> 15;
			u32 slot = tail & 32767u;
			st_release_gpu_u32(&queue[slot], (gen << 12) | (cid + 1u));
		}
	}
	else
	{
		if (is_oct_leader)
		{
			u32* dst = s_local_Q + (warp_in_block * 4u + oct_in_warp) * 8u;
			Copy256_u32(dst, Q);
		}
	}
}

extern "C" __launch_bounds__(BLOCK_SIZE, 1)
__global__ void KernelA_TurboPTX(const TKparams Kparams)
{
	const u32 iter_cnt = Kparams.iter_cnt;
	if (iter_cnt == 0u)
		return;

	const u32 lane = THREAD_X & 31u;
	const u32 GrStride_u32 = Kparams.BlockCnt * BLOCK_SIZE * 8u;
	const u32 PartStride_u32 = PNT_GROUP_CNT * GrStride_u32;

	///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
	// CONSUMER SMs (BLOCK_X >= Kparams.BlockCnt): 8->1 (SMEM) or 4->1 Montgomery + InvModP_PTX_Cold
	///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
	if (BLOCK_X >= Kparams.BlockCnt)
	{
		u8* InvBase        = ((u8*)Kparams.L2) + 96ull * (u64)Kparams.KangCnt;
		u32* head_ptr      = (u32*)(InvBase + 0x0000u);
		u32* prod_done_ptr = (u32*)(InvBase + 0x0100u);
		u32* queue         = (u32*)(InvBase + 0x2400u);
		u32* mbox_out      = (u32*)(InvBase + 0x22400u);
		u32* mbox_in       = (u32*)(InvBase + 0x62400u);
		u32* ready_flags   = (u32*)(InvBase + 0xA2400u);

		const u32 total_prod_warps = Kparams.BlockCnt * 8u;
		const bool use_8to1 = (total_prod_warps >= 192u);
		const u32 min_live = use_8to1 ? 64u : 32u;
		u32 stop_thr = Kparams.StopThr;
		if (stop_thr + min_live >= total_prod_warps)
			stop_thr = (total_prod_warps > min_live) ? (total_prod_warps - min_live - 1u) : 0u;

		if (use_8to1)
		{
			// 8->1 warp-batched Montgomery: pull 2 batches (64 producer warps = 256 oct-products) per single InvModP!
			// Uses 56 KB of Consumer's otherwise unused 96 KB dynamic SMEM (LDS) for prefix products c[0..6].
			u32* s_c = (u32*)LDS;
			while (true)
			{
				u32 batch2 = (lane == 0u) ? atomicAdd(head_ptr, 2u) : 0u;
				batch2 = __shfl_sync(0xFFFFFFFFu, batch2, 0);
				// batch2 is always even, so batchA and batchB share the same generation.
				u32 expected_gen = batch2 >> 10;
				u32 slotA = ((batch2 & 1023u) << 5) + lane;
				u32 slotB = (((batch2 + 1u) & 1023u) << 5) + lane;

				u32 cidA_p1 = 0u, cidB_p1 = 0u;
				bool gotA = false, gotB = false;
				bool stop = false;
				while (__any_sync(0xFFFFFFFFu, !(gotA && gotB)))
				{
					if (!gotA)
					{
						u32 entry = ld_acquire_gpu_u32(&queue[slotA]);
						u32 c1 = entry & 4095u;
						if (c1 != 0u && (entry >> 12) == expected_gen)
						{
							cidA_p1 = c1;
							gotA = true;
						}
					}
					if (!gotB)
					{
						u32 entry = ld_acquire_gpu_u32(&queue[slotB]);
						u32 c1 = entry & 4095u;
						if (c1 != 0u && (entry >> 12) == expected_gen)
						{
							cidB_p1 = c1;
							gotB = true;
						}
					}
					if (!__any_sync(0xFFFFFFFFu, !(gotA && gotB)))
						break;
					u32 pd = (lane == 0u) ? ld_acquire_gpu_u32(prod_done_ptr) : 0u;
					pd = __shfl_sync(0xFFFFFFFFu, pd, 0);
					if (pd > stop_thr)
					{
						stop = true;
						break;
					}
				#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
					__nanosleep(64);
				#endif
				}
				if (stop)
					break;

				__threadfence();

				u32 cidA = cidA_p1 - 1u;
				u32 cidB = cidB_p1 - 1u;
				const u32* srcA = mbox_out + cidA * 32u;
				const u32* srcB = mbox_out + cidB * 32u;

				// Forward 8 -> 1 product storing prefixes c[0..6] in SMEM
				u32 acc[8], tmp[8], inv9[9];
				ld_cg_256(acc, srcA + 0);   st_smem_c(s_c, 0, THREAD_X, acc);
				ld_cg_256(tmp, srcA + 8);   MulModP_PTX(acc, acc, tmp); st_smem_c(s_c, 1, THREAD_X, acc);
				ld_cg_256(tmp, srcA + 16);  MulModP_PTX(acc, acc, tmp); st_smem_c(s_c, 2, THREAD_X, acc);
				ld_cg_256(tmp, srcA + 24);  MulModP_PTX(acc, acc, tmp); st_smem_c(s_c, 3, THREAD_X, acc);
				ld_cg_256(tmp, srcB + 0);   MulModP_PTX(acc, acc, tmp); st_smem_c(s_c, 4, THREAD_X, acc);
				ld_cg_256(tmp, srcB + 8);   MulModP_PTX(acc, acc, tmp); st_smem_c(s_c, 5, THREAD_X, acc);
				ld_cg_256(tmp, srcB + 16);  MulModP_PTX(acc, acc, tmp); st_smem_c(s_c, 6, THREAD_X, acc);
				ld_cg_256(tmp, srcB + 24);  MulModP_PTX(inv9, acc, tmp);
				inv9[8] = 0u;

				InvModP_PTX_Cold(inv9);

				// Backward 1 -> 8 unwind: finish cidB first and publish immediately, then cidA
				u32* dstB = mbox_in + cidB * 32u;
				ld_smem_c(acc, s_c, 6, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstB + 24, tmp);
				ld_cg_256(tmp, srcB + 24);        MulModP_PTX(inv9, inv9, tmp);
				ld_smem_c(acc, s_c, 5, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstB + 16, tmp);
				ld_cg_256(tmp, srcB + 16);        MulModP_PTX(inv9, inv9, tmp);
				ld_smem_c(acc, s_c, 4, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstB + 8,  tmp);
				ld_cg_256(tmp, srcB + 8);         MulModP_PTX(inv9, inv9, tmp);
				ld_smem_c(acc, s_c, 3, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstB + 0,  tmp);
				ld_cg_256(tmp, srcB + 0);         MulModP_PTX(inv9, inv9, tmp);
				__threadfence();
				atom_release_gpu_or_u32(&ready_flags[cidB], 1u);

				u32* dstA = mbox_in + cidA * 32u;
				ld_smem_c(acc, s_c, 2, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstA + 24, tmp);
				ld_cg_256(tmp, srcA + 24);        MulModP_PTX(inv9, inv9, tmp);
				ld_smem_c(acc, s_c, 1, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstA + 16, tmp);
				ld_cg_256(tmp, srcA + 16);        MulModP_PTX(inv9, inv9, tmp);
				ld_smem_c(acc, s_c, 0, THREAD_X); MulModP_PTX(tmp, inv9, acc); st_cg_256(dstA + 8,  tmp);
				ld_cg_256(tmp, srcA + 8);         MulModP_PTX(inv9, inv9, tmp);
				st_cg_256(dstA + 0, inv9);
				__threadfence();
				atom_release_gpu_or_u32(&ready_flags[cidA], 1u);
			}
		}
		else
		{
			// 4->1 fallback for small GPUs (< 24 producer SMs)
			while (true)
			{
				u32 batch = (lane == 0u) ? atomicAdd(head_ptr, 1u) : 0u;
				batch = __shfl_sync(0xFFFFFFFFu, batch, 0);
				u32 expected_gen = batch >> 10;
				u32 slot = ((batch & 1023u) << 5) + lane;

				u32 cid_plus_1 = 0u;
				bool got_slot = false;
				bool stop = false;
				while (__any_sync(0xFFFFFFFFu, !got_slot))
				{
					if (!got_slot)
					{
						u32 entry = ld_acquire_gpu_u32(&queue[slot]);
						u32 c1 = entry & 4095u;
						if (c1 != 0u && (entry >> 12) == expected_gen)
						{
							cid_plus_1 = c1;
							got_slot = true;
						}
					}
					if (!__any_sync(0xFFFFFFFFu, !got_slot))
						break;
					u32 pd = (lane == 0u) ? ld_acquire_gpu_u32(prod_done_ptr) : 0u;
					pd = __shfl_sync(0xFFFFFFFFu, pd, 0);
					if (pd > stop_thr)
					{
						stop = true;
						break;
					}
				#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
					__nanosleep(64);
				#endif
				}
				if (stop)
					break;

				__threadfence();

				u32 cid = cid_plus_1 - 1u;
				const u32* src = mbox_out + cid * 32u;
				u32 v0[8], v1[8], v2[8], v3[8];
				ld_cg_256(v0, src + 0);
				ld_cg_256(v1, src + 8);
				ld_cg_256(v2, src + 16);
				ld_cg_256(v3, src + 24);

				u32 c2[8], c3[8], inv9[9];
				MulModP_PTX(c2, v0, v1);
				MulModP_PTX(c3, c2, v2);
				MulModP_PTX(inv9, c3, v3);
				inv9[8] = 0u;

				InvModP_PTX_Cold(inv9);

				u32 o0[8], o1[8], o2[8], o3[8], t_inv[8];
				MulModP_PTX(o3, inv9, c3);
				MulModP_PTX(t_inv, inv9, v3);
				MulModP_PTX(o2, t_inv, c2);
				MulModP_PTX(inv9, t_inv, v2);
				MulModP_PTX(o1, inv9, v0);
				MulModP_PTX(o0, inv9, v1);

				u32* dst = mbox_in + cid * 32u;
				st_cg_256(dst + 0,  o0);
				st_cg_256(dst + 8,  o1);
				st_cg_256(dst + 16, o2);
				st_cg_256(dst + 24, o3);
				__threadfence();
				atom_release_gpu_or_u32(&ready_flags[cid], 1u);
			}
		}

		// Broadcast stop flag (0x100) to all 2048 producer mailboxes so remaining producers finish via local_inv.
		for (u32 i = lane; i < 2048u; i += 32u)
			atom_release_gpu_or_u32(&ready_flags[i], 0x100u);
		return;
	}

	///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
	// PRODUCER SMs (BLOCK_X < Kparams.BlockCnt)
	///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
	// Load 96 KB Jumps12 (Jumps1 x,y,-y + Jumps2 x,y,-y) into dynamic shared memory.
	uint4* s_j12 = (uint4*)LDS;
	const uint4* g_j12 = (const uint4*)Kparams.Jumps12;
	#pragma unroll 4
	for (int idx = THREAD_X; idx < (96 * 1024 / 16); idx += BLOCK_SIZE)
		s_j12[idx] = g_j12[idx];
	__syncthreads();

	// 1 KB scratch area right after 96 KB Jumps12 for local_inv_mode oct-products (zero extra regs, zero race with mbox_out).
	u32* s_local_Q = ((u32*)LDS) + (96 * 1024 / 4);

	const u32 gID = BLOCK_X * BLOCK_SIZE + THREAD_X;
	const u32 cid = gID >> 5;
	const u32 warp_in_block = THREAD_X >> 5;
	const u32 oct_in_warp = lane >> 3;
	const bool is_oct_leader = ((lane & 7u) == 0u);

	u32* L2x_base = ((u32*)Kparams.L2) + (u64)gID * 8ull;
	u16* jlist_base = (u16*)(Kparams.JumpsList + (u64)BLOCK_X * (STEP_CNT + MD_LEN) * PNT_GROUP_CNT * BLOCK_SIZE / 4) + THREAD_X;

	u32 L1S2 = Kparams.L1S2[gID];

	// Load half-group 0 (groups 0..11) X coordinates into hardware SaveRegs.
	U256_PTX sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11;
	ld_cg_256(sx0.w,  L2x_base + 0u  * GrStride_u32);
	ld_cg_256(sx1.w,  L2x_base + 1u  * GrStride_u32);
	ld_cg_256(sx2.w,  L2x_base + 2u  * GrStride_u32);
	ld_cg_256(sx3.w,  L2x_base + 3u  * GrStride_u32);
	ld_cg_256(sx4.w,  L2x_base + 4u  * GrStride_u32);
	ld_cg_256(sx5.w,  L2x_base + 5u  * GrStride_u32);
	ld_cg_256(sx6.w,  L2x_base + 6u  * GrStride_u32);
	ld_cg_256(sx7.w,  L2x_base + 7u  * GrStride_u32);
	ld_cg_256(sx8.w,  L2x_base + 8u  * GrStride_u32);
	ld_cg_256(sx9.w,  L2x_base + 9u  * GrStride_u32);
	ld_cg_256(sx10.w, L2x_base + 10u * GrStride_u32);
	ld_cg_256(sx11.w, L2x_base + 11u * GrStride_u32);

	constexpr int HALF_G = PNT_GROUP_CNT / 2; // 12
	u32 saveA[8], saveB[8], saveC[8];
	bool local_inv_mode = false;

	// Prolog: submit half-group 0 of step 0 before entering main double-buffered loop.
	{
		u32 prod0[8];
		turbo_calc_to_inv(0, prod0, L1S2, s_j12, L2x_base, GrStride_u32, PartStride_u32,
			sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11);
		u8* InvBase = ((u8*)Kparams.L2) + 96ull * (u64)Kparams.KangCnt;
		turbo_send_to_inv(prod0, saveA, saveB, saveC, local_inv_mode,
			lane, cid, warp_in_block, oct_in_warp, is_oct_leader,
			InvBase, s_local_Q);
	}

	const u32 total_half_iters = iter_cnt * 2u;
	for (u32 it = 0u; it < total_half_iters; it++)
	{
		const int cur_half = (int)(it & 1u);
		const int next_half = cur_half ^ 1;
		const u32 step_ind = it >> 1;
		const bool has_next = (it + 1u < total_half_iters);

		u32 next_prod[8];
		if (has_next)
		{
			turbo_calc_to_inv(next_half, next_prod, L1S2, s_j12, L2x_base, GrStride_u32, PartStride_u32,
				sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11);
		}

		// Recv_Inv for cur_half + Unwind 1 -> 8
		// ALL 4 oct-leaders (lanes 0, 8, 16, 24) independently execute ld.acquire.gpu on ready_flags[cid]
		// (coalesced into 1 L2 broadcast read) + warp-wide __threadfence() for formal Blackwell SM 12.0 coherence.
		u32 inv[8];
		{
			u32 inv9[9] = { 0u };
			if (!local_inv_mode)
			{
				u8* InvBase      = ((u8*)Kparams.L2) + 96ull * (u64)Kparams.KangCnt;
				u32* mbox_out    = (u32*)(InvBase + 0x22400u);
				u32* mbox_in     = (u32*)(InvBase + 0x62400u);
				u32* ready_flags = (u32*)(InvBase + 0xA2400u);

				u32 rf = 0u;
				if (is_oct_leader)
				{
					rf = ld_acquire_gpu_u32(&ready_flags[cid]);
					while (rf == 0u)
					{
					#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
						__nanosleep(64);
					#endif
						rf = ld_acquire_gpu_u32(&ready_flags[cid]);
					}
				}
				rf = __shfl_sync(0xFFFFFFFFu, rf, 0);
				__threadfence();

				if ((rf & 0x100u) != 0u)
				{
					local_inv_mode = true;
					if (is_oct_leader)
					{
						ld_cg_256(inv9, mbox_out + cid * 32u + oct_in_warp * 8u);
						inv9[8] = 0u;
						InvModP_PTX_Cold(inv9);
					}
				}
				else
				{
					if (is_oct_leader)
						ld_cg_256(inv9, mbox_in + cid * 32u + oct_in_warp * 8u);
					__syncwarp(0xFFFFFFFFu);
					if (lane == 0u)
						atomicAnd(&ready_flags[cid], 0x100u);
				}
			}
			else
			{
				if (is_oct_leader)
				{
					const u32* src = s_local_Q + (warp_in_block * 4u + oct_in_warp) * 8u;
					Copy256_u32(inv9, src);
					inv9[8] = 0u;
					InvModP_PTX_Cold(inv9);
				}
			}

			__syncwarp(0xFFFFFFFFu);
			// Unwind 1 -> 8: only 1 broadcast shuffle from oct-leader (lane & 0x18) is needed!
			u32 t[8], u[8];
			shfl_idx_u256(t, inv9, (int)(lane & 0x18u));
			MulModP_PTX(u, t, saveA);
			MulModP_PTX(t, u, saveB);
			MulModP_PTX(inv, t, saveC);
		}

		if (has_next)
		{
			u8* InvBase = ((u8*)Kparams.L2) + 96ull * (u64)Kparams.KangCnt;
			turbo_send_to_inv(next_prod, saveA, saveB, saveC, local_inv_mode,
				lane, cid, warp_in_block, oct_in_warp, is_oct_leader,
				InvBase, s_local_Q);
		}

		// Compute updated affine points for cur_half (reverse order g = 11..0) with minimal live registers.
		const bool save_last = (step_ind + MD_LEN >= iter_cnt);
		const u32 last_n = save_last ? (step_ind + MD_LEN - iter_cnt) : 0u;
		u16* jlist_step = jlist_base + (u64)step_ind * (u64)(PNT_GROUP_CNT * BLOCK_SIZE);

		for (int g = HALF_G - 1; g >= 0; g--)
		{
			const int group = cur_half * HALF_G + g;
			const u32 g_off = (u32)group * GrStride_u32;
			u32 rA[8], rB[8], rC[8], rD[8];

			// rA = x0, rB = y0
			if (cur_half == 0)
				load_sx12(rA, g, sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11);
			else
				ld_cg_256(rA, L2x_base + g_off);
			ld_cg_256(rB, L2x_base + PartStride_u32 + g_off);

			const u32 jmp_idx = rA[0] & JMP_MASK;
			const u32 is_jmp2 = (L1S2 >> group) & 1u;
			const u32 inv_flag = rB[0] & 1u;
			u32 jmp_ind = jmp_idx | (inv_flag ? INV_FLAG : 0u);

			// rC = jmp_x
			const u32 base = (is_jmp2 ? (3u * 2u * JMP_CNT) : 0u) + jmp_idx;
			load_j12_u256(rC, s_j12, base);

			// rD = dx_inv; update inv *= dx for g > 0
			if (g > 0)
			{
				u32 dx[8];
				ld_cg_256(rD, L2x_base + 2u * PartStride_u32 + (u32)(group - 1) * GrStride_u32);
				SubModP_PTX(dx, rC, rA);
				MulModP_PTX(rD, rD, inv);
				MulModP_PTX(inv, inv, dx);
			}
			else
			{
				Copy256_u32(rD, inv);
			}

			// rB = lambda = (jmp_y - y0) * dx_inv (y0 and dx_inv dead afterwards)
			{
				u32 jmp_y[8];
				load_j12_u256(jmp_y, s_j12, base + (inv_flag ? (4u * JMP_CNT) : (2u * JMP_CNT)));
				SubModP_PTX(rB, jmp_y, rB);
				MulModP_PTX(rB, rB, rD);
			}

			// rA = new_x = (lambda^2 + (2*P - x0 - jmp_x)) mod P via 45-IMAD full-symmetry SqrAddModP_PTX
			{
				u32 ad9[9];
				Calc2PMinusX1MinusX2_PTX(ad9, rA, rC);
				SqrAddModP_PTX(rA, rB, ad9);
				CanonP_PTX(rA);
			}

			// rD = new_y = ((jmp_x - new_x) * lambda + (-jmp_y)) mod P via fused MadModP_PTX
			{
				load_j12_u256(rD, s_j12, base + (inv_flag ? (2u * JMP_CNT) : (4u * JMP_CNT)));
				SubModP_PTX(rC, rC, rA);
				MadModP_PTX(rD, rC, rB, rD);
				CanonP_PTX(rD);
			}

			if (cur_half == 0)
				store_sx12(g, rA, sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11);
			else
				st_cg_256(L2x_base + g_off, rA);
			st_cg_256(L2x_base + PartStride_u32 + g_off, rD);

			if (is_jmp2 == 0u)
			{
				u32 jmp_next = (rA[0] & JMP_MASK) | ((rD[0] & 1u) ? 0u : INV_FLAG);
				if (jmp_ind == jmp_next)
					L1S2 |= (1u << group);
			}
			else
			{
				L1S2 &= ~(1u << group);
				jmp_ind |= JMP2_FLAG;
			}

			if ((rA[7] & Kparams.dp_mask) == 0u)
			{
				u32 kang_ind = gID + (u32)group * (Kparams.BlockCnt * BLOCK_SIZE);
				u32 ind = Kparams.DPTable[kang_ind];
				Kparams.DPTable[kang_ind] = ind + 1u;
				if (ind >= DPTABLE_MAX_CNT)
					ind = DPTABLE_MAX_CNT - 1u;
				uint4* dst = (uint4*)(Kparams.DPTable + Kparams.KangCnt + ((u64)kang_ind * DPTABLE_MAX_CNT + ind) * 4ull);
				dst[0] = make_uint4(rA[0], rA[1], rA[2], rA[3]);
				jmp_ind |= DP_FLAG;
			}

			st_cs_b16(&jlist_step[(u32)group * BLOCK_SIZE], jmp_ind);

			if (save_last)
			{
				u32* x_last = (u32*)Kparams.LastPnts + (u64)last_n * 2ull * (u64)PartStride_u32 + (u64)g_off + (u64)gID * 8ull;
				u32* y_last = x_last + PartStride_u32;
				int4 vx0 = make_int4((int)rA[0], (int)rA[1], (int)rA[2], (int)rA[3]);
				int4 vx1 = make_int4((int)rA[4], (int)rA[5], (int)rA[6], (int)rA[7]);
				int4 vy0 = make_int4((int)rD[0], (int)rD[1], (int)rD[2], (int)rD[3]);
				int4 vy1 = make_int4((int)rD[4], (int)rD[5], (int)rD[6], (int)rD[7]);
				st_cs_v4_b32(x_last,     vx0);
				st_cs_v4_b32(x_last + 4, vx1);
				st_cs_v4_b32(y_last,     vy0);
				st_cs_v4_b32(y_last + 4, vy1);
			}
		}
	}

	// Signal consumer SMs that this producer warp has completed all iterations.
	if (lane == 0u)
	{
		u32* prod_done_ptr = (u32*)(((u8*)Kparams.L2) + 96ull * (u64)Kparams.KangCnt + 0x0100u);
		atomicAdd(prod_done_ptr, 1u);
	}

	// Flush SaveRegs (half-group 0 X coordinates) back to L2 and save L1S2 mask.
	st_cg_256(L2x_base + 0u  * GrStride_u32, sx0.w);
	st_cg_256(L2x_base + 1u  * GrStride_u32, sx1.w);
	st_cg_256(L2x_base + 2u  * GrStride_u32, sx2.w);
	st_cg_256(L2x_base + 3u  * GrStride_u32, sx3.w);
	st_cg_256(L2x_base + 4u  * GrStride_u32, sx4.w);
	st_cg_256(L2x_base + 5u  * GrStride_u32, sx5.w);
	st_cg_256(L2x_base + 6u  * GrStride_u32, sx6.w);
	st_cg_256(L2x_base + 7u  * GrStride_u32, sx7.w);
	st_cg_256(L2x_base + 8u  * GrStride_u32, sx8.w);
	st_cg_256(L2x_base + 9u  * GrStride_u32, sx9.w);
	st_cg_256(L2x_base + 10u * GrStride_u32, sx10.w);
	st_cg_256(L2x_base + 11u * GrStride_u32, sx11.w);

	Kparams.L1S2[gID] = L1S2;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int GetTurboPTXSmInvCnt(int mpCnt, int major, int minor)
{
	int cm = major * 10 + minor;
	if (cm < 80)
		return 0;
	if (mpCnt < 16 || mpCnt > 256)
		return 0;
	int dev = 0;
	int maxOptinSmem = 0;
	if (cudaGetDevice(&dev) == cudaSuccess)
	{
		if (cudaDeviceGetAttribute(&maxOptinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
			maxOptinSmem < 97 * 1024)
			return 0;
	}
	int inv_cnt = (mpCnt + 17) / 18;
	if (inv_cnt < 1)
		inv_cnt = 1;
	if (mpCnt - inv_cnt < 12)
		return 0;
	return inv_cnt;
}

void CallGpuKernelA(TKparams Kparams, cudaStream_t stream)
{
	KernelA << < Kparams.BlockCnt, Kparams.BlockSize, Kparams.KernelA_LDS_Size, stream >> > (Kparams);
}
void CallGpuKernelB(TKparams Kparams, cudaStream_t stream)
{
	KernelB << < Kparams.BlockCnt, Kparams.BlockSize, Kparams.KernelB_LDS_Size, stream >> > (Kparams);
}
void CallGpuKernelC(TKparams Kparams, cudaStream_t stream)
{
	KernelC << < Kparams.BlockCnt, Kparams.BlockSize, Kparams.KernelC_LDS_Size, stream >> > (Kparams);
}

void CallGpuKernelGen(TKparams Kparams, cudaStream_t stream)
{
	KernelGen << < Kparams.BlockCnt, Kparams.BlockSize, 0, stream >> > (Kparams);
}

cudaError_t CallGpuKernelAB_TurboPTX(TKparams Kparams, int sm_inv_cnt, cudaStream_t stream)
{
	if (sm_inv_cnt <= 0)
	{
		CallGpuKernelA(Kparams, stream);
		cudaError_t err = cudaGetLastError();
		if (err != cudaSuccess)
			return err;
		CallGpuKernelB(Kparams, stream);
		return cudaGetLastError();
	}

	u32 smem_bytes = (Kparams.KernelA_LDS_Size >= 97u * 1024u) ? Kparams.KernelA_LDS_Size : (97u * 1024u);
	static u32 s_turbo_smem_configured[MAX_GPU_CNT] = { 0 };
	int dev = 0;
	cudaError_t err = cudaGetDevice(&dev);
	if (err != cudaSuccess)
		return err;
	if (dev < 0 || dev >= MAX_GPU_CNT || s_turbo_smem_configured[dev] < smem_bytes)
	{
		err = cudaFuncSetAttribute(KernelA_TurboPTX, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
		if (err != cudaSuccess)
			return err;
		if (dev >= 0 && dev < MAX_GPU_CNT)
			s_turbo_smem_configured[dev] = smem_bytes;
	}

	KernelA_TurboPTX << < Kparams.BlockCnt + (u32)sm_inv_cnt, Kparams.BlockSize, smem_bytes, stream >> > (Kparams);
	err = cudaGetLastError();
	if (err != cudaSuccess)
		return err;
	KernelB << < Kparams.BlockCnt, Kparams.BlockSize, Kparams.KernelB_LDS_Size, stream >> > (Kparams);
	return cudaGetLastError();
}

cudaError_t cuSetGpuParams(TKparams Kparams, u64* _jmp2_table, const u64* _g_pow2_table)
{
	cudaError_t err = cudaFuncSetAttribute(KernelA, cudaFuncAttributeMaxDynamicSharedMemorySize, Kparams.KernelA_LDS_Size);
	if (err != cudaSuccess)
		return err;
	err = cudaFuncSetAttribute(KernelB, cudaFuncAttributeMaxDynamicSharedMemorySize, Kparams.KernelB_LDS_Size);
	if (err != cudaSuccess)
		return err;
	err = cudaFuncSetAttribute(KernelC, cudaFuncAttributeMaxDynamicSharedMemorySize, Kparams.KernelC_LDS_Size);
	if (err != cudaSuccess)
		return err;
	// Best-effort opt-in SMEM configuration for KernelA_TurboPTX (may not be supported on SM < 8.0)
	{
		int dev = 0, maxOptinSmem = 0;
		u32 turbo_smem = (Kparams.KernelA_LDS_Size >= 97u * 1024u) ? Kparams.KernelA_LDS_Size : (97u * 1024u);
		if (cudaGetDevice(&dev) == cudaSuccess &&
			cudaDeviceGetAttribute(&maxOptinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
			maxOptinSmem >= (int)turbo_smem)
		{
			cudaFuncSetAttribute(KernelA_TurboPTX, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)turbo_smem);
		}
	}
	err = cudaMemcpyToSymbol(jmp2_table, _jmp2_table, JMP_CNT * 64);
	if (err != cudaSuccess)
		return err;
	err = cudaMemcpyToSymbol(g_pow2_table, _g_pow2_table, 192 * 64);
	if (err != cudaSuccess)
		return err;
	return cudaSuccess;
}
