// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#include <iostream>
#include <stdlib.h>
#include "cuda_runtime.h"
#include "cuda.h"

#include "GpuKang.h"

cudaError_t cuSetGpuParams(TKparams Kparams, u64* _jmp2_table, const u64* _g_pow2_table);
void CallGpuKernelGen(TKparams Kparams, cudaStream_t stream = 0);
void CallGpuKernelA(TKparams Kparams, cudaStream_t stream = 0);
void CallGpuKernelB(TKparams Kparams, cudaStream_t stream = 0);
void CallGpuKernelC(TKparams Kparams, cudaStream_t stream = 0);

void AddPointsToList(u32* data, int cnt, u32 KangCnt, u64 ops_cnt, int JumperInd);
extern bool gGenMode; //tames generation mode

RCGpuKang::RCGpuKang()
{
	StopFlag = false;
	Range = 0;
	DP = 0;
	hasRestarts.store(false, std::memory_order_relaxed);
	DPs_out_dev[0] = DPs_out_dev[1] = NULL;
	DPs_out_host[0] = DPs_out_host[1] = NULL;
	DPs_cnt_host[0] = DPs_cnt_host[1] = NULL;
	DPs_pinned = false;
	memset(&Kparams, 0, sizeof(Kparams));
	stream_compute = NULL;
	stream_xfer = NULL;
	ev_kernelB[0] = ev_kernelB[1] = NULL;
	ev_cnt[0] = ev_cnt[1] = NULL;
	RndPnts = NULL;
	EcJumps1 = EcJumps2 = EcJumps3 = NULL;
	cur_stats_ind = 0;
	memset(SpeedStats, 0, sizeof(SpeedStats));
	Inv_DataSize = 0;
	fnKernelA = NULL;
	fnKernelB = NULL;
	persistingL2CacheMaxSize = 0;
	accessPolicyMaxWindowSize = 0;
	CudaIndex = 0;
	mpCnt = 0;
	KangCnt = 0;
	JumperInd = 0;
	Failed = false;
	Is5xxx = false;
	sm_inv_cnt = 0;
	memset(dbg, 0, sizeof(dbg));
}

RCGpuKang::~RCGpuKang()
{
}

int RCGpuKang::CalcKangCnt()
{
	Kparams.BlockCnt = mpCnt - sm_inv_cnt;
	Kparams.BlockSize = BLOCK_SIZE;
	Kparams.GroupCnt = PNT_GROUP_CNT;
	return Kparams.BlockSize * Kparams.GroupCnt * Kparams.BlockCnt;
}

//executes in main thread
bool RCGpuKang::Prepare(EcPoint _PntToSolve, int _Range, int _DP, EcJMP* _EcJumps1, EcJMP* _EcJumps2, EcJMP* _EcJumps3)
{
	PntToSolve = _PntToSolve;
	Range = _Range;
	DP = _DP;
	EcJumps1 = _EcJumps1;
	EcJumps2 = _EcJumps2;
	EcJumps3 = _EcJumps3;
	StopFlag = false;
	Failed = false;
	hasRestarts.store(false, std::memory_order_relaxed);
	u64 total_mem = 0;
	memset(dbg, 0, sizeof(dbg));
	memset(SpeedStats, 0, sizeof(SpeedStats));
	cur_stats_ind = 0;

	cudaError_t err;
	err = cudaSetDevice(CudaIndex);
	if (err != cudaSuccess)
		return false;

	Kparams.BlockCnt = mpCnt - sm_inv_cnt;
	Kparams.BlockSize = BLOCK_SIZE;
	Kparams.GroupCnt = PNT_GROUP_CNT;
	KangCnt = Kparams.BlockSize * Kparams.GroupCnt * Kparams.BlockCnt;
	Kparams.KangCnt = KangCnt;
	Kparams.DP = DP;
	Kparams.KernelA_LDS_Size = 98 * 1024;
	Kparams.KernelB_LDS_Size = 48 * 1024;
	Kparams.KernelC_LDS_Size = 96 * JMP_CNT;
	Kparams.IsGenMode = gGenMode;
	Kparams.dp_mask = (u32)((1ull << DP) - 1);
	Kparams.iter_cnt = STEP_CNT;
	Kparams.StopThr = (int)(0.5 * (Kparams.BlockCnt * 8)); //at the end, work will be stopped when number of finished producers is higher than this value. Must be <(WarpCnt-32)

	if (sm_inv_cnt)
	{
		char path[500];
		path[0] = 0;
	//	GetExeDir(path, 500);
	//	strcat(path, "/");
		if (Is5xxx)
			strcat(path, "kernel_sm120.cubin");
		else
			strcat(path, "kernel_sm89.cubin");
		if (!cc.LoadCubin(path))
			return false;
		if (!cc.PrepareKernel("KernelA", Kparams.KernelA_LDS_Size, &fnKernelA))
			return false;
		if (!cc.PrepareKernel("KernelB", Kparams.KernelB_LDS_Size, &fnKernelB))
			return false;
	}

	err = cudaStreamCreateWithFlags(&stream_compute, cudaStreamNonBlocking);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaStreamCreate(compute) failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	err = cudaStreamCreateWithFlags(&stream_xfer, cudaStreamNonBlocking);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaStreamCreate(xfer) failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	for (int s = 0; s < 2; s++)
	{
		if (cudaEventCreateWithFlags(&ev_kernelB[s], cudaEventDisableTiming) != cudaSuccess ||
			cudaEventCreateWithFlags(&ev_cnt[s], cudaEventDisableTiming) != cudaSuccess)
		{
			printf("GPU %d, cudaEventCreate failed\n", CudaIndex);
			return false;
		}
	}

//allocate gpu mem
	u64 size;
	//L2	
	//additional data for asm kernels: about 650KB only
	Inv_DataSize = 1024; //a few atomic counters (better to place them at 0x00 and at 0x80 to avoid same L2 line) plus some reserved (padding), 1024 bytes total //0x400
	Inv_DataSize += 4 * 256 * 8; //atomic iter counters for warps(producers) //0x2000
	Inv_DataSize += 4 * (32 * 1024); //queue 32K cells
	Inv_DataSize += (32 * 4) * 256 * 8; //plus mailboxes OUT (send), 256 - max number of SM, every SM has 8 warps, so 2K producers
	Inv_DataSize += (32 * 4) * 256 * 8; //plus mailboxes IN (recv), 256 - max number of SM, every SM has 8 warps, so 2K producers
	Inv_DataSize += 4 * 256 * 8; //plus ReadyFlag for mailboxes

	u64 PartStride = (u64)PNT_GROUP_CNT * (u64)Kparams.BlockCnt * 256ull * 32ull;
	u64 L2size = (u64)Kparams.KangCnt * (3 * 32) + (u64)Inv_DataSize;
	total_mem += L2size;
	err = cudaMalloc((void**)&Kparams.L2, L2size);
	if (err != cudaSuccess)
	{
		printf("GPU %d, Allocate L2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	if (persistingL2CacheMaxSize > 0)
	{
		// In turbo mode, first half-group of X lives in SaveRegs registers for the entire main loop,
		// so shift the persisting L2 window past it (and toward the tail if hot_size > persist_size
		// so the 650 KB Inv_Data mailboxes/queues at the end of L2 remain pinned).
		u64 hot_offset = sm_inv_cnt ? (PartStride / 2) : 0;
		u64 hot_size = L2size - hot_offset;
		u64 persist_size = (hot_size < (u64)persistingL2CacheMaxSize) ? hot_size : (u64)persistingL2CacheMaxSize;
		if (accessPolicyMaxWindowSize > 0 && persist_size > (u64)accessPolicyMaxWindowSize)
			persist_size = (u64)accessPolicyMaxWindowSize;
		if (sm_inv_cnt && hot_size > persist_size)
			hot_offset = L2size - persist_size;
		cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_size);

		cudaStreamAttrValue stream_attribute;
		memset(&stream_attribute, 0, sizeof(stream_attribute));
		stream_attribute.accessPolicyWindow.base_ptr = ((u8*)Kparams.L2) + hot_offset;
		stream_attribute.accessPolicyWindow.num_bytes = persist_size;
		stream_attribute.accessPolicyWindow.hitRatio = 1.0f;
		stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
		stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
		err = cudaStreamSetAttribute(stream_compute, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaStreamSetAttribute failed: %s\n", CudaIndex, cudaGetErrorString(err));
			return false;
		}
	}

	size = (u64)MAX_DP_CNT * GPU_DP_SIZE + 16;
	for (int s = 0; s < 2; s++)
	{
		total_mem += size;
		err = cudaMalloc((void**)&DPs_out_dev[s], size);
		if (err != cudaSuccess)
		{
			printf("GPU %d Allocate GpuOut[%d] memory failed: %s\n", CudaIndex, s, cudaGetErrorString(err));
			return false;
		}
	}
	Kparams.DPs_out = DPs_out_dev[0];

	DPs_pinned = true;
	for (int s = 0; s < 2; s++)
	{
		if (cudaHostAlloc((void**)&DPs_out_host[s], (size_t)MAX_DP_CNT * GPU_DP_SIZE, cudaHostAllocDefault) != cudaSuccess ||
			cudaHostAlloc((void**)&DPs_cnt_host[s], sizeof(u32), cudaHostAllocDefault) != cudaSuccess)
		{
			DPs_pinned = false;
			break;
		}
	}
	if (!DPs_pinned)
	{
		for (int s = 0; s < 2; s++)
		{
			if (DPs_out_host[s]) { cudaFreeHost(DPs_out_host[s]); DPs_out_host[s] = NULL; }
			if (DPs_cnt_host[s]) { cudaFreeHost(DPs_cnt_host[s]); DPs_cnt_host[s] = NULL; }
		}
		for (int s = 0; s < 2; s++)
		{
			DPs_out_host[s] = (u32*)malloc((size_t)MAX_DP_CNT * GPU_DP_SIZE);
			DPs_cnt_host[s] = (u32*)malloc(sizeof(u32));
		}
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps1, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps1 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps2, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps3, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps3 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = 2 * (u64)KangCnt * (STEP_CNT + MD_LEN);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.JumpsList, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate JumpsList memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * (16 * DPTABLE_MAX_CNT + sizeof(u32)); //we store 16bytes of X
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.DPTable, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate DPTable memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)mpCnt * Kparams.BlockSize * sizeof(u64);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.L1S2, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate L1S2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * MD_LEN * (2 * 32);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LastPnts, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LastPnts memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * MD_LEN * sizeof(u64);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LoopTable, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LoopTable memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += 1024;
	err = cudaMalloc((void**)&Kparams.dbg_buf, 1024);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate dbg_buf memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = sizeof(u32) * (u64)KangCnt + 8;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LoopedKangs, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LoopedKangs memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = 32ull * KangCnt;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.dists, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate dists memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	/////////////////
	size = JMP_CNT * 32 * 2 * 3;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.Jumps12, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps12 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	u32* pJumps12 = (u32*)malloc(JMP_CNT * 32 * 2 * 3); //96KB
	int part_ofs = 4 * JMP_CNT;
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(pJumps12 + i * 4, EcJumps1[i].p.x.data, 16);
		memcpy(pJumps12 + i * 4 + part_ofs, EcJumps1[i].p.x.data + 2, 16);
		memcpy(pJumps12 + i * 4 + 2 * part_ofs, EcJumps1[i].p.y.data, 16);
		memcpy(pJumps12 + i * 4 + 3 * part_ofs, EcJumps1[i].p.y.data + 2, 16);

		EcInt ng = EcJumps1[i].p.y;
		ng.NegModP();
		memcpy(pJumps12 + i * 4 + 4 * part_ofs, ng.data, 16);
		memcpy(pJumps12 + i * 4 + 5 * part_ofs, ng.data + 2, 16);
	}
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4, EcJumps2[i].p.x.data, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + part_ofs, EcJumps2[i].p.x.data + 2, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 2 * part_ofs, EcJumps2[i].p.y.data, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 3 * part_ofs, EcJumps2[i].p.y.data + 2, 16);

		EcInt ng = EcJumps2[i].p.y;
		ng.NegModP();
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 4 * part_ofs, ng.data, 16);
		memcpy(pJumps12 + 48 * 1024 / 4 + i * 4 + 5 * part_ofs, ng.data + 2, 16);
	}
	err = cudaMemcpy(Kparams.Jumps12, pJumps12, JMP_CNT * 32 * 2 * 3, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(pJumps12);
		printf("GPU %d, cudaMemcpy Jumps12 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(pJumps12);

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.JmpDists12, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate JmpDists12 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	EcInt val193b;
	val193b.SetHexStr("1000000000000000000000000000000000000000000000000");
	u32* jd12 = (u32*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(jd12 + i * 4, EcJumps1[i].dist.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4), EcJumps1[i].dist.data + 2, 8);
		EcInt neg = val193b;
		neg.Sub(EcJumps1[i].dist);
		memcpy(jd12 + i * 4 + (8 * 1024 / 4), neg.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4) + (4 * 1024 / 4), neg.data + 2, 8);

		memcpy(jd12 + i * 4 + (16 * 1024 / 4), EcJumps2[i].dist.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4) + (8 * 1024 / 4), EcJumps2[i].dist.data + 2, 8);
		neg = val193b;
		neg.Sub(EcJumps2[i].dist);
		memcpy(jd12 + i * 4 + (24 * 1024 / 4), neg.data, 16);
		memcpy(jd12 + i * 2 + (32 * 1024 / 4) + (12 * 1024 / 4), neg.data + 2, 8);
	}
	err = cudaMemcpy(Kparams.JmpDists12, jd12, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(jd12);
		printf("GPU %d, cudaMemcpy JmpDists12 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(jd12);
//jmp1
	u64* buf = (u64*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps1[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps1[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps1[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps1, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(buf);
		printf("GPU %d, cudaMemcpy Jumps1 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);
//jmp2
	buf = (u64*)malloc(JMP_CNT * 96);
	u64* jmp2_table = (u64*)malloc(JMP_CNT * 64);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps2[i].p.x.data, 32);
		memcpy(jmp2_table + i * 8, EcJumps2[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps2[i].p.y.data, 32);
		memcpy(jmp2_table + i * 8 + 4, EcJumps2[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps2[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps2, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(buf);
		free(jmp2_table);
		printf("GPU %d, cudaMemcpy Jumps2 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);

	u64 g_pow2_table[192 * 8];
	GetGPow2Table(g_pow2_table, 192);

	err = cuSetGpuParams(Kparams, jmp2_table, g_pow2_table);
	if (err != cudaSuccess)
	{
		free(jmp2_table);
		printf("GPU %d, cuSetGpuParams failed: %s!\r\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(jmp2_table);
//jmp3
	buf = (u64*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps3[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps3[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps3[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps3, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		free(buf);
		printf("GPU %d, cudaMemcpy Jumps3 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);

	printf("GPU %d: allocated %llu MB, %d kangaroos.\r\n", CudaIndex, total_mem / (1024 * 1024), KangCnt);
	return true;
}

void RCGpuKang::Release()
{
	if (RndPnts) { free(RndPnts); RndPnts = NULL; }
	for (int s = 0; s < 2; s++)
	{
		if (DPs_pinned)
		{
			if (DPs_out_host[s]) { cudaFreeHost(DPs_out_host[s]); DPs_out_host[s] = NULL; }
			if (DPs_cnt_host[s]) { cudaFreeHost(DPs_cnt_host[s]); DPs_cnt_host[s] = NULL; }
		}
		else
		{
			if (DPs_out_host[s]) { free(DPs_out_host[s]); DPs_out_host[s] = NULL; }
			if (DPs_cnt_host[s]) { free(DPs_cnt_host[s]); DPs_cnt_host[s] = NULL; }
		}
		if (DPs_out_dev[s]) { cudaFree(DPs_out_dev[s]); DPs_out_dev[s] = NULL; }
		if (ev_kernelB[s]) { cudaEventDestroy(ev_kernelB[s]); ev_kernelB[s] = NULL; }
		if (ev_cnt[s]) { cudaEventDestroy(ev_cnt[s]); ev_cnt[s] = NULL; }
	}
	Kparams.DPs_out = NULL;
	if (stream_compute) { cudaStreamDestroy(stream_compute); stream_compute = NULL; }
	if (stream_xfer) { cudaStreamDestroy(stream_xfer); stream_xfer = NULL; }
	cudaFree(Kparams.LoopedKangs);
	cudaFree(Kparams.dbg_buf);
	cudaFree(Kparams.LoopTable);
	cudaFree(Kparams.LastPnts);
	cudaFree(Kparams.L1S2);
	cudaFree(Kparams.DPTable);
	cudaFree(Kparams.JumpsList);
	cudaFree(Kparams.Jumps3);
	cudaFree(Kparams.Jumps2);
	cudaFree(Kparams.Jumps1);
	cudaFree(Kparams.L2);
	cudaFree(Kparams.dists);
	cudaFree(Kparams.Jumps12);
	cudaFree(Kparams.JmpDists12);
	cc.Unload();
	fnKernelA = NULL;
	fnKernelB = NULL;
}

void RCGpuKang::Stop()
{
	StopFlag = true;
}

void RCGpuKang::DoRestartKangs()
{
	cr.Enter();
	if (lsToRestart.empty())
	{
		hasRestarts.store(false, std::memory_order_relaxed);
		cr.Leave();
		return;
	}

	EcInt WildRange, x32;
	x32.Set(1);
	x32.ShiftLeft(Range - 5);
	WildRange.Set(0);
	for (int i = 0; i < 32 + 2; i++) // +2 to smooth edges, PntToSolve must be RealPntToSolve+x32
		WildRange.Add(x32);

	cudaError_t err;
	for (int i = 0; i < (int)lsToRestart.size(); i++)
	{
		int KangInd = lsToRestart[i];

		EcInt d;
		if (KangInd < KangCnt / 3)
			d.RndMax(x32); //TAME kangs
		else
		{
			d.RndMax(WildRange);
			d.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		}
		memcpy(RndPnts[KangInd].priv, d.data, 32);

#ifdef DEBUG_MODE
		EcPoint pnt = ec.MultiplyG_Fast(d);
#else
		EcPoint pnt = ec.MultiplyG(d);
#endif
		if (KangInd >= KangCnt / 3)
			pnt = ec.AddPoints(pnt, PntWild);
		pnt.SaveToBuffer64((u8*)RndPnts[KangInd].x);

		////copy pnt to gpu
		err = cudaMemcpy(Kparams.L2 + 4 * KangInd, RndPnts[KangInd].x, 32, cudaMemcpyHostToDevice);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
			cr.Leave();
			return;
		}
		err = cudaMemcpy(Kparams.L2 + 4 * KangCnt + 4 * KangInd, RndPnts[KangInd].y, 32, cudaMemcpyHostToDevice);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
			cr.Leave();
			return;
		}
		err = cudaMemcpy(Kparams.dists + 4 * KangInd, RndPnts[KangInd].priv, 24, cudaMemcpyHostToDevice);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaMemcpy failed: %s\n", CudaIndex, cudaGetErrorString(err));
			cr.Leave();
			return;
		}
	}

	lsToRestart.clear();
	hasRestarts.store(false, std::memory_order_relaxed);
	cr.Leave();
}

void RCGpuKang::GenerateRndDistances()
{
	EcInt WildRange, x32;
	x32.Set(1);
	x32.ShiftLeft(Range - 5);
	WildRange.Set(0);
	for (int i = 0; i < 32 + 2; i++) // +2 to smooth edges, PntToSolve must be RealPntToSolve+x32
		WildRange.Add(x32);

	// Lock-free per-GPU PRNG seeded once from global rng (eliminates ~1M mutex lock/unlocks per GPU)
	u64 seed = GetRndU64() ^ ((u64)(CudaIndex + 1) * 0x9E3779B97F4A7C15ull);
	std::mt19937_64 local_rng(seed);
	int tame_end = KangCnt / 3;

	for (int i = 0; i < KangCnt; i++)
	{
		EcInt d;
		if (i < tame_end)
			d.RndMax(x32, local_rng); //TAME kangs
		else
		{
			d.RndMax(WildRange, local_rng);
			d.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		}
		memcpy(RndPnts[i].priv, d.data, 24);
		RndPnts[i].priv[3] = 0;
	}
}

bool RCGpuKang::Start()
{
	if (Failed)
		return false;

	cudaError_t err;
	err = cudaSetDevice(CudaIndex);
	if (err != cudaSuccess)
		return false;

	HalfRange.Set(1);
	HalfRange.ShiftLeft(Range - 1);
	PntHalfRange = ec.MultiplyG(HalfRange);
	NegPntHalfRange = PntHalfRange;
	NegPntHalfRange.y.NegModP();

	PntWild = PntToSolve; //to smooth edges PntToSolve = RealPnt+x32 (added in caller)
	PntWild.y.NegModP(); //negate

	RndPnts = (TPointPriv*)malloc((size_t)KangCnt * 96);
	GenerateRndDistances();

	//calc start points on GPU
	u8 buf_PntWild[64];
	PntWild.SaveToBuffer64(buf_PntWild);
	int tame_end = KangCnt / 3;

	u8* gpu_pnts = (u8*)malloc(96ull * KangCnt);
	u8* gx = gpu_pnts;
	u8* gy = gpu_pnts + 32ull * KangCnt;
	u8* gd = gpu_pnts + 64ull * KangCnt;

	memset(gx, 0, 32ull * tame_end);
	memset(gy, 0, 32ull * tame_end);
	for (int i = tame_end; i < KangCnt; i++)
	{
		memcpy(gx + 32ull * i, buf_PntWild, 32);
		memcpy(gy + 32ull * i, buf_PntWild + 32, 32);
	}
	for (int i = 0; i < KangCnt; i++)
		memcpy(gd + 32ull * i, RndPnts[i].priv, 32);

	//copy to gpu once, then D2D copy dists instead of a second PCIe H2D transfer
	err = cudaMemcpy(Kparams.L2, gpu_pnts, 96ull * KangCnt, cudaMemcpyHostToDevice);
	free(gpu_pnts);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy gpu_pnts failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	err = cudaMemcpyAsync(Kparams.dists, Kparams.L2 + 8ull * KangCnt, 32ull * KangCnt, cudaMemcpyDeviceToDevice, stream_compute);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpyAsync dists failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	CallGpuKernelGen(Kparams, stream_compute);

	err = cudaMemsetAsync(Kparams.L1S2, 0, (size_t)mpCnt * Kparams.BlockSize * 8, stream_compute);
	if (err != cudaSuccess)
		return false;
	cudaMemsetAsync(Kparams.dbg_buf, 0, 1024, stream_compute);
	cudaMemsetAsync(Kparams.LoopTable, 0, (size_t)KangCnt * MD_LEN * sizeof(u64), stream_compute);
	return true;
}

#ifdef DEBUG_MODE
int RCGpuKang::Dbg_CheckKangs()
{
	u64 PartStride = (u64)PNT_GROUP_CNT * (u64)Kparams.BlockCnt * 256ull * 32ull;
	u64* kangs = (u64*)malloc((size_t)Kparams.KangCnt * 64);
	u64* dists = (u64*)malloc((size_t)Kparams.KangCnt * 32);
	cudaMemcpy(kangs, Kparams.L2, (size_t)Kparams.KangCnt * 64, cudaMemcpyDeviceToHost);
	cudaMemcpy(dists, Kparams.dists, (size_t)Kparams.KangCnt * 32, cudaMemcpyDeviceToHost);
	int res = 0;
	for (int i = 0; i < KangCnt; i++)
	{
		EcPoint Pnt, p;
		memcpy(Pnt.x.data, &kangs[i * 4 + 0], 32);
		memcpy(Pnt.y.data, &kangs[i * 4 + 0 + PartStride / 8], 32);

		EcInt dist;
		dist.Set(0);
		memcpy(dist.data, &dists[i * 4], 24);
		bool neg = false;
		if (dist.data[2] >> 63)
		{
			neg = true;
			memset(((u8*)dist.data) + 24, 0xFF, 16);
			dist.Neg();
		}
		p = ec.MultiplyG_Fast(dist);
		if (neg)
			p.y.NegModP();
		if (i >= KangCnt / 3)
			p = ec.AddPoints(PntWild, p);
		if (!p.IsEqual(Pnt))
			res++;
	}
	free(kangs);
	free(dists);
	return res;
}
#endif

extern u32 gTotalErrors;

//executes in separate thread
void RCGpuKang::Execute()
{
	cudaSetDevice(CudaIndex);

	if (!Start())
	{
		gTotalErrors++;
		Release();
		return;
	}
#ifdef DEBUG_MODE
	u64 iter = 1;
#endif
	const u64 pnt_cnt = (u64)KangCnt * STEP_CNT;
	int cur = 0;
	int prev = 0;
	bool has_pending = false;
	u64 prev_t = GetTickCount64();

	auto ProcessCompleted = [&](int slot) -> bool {
		cudaError_t serr = cudaEventSynchronize(ev_cnt[slot]);
		if (serr != cudaSuccess)
		{
			printf("GPU %d, CallGpuKernel failed: %s\r\n", CudaIndex, cudaGetErrorString(serr));
			gTotalErrors++;
			return false;
		}

		u32 cnt = *DPs_cnt_host[slot];
		if (cnt >= MAX_DP_CNT)
		{
			cnt = MAX_DP_CNT;
			printf("GPU %d, gpu DP buffer overflow, some points lost, increase DP value!\r\n", CudaIndex);
		}

		if (cnt)
		{
			serr = cudaMemcpyAsync(DPs_out_host[slot], DPs_out_dev[slot] + 4, (size_t)cnt * GPU_DP_SIZE, cudaMemcpyDeviceToHost, stream_xfer);
			if (serr != cudaSuccess)
			{
				gTotalErrors++;
				return false;
			}
			serr = cudaStreamSynchronize(stream_xfer);
			if (serr != cudaSuccess)
			{
				gTotalErrors++;
				return false;
			}
			AddPointsToList(DPs_out_host[slot], (int)cnt, KangCnt, pnt_cnt, JumperInd);
		}

		u64 t2 = GetTickCount64();
		u64 tm = t2 - prev_t;
		if (!tm)
			tm = 1;
		prev_t = t2;
		int cur_speed = (int)(pnt_cnt / (tm * 1000));
		SpeedStats[cur_stats_ind] = cur_speed;
		cur_stats_ind = (cur_stats_ind + 1) % STATS_WND_SIZE;
		return true;
	};

	while (!StopFlag)
	{
		if (hasRestarts.load(std::memory_order_relaxed))
		{
			cudaStreamSynchronize(stream_compute);
			DoRestartKangs();
		}

		Kparams.DPs_out = DPs_out_dev[cur];

		cudaMemsetAsync(Kparams.DPs_out, 0, 4, stream_compute);
		cudaMemsetAsync(Kparams.DPTable, 0, (size_t)KangCnt * sizeof(u32), stream_compute);
		cudaMemsetAsync(Kparams.LoopedKangs, 0, 8, stream_compute);

		if (sm_inv_cnt) //use turbo asm kernels
			Asm_CallGpuKernelAB();
		else
		{
			CallGpuKernelA(Kparams, stream_compute);
			CallGpuKernelB(Kparams, stream_compute);
		}

		// Signal KernelB completion so stream_xfer can fetch DP count while KernelC & next KernelA run
		cudaEventRecord(ev_kernelB[cur], stream_compute);
		CallGpuKernelC(Kparams, stream_compute);

		// Overlap: while GPU executes iteration `cur`, drain & process iteration `prev`
		if (has_pending)
		{
			if (!ProcessCompleted(prev))
			{
				has_pending = false;
				break;
			}
		}

		// Queue async DP count D2H for `cur` now that stream_xfer is idle
		cudaStreamWaitEvent(stream_xfer, ev_kernelB[cur], 0);
		cudaMemcpyAsync(DPs_cnt_host[cur], DPs_out_dev[cur], 4, cudaMemcpyDeviceToHost, stream_xfer);
		cudaEventRecord(ev_cnt[cur], stream_xfer);

#ifdef DEBUG_MODE
		cudaStreamSynchronize(stream_compute);
		cudaMemcpy(dbg, Kparams.dbg_buf, 1024, cudaMemcpyDeviceToHost);
		if ((iter % 300) == 0)
		{
			int corr_cnt = Dbg_CheckKangs();
			if (corr_cnt)
			{
				printf("DBG: GPU %d, KANGS CORRUPTED: %d\r\n", CudaIndex, corr_cnt);
				gTotalErrors++;
			}
			else
				printf("DBG: GPU %d, ALL KANGS OK!\r\n", CudaIndex);
		}
		iter++;
#endif

		prev = cur;
		cur ^= 1;
		has_pending = true;
	}

	if (has_pending)
		ProcessCompleted(prev);
	cudaStreamSynchronize(stream_compute);
	cudaStreamSynchronize(stream_xfer);

	Release();
}

void RCGpuKang::ToRestartKangaroo(int KangInd)
{
	cr.Enter();
	lsToRestart.push_back(KangInd);
	hasRestarts.store(true, std::memory_order_relaxed);
	cr.Leave();
}

int RCGpuKang::GetStatsSpeed()
{
	int res = SpeedStats[0];
	for (int i = 1; i < STATS_WND_SIZE; i++)
		res += SpeedStats[i];
	return res / STATS_WND_SIZE;
}

void RCGpuKang::Asm_CallGpuKernelAB()
{
	cudaMemsetAsync(((u8*)Kparams.L2) + 96ull * Kparams.KangCnt, 0, Inv_DataSize, stream_compute);
	if (!cc.LaunchKernel(fnKernelA, Kparams.BlockCnt + sm_inv_cnt, Kparams.BlockSize, Kparams.KernelA_LDS_Size, stream_compute, &Kparams))
		fprintf(stderr, "KernelA failed!");

	if (!cc.LaunchKernel(fnKernelB, Kparams.BlockCnt, Kparams.BlockSize, Kparams.KernelB_LDS_Size, stream_compute, &Kparams))
		fprintf(stderr, "KernelB failed!");
}