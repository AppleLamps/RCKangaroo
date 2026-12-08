// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#pragma once

#include <atomic>
#include "Ec.h"
#include "CallCubin.h"

#define STATS_WND_SIZE	16
#define WILD3			2  // Wild3 kangs (c = 3) for Balanced Mod-12

enum HerdMode
{
	HERD_SOTA2 = 0,
	HERD_MOD12 = 1,
	HERD_TAMES_GEN = 2,
	HERD_TAMES_SOLVE = 3
};

void GetHerdBounds(u32 KangCnt, int herd_mode, u32& tame0e_end, u32& tame_end, u32& wild1_end);

struct EcJMP
{
	EcPoint p;
	EcInt dist;
};

//96bytes size
struct TPointPriv
{
	u64 x[4];
	u64 y[4];
	u64 priv[4];
};

class RCGpuKang
{
private:
	bool StopFlag;
	EcPoint PntToSolve;
	int Range; //in bits
	int DP; //in bits
	Ec ec;

	CriticalSection cr;
	std::vector<int> lsToRestart; //list of kangs to restart
	std::atomic<bool> hasRestarts;
	void DoRestartKangs();

	u32* DPs_out_dev[2];
	u32* DPs_out_host[2];
	u32* DPs_cnt_host[2];
	bool DPs_pinned;
	TKparams Kparams;

	cudaStream_t stream_compute;
	cudaStream_t stream_xfer;
	cudaEvent_t ev_kernelB[2];
	cudaEvent_t ev_cnt[2];

	EcInt HalfRange;
	EcPoint PntHalfRange;
	EcPoint NegPntHalfRange;
	TPointPriv* RndPnts;
	EcJMP* EcJumps1;
	EcJMP* EcJumps2;
	EcJMP* EcJumps3;

	EcPoint PntWild;
	EcPoint PntWild3;

	int cur_stats_ind;
	int SpeedStats[STATS_WND_SIZE];

	int Inv_DataSize;

	void GenerateRndDistances();
	bool Start();
	void Release();
#ifdef DEBUG_MODE
	int Dbg_CheckKangs();
#endif

	TCubinCall cc;
	CUfunction fnKernelA;
	CUfunction fnKernelB;
	void Asm_CallGpuKernelAB();
public:
	RCGpuKang();
	~RCGpuKang();

	int persistingL2CacheMaxSize;
	int accessPolicyMaxWindowSize;
	int CudaIndex; //gpu index in cuda
	int mpCnt;
	int KangCnt;
	int JumperInd;
	bool Failed;

	bool Is5xxx;
	bool UseTurboPTX;
	int HerdModeVal;
	int sm_inv_cnt; //number of SMs used for inverse calculation

	int CalcKangCnt();
	bool Prepare(EcPoint _PntToSolve, int _Range, int _DP, EcJMP* _EcJumps1, EcJMP* _EcJumps2, EcJMP* _EcJumps3);
	void Stop();
	void Execute();
	void ToRestartKangaroo(int KangInd);

	u32 dbg[256];

	int GetStatsSpeed();
};
