// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#include "cuda_runtime.h"
#include "cuda.h"

#include "defs.h"
#include "utils.h"
#include "GpuKang.h"

int GetTurboPTXSmInvCnt(int mpCnt, int major, int minor);

enum EngineMode
{
	ENGINE_AUTO = 0,
	ENGINE_CPP = 1,
	ENGINE_CUBIN = 2,
	ENGINE_PTX = 3
};

EcJMP EcJumps1[JMP_CNT];
EcJMP EcJumps2[JMP_CNT];
EcJMP EcJumps3[JMP_CNT];

RCGpuKang* GpuKangs[MAX_GPU_CNT];
int GpuCnt;
volatile long ThrCnt;
volatile bool gSolved;

EcInt Int_HalfRange;
EcPoint Pnt_HalfRange;
EcPoint Pnt_NegHalfRange;
EcInt x32;
EcPoint Pntx32;
Ec ec;

CriticalSection csAddPoints;
u8* pPntList;
u8* pPntList2;
volatile int PntIndex;
TFastBase db;
EcPoint gPntToSolve;
EcInt gPrivKey;

volatile u64 TotalOps;
u32 TotalSolved;
u32 gTotalErrors;
volatile u64 PntTotalOps;
bool IsBench;

u32 gDP;
u32 gRange;
EcInt gStart;
bool gStartSet;
EcPoint gPubKey;
u8 gGPUs_Mask[MAX_GPU_CNT];
char gTamesFileName[1024];
double gMax;
bool gGenMode; //tames generation mode
bool gUseTames; //solving with loaded tames (100% WILD)
bool gSota2Mode; //legacy SOTA v2 (2-herd + Range-10 Jumps2)
double gTameCapMB; //optional Heavy-Tree cap in MB for -tames generation
EngineMode gEngineMode;
int gHerdMode;
bool gIsOpsLimit;

#pragma pack(push, 1)
struct DBRec
{
	u8 x[12];
	u8 d[22];
	u8 type; //0 - tame (or Heavy-Tree weight in gGenMode), 1 - wild1, 2 - wild3
};
#pragma pack(pop)

void InitGpus()
{
	GpuCnt = 0;
	int gcnt = 0;
	cudaGetDeviceCount(&gcnt);
	if (gcnt > MAX_GPU_CNT)
		gcnt = MAX_GPU_CNT;

//	gcnt = 1; //dbg
	if (!gcnt)
		return;

	int drv, rt;
	cudaRuntimeGetVersion(&rt);
	cudaDriverGetVersion(&drv);
	char drvver[100];
	sprintf(drvver, "%d.%d/%d.%d", drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);

	printf("CUDA devices: %d, CUDA driver/runtime: %s\r\n", gcnt, drvver);
	cudaError_t cudaStatus;
	for (int i = 0; i < gcnt; i++)
	{
		cudaStatus = cudaSetDevice(i);
		if (cudaStatus != cudaSuccess)
		{
			printf("cudaSetDevice for gpu %d failed!\r\n", i);
			continue;
		}

		if (!gGPUs_Mask[i])
			continue;

		cudaDeviceProp deviceProp;
		cudaGetDeviceProperties(&deviceProp, i);
		printf("GPU %d: %s, %.2f GB, %d CUs, cap %d.%d, PCI %d, L2 size: %d KB\r\n", i, deviceProp.name, ((float)(deviceProp.totalGlobalMem / (1024 * 1024))) / 1024.0f, deviceProp.multiProcessorCount, deviceProp.major, deviceProp.minor, deviceProp.pciBusID, deviceProp.l2CacheSize / 1024);
		int cm = deviceProp.major * 10 + deviceProp.minor;

		if (deviceProp.major < 6)
		{
			printf("GPU %d - not supported, skip\r\n", i);
			continue;
		}

		cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);

		GpuKangs[GpuCnt] = new RCGpuKang();
		GpuKangs[GpuCnt]->CudaIndex = i;
		GpuKangs[GpuCnt]->persistingL2CacheMaxSize = deviceProp.persistingL2CacheMaxSize;
		GpuKangs[GpuCnt]->accessPolicyMaxWindowSize = deviceProp.accessPolicyMaxWindowSize;
		GpuKangs[GpuCnt]->mpCnt = deviceProp.multiProcessorCount;
		GpuKangs[GpuCnt]->JumperInd = GpuCnt;
		GpuKangs[GpuCnt]->Is5xxx = (deviceProp.major == 12);

		int ptx_inv = GetTurboPTXSmInvCnt(deviceProp.multiProcessorCount, deviceProp.major, deviceProp.minor);
		bool cubin_ok = (cm == 89) || (cm == 120);
		int cubin_inv = cubin_ok ? (GpuKangs[GpuCnt]->Is5xxx ? (GpuKangs[GpuCnt]->mpCnt / 24) : (GpuKangs[GpuCnt]->mpCnt / 32)) : 0;
		if (cubin_ok && !cubin_inv)
			cubin_inv = 1;

		if (gEngineMode == ENGINE_CPP)
		{
			GpuKangs[GpuCnt]->sm_inv_cnt = 0;
			GpuKangs[GpuCnt]->UseTurboPTX = false;
			printf("GPU %d: C++ fallback kernel selected (-cpp).\r\n", i);
		}
		else if (gEngineMode == ENGINE_PTX)
		{
			if (ptx_inv > 0)
			{
				GpuKangs[GpuCnt]->sm_inv_cnt = ptx_inv;
				GpuKangs[GpuCnt]->UseTurboPTX = true;
				printf("GPU %d: Turbo-PTX kernel enabled (%d inv SMs, -ptx).\r\n", i, ptx_inv);
			}
			else
			{
				GpuKangs[GpuCnt]->sm_inv_cnt = 0;
				GpuKangs[GpuCnt]->UseTurboPTX = false;
				printf("GPU %d: Turbo-PTX unsupported on cap %d.%d, falling back to C++ kernel.\r\n", i, deviceProp.major, deviceProp.minor);
			}
		}
		else if (gEngineMode == ENGINE_CUBIN)
		{
			if (cubin_ok)
			{
				GpuKangs[GpuCnt]->sm_inv_cnt = cubin_inv;
				GpuKangs[GpuCnt]->UseTurboPTX = false;
				printf("GPU %d: prebuilt cubin turbo kernel enabled (%d inv SMs, -cubin).\r\n", i, cubin_inv);
			}
			else
			{
				GpuKangs[GpuCnt]->sm_inv_cnt = 0;
				GpuKangs[GpuCnt]->UseTurboPTX = false;
				printf("GPU %d: prebuilt cubin unsupported on cap %d.%d, falling back to C++ kernel.\r\n", i, deviceProp.major, deviceProp.minor);
			}
		}
		else // ENGINE_AUTO
		{
			if (cm == 120 && drv >= 13000)
			{
				if (ptx_inv > 0)
				{
					GpuKangs[GpuCnt]->sm_inv_cnt = ptx_inv;
					GpuKangs[GpuCnt]->UseTurboPTX = true;
					printf("GPU %d: Turbo-PTX kernel auto-enabled for SM 12.0 on CUDA %d.%d (%d inv SMs).\r\n",
					       i, drv / 1000, (drv % 100) / 10, ptx_inv);
				}
				else
				{
					GpuKangs[GpuCnt]->sm_inv_cnt = 0;
					GpuKangs[GpuCnt]->UseTurboPTX = false;
					printf("GPU %d: C++ fallback kernel enabled for SM 12.0.\r\n", i);
				}
			}
			else if (cubin_ok)
			{
				GpuKangs[GpuCnt]->sm_inv_cnt = cubin_inv;
				GpuKangs[GpuCnt]->UseTurboPTX = false;
				printf("GPU %d: turbo kernel is enabled!\r\n", i);
			}
			else
			{
				GpuKangs[GpuCnt]->sm_inv_cnt = 0;
				GpuKangs[GpuCnt]->UseTurboPTX = false;
				printf("GPU %d: use 3.x version of RCKangaroo to get better performance!\r\n", i);
			}
		}
		GpuCnt++;
	}
	printf("Total GPUs for work: %d\r\n", GpuCnt);
}
#ifdef _WIN32
u32 __stdcall kang_thr_proc(void* data)
{
	RCGpuKang* Kang = (RCGpuKang*)data;
	Kang->Execute();
	InterlockedDecrement(&ThrCnt);
	return 0;
}
#else
void* kang_thr_proc(void* data)
{
	RCGpuKang* Kang = (RCGpuKang*)data;
	Kang->Execute();
	__sync_fetch_and_sub(&ThrCnt, 1);
	return 0;
}
#endif
void AddPointsToList(u32* data, int pnt_cnt, u32 KangCnt, u64 ops_cnt, int JumperInd)
{
	(void)JumperInd;
	u32 tame0e_end, tame_end, wild1_end;
	GetHerdBounds(KangCnt, gHerdMode, tame0e_end, tame_end, wild1_end);
	for (int i = 0; i < pnt_cnt; i++) //convert KangInd to KangType
	{
		u32* p = data + (GPU_DP_SIZE / 4) * i;
		u32 KangInd = p[10];
		if (KangInd < tame_end)
			p[10] = TAME;
		else if (KangInd < wild1_end)
			p[10] = WILD;
		else
			p[10] = WILD3;

		//optional: restart kang after DP
		//GpuKangs[JumperInd]->ToRestartKangaroo((int)KangInd);
	}
	csAddPoints.Enter();
	if (PntIndex + pnt_cnt >= MAX_CNT_LIST)
	{
		csAddPoints.Leave();
		printf("DPs buffer overflow, some points lost, increase DP value!\r\n");
		return;
	}
	memcpy(pPntList + (size_t)GPU_DP_SIZE * PntIndex, data, (size_t)pnt_cnt * GPU_DP_SIZE);
	PntIndex += pnt_cnt;
	PntTotalOps += ops_cnt;
	csAddPoints.Leave();
}

static bool TryRecoverKey(EcPoint& pnt, EcInt num, int den)
{
	if (den == 0)
		return false;
	if (num.data[4] >> 63)
		num.Neg();
	u32 abs_den = (u32)(den < 0 ? -den : den);
	if (abs_den > 1)
	{
		if (num.DivU32(abs_den) != 0)
			return false;
	}
	if (num.IsZero())
		return false;
	EcInt sv = num;
	EcPoint P = ec.MultiplyG(num);
	if (P.IsEqual(pnt))
	{
		gPrivKey = sv;
		return true;
	}
	P.y.NegModP();
	if (P.IsEqual(pnt))
	{
		gPrivKey = sv;
		gPrivKey.Neg();
		return true;
	}
	return false;
}

bool Collision_SOTA(EcPoint& pnt, EcInt d1, int Type1, EcInt d2, int Type2)
{
	static const int CVAL[3] = {0, 1, 3};
	if (Type1 < 0 || Type1 > 2 || Type2 < 0 || Type2 > 2)
		return false;
	int c1 = CVAL[Type1];
	int c2 = CVAL[Type2];
	// Same-sign collision: d1 - c1*k = d2 - c2*k => (c1 - c2)*k = d1 - d2
	if (c1 != c2)
	{
		EcInt diff = d1;
		diff.Sub(d2);
		if (TryRecoverKey(pnt, diff, c1 - c2))
			return true;
	}
	// Opposite-sign collision: d1 - c1*k = -(d2 - c2*k) => (c1 + c2)*k = d1 + d2
	if (c1 + c2 > 0)
	{
		EcInt sum = d1;
		sum.Add(d2);
		if (TryRecoverKey(pnt, sum, c1 + c2))
			return true;
	}
	return false;
}

bool CheckNewPoints()
{
	csAddPoints.Enter();
	if (!PntIndex)
	{
		csAddPoints.Leave();
		return false;
	}

	// O(1) buffer swap under lock instead of copying megabytes while blocking GPU threads
	int cnt = PntIndex;
	u8* tmp_ptr = pPntList;
	pPntList = pPntList2;
	pPntList2 = tmp_ptr;
	PntIndex = 0;
	csAddPoints.Leave();

	const int PF_DIST1 = 32;
	const int PF_DIST2 = 16;
	int prime1 = (cnt < PF_DIST1) ? cnt : PF_DIST1;
	for (int j = 0; j < prime1; j++)
		db.PrefetchBucket(pPntList2 + (size_t)j * GPU_DP_SIZE);
	int prime2 = (cnt < PF_DIST2) ? cnt : PF_DIST2;
	for (int j = 0; j < prime2; j++)
		db.PrefetchBucketData(pPntList2 + (size_t)j * GPU_DP_SIZE);

	for (int i = 0; i < cnt; i++)
	{
		if (i + PF_DIST1 < cnt)
			db.PrefetchBucket(pPntList2 + (size_t)(i + PF_DIST1) * GPU_DP_SIZE);
		if (i + PF_DIST2 < cnt)
			db.PrefetchBucketData(pPntList2 + (size_t)(i + PF_DIST2) * GPU_DP_SIZE);

		DBRec nrec;
		u8* p = pPntList2 + (size_t)i * GPU_DP_SIZE;
		memcpy(nrec.x, p, 12);
		memcpy(nrec.d, p + 16, 22);
		nrec.type = gGenMode ? (u8)1 : p[40]; // in gGenMode, byte [31] stores O(M)-RAM Heavy-Tree weight (1..255)

		u8* pref_raw = db.FindOrAddDataBlock((u8*)&nrec);
		if (gGenMode)
		{
			if (pref_raw && pref_raw[31] < 255)
				pref_raw[31]++;
			continue;
		}
		if (pref_raw)
		{
			//in db we dont store first 3 bytes so restore them
			DBRec tmp_pref;
			memcpy(&tmp_pref, &nrec, 3);
			memcpy(((u8*)&tmp_pref) + 3, pref_raw, sizeof(DBRec) - 3);
			DBRec* pref = &tmp_pref;

			if (pref->type == nrec.type)
			{
				if (pref->type == TAME)
					continue;

				//same wild herd (WILD-WILD or WILD3-WILD3): skip same-sign merges (d1 == d2)
				u64 pd0, nd0;
				memcpy(&pd0, pref->d, 8);
				memcpy(&nd0, nrec.d, 8);
				if (pd0 == nd0)
					continue;
			}

			EcInt d1, d2;
			memcpy(d1.data, pref->d, sizeof(pref->d));
			if (pref->d[21] & 0x80)
				memset(((u8*)d1.data) + 22, 0xFF, 18);
			memcpy(d2.data, nrec.d, sizeof(nrec.d));
			if (nrec.d[21] & 0x80)
				memset(((u8*)d2.data) + 22, 0xFF, 18);

			bool res = Collision_SOTA(gPntToSolve, d1, pref->type, d2, nrec.type);
			if (!res)
			{
				printf("Collision Error\r\n");
				gTotalErrors++;
				continue;
			}
			gSolved = true;
			break;
		}
	}
	return true;
}

void ShowStats(u64 tm_start, double exp_ops, double dp_val)
{
#ifdef DEBUG_MODE
	for (int i = 0; i <= MD_LEN; i++)
	{
		u64 val = 0;
		for (int j = 0; j < GpuCnt; j++)
		{
			val += GpuKangs[j]->dbg[i];
		}
		if (val)
			printf("Loop size %d: %llu\r\n", i, val);
	}
#endif

	int speed = GpuKangs[0]->GetStatsSpeed();
	for (int i = 1; i < GpuCnt; i++)
		speed += GpuKangs[i]->GetStatsSpeed();

	u64 est_dps_cnt = (u64)(exp_ops / dp_val);
	u64 exp_sec = 0xFFFFFFFFFFFFFFFFull;
	if (speed)
		exp_sec = (u64)((exp_ops / 1000000) / speed); //in sec
	u64 exp_days = exp_sec / (3600 * 24);
	int exp_hours = (int)(exp_sec - exp_days * (3600 * 24)) / 3600;
	int exp_min = (int)(exp_sec - exp_days * (3600 * 24) - exp_hours * 3600) / 60;

	u64 sec = (GetTickCount64() - tm_start) / 1000;
	u64 days = sec / (3600 * 24);
	int hours = (int)(sec - days * (3600 * 24)) / 3600;
	int min = (int)(sec - days * (3600 * 24) - hours * 3600) / 60;
	 
	printf("%sSpeed: %d MKeys/s, Err: %d, DPs: %lluK/%lluK, Time: %llud:%02dh:%02dm/%llud:%02dh:%02dm\r\n", gGenMode ? "GEN: " : (IsBench ? "BENCH: " : "MAIN: "), speed, gTotalErrors, db.GetBlockCnt()/1000, est_dps_cnt/1000, days, hours, min, exp_days, exp_hours, exp_min);
}

static int CalcGoldilocksJ2Bit(int Range, u64 total_kangs)
{
	double log2M = std::log2((double)(total_kangs ? total_kangs : 1ull));
	int goldilocks = (int)std::floor(0.75 * (double)Range + 0.5 * log2M - 7.0);
	int j2_bit = std::max(Range / 2 + 6, goldilocks);
	if (Range > 10 && j2_bit > Range - 10)
		j2_bit = Range - 10;
	if (j2_bit < 1)
		j2_bit = 1;
	return j2_bit;
}

bool SolvePoint(EcPoint PntToSolve, int Range, int DP, EcInt* pk_res)
{
	if ((Range < 32) || (Range > 180))
	{
		printf("Unsupported Range value (%d)!\r\n", Range);
		return false;
	}
	if ((DP < 14) || (DP > 32)) 
	{
		printf("Unsupported DP value (%d)!\r\n", DP);
		return false;
	}

	u64 total_kangs = (u64)GpuKangs[0]->CalcKangCnt();
	for (int i = 1; i < GpuCnt; i++)
		total_kangs += (u64)GpuKangs[i]->CalcKangCnt();

	bool tames_loaded = false;
	int loaded_j2_bit = 0;
	u8 loaded_tames_ver = 0;
	if (!gGenMode && gTamesFileName[0])
	{
		printf("load tames...\r\n");
		if (db.LoadFromFile(gTamesFileName))
		{
			printf("tames loaded (%llu DPs)\r\n", db.GetBlockCnt());
			if (db.Header[0] != (u8)Range)
			{
				printf("loaded tames have different range (%u vs %d), they cannot be used, clear\r\n", (u32)db.Header[0], Range);
				db.Clear();
			}
			else
			{
				tames_loaded = true;
				loaded_tames_ver = db.Header[1];
				loaded_j2_bit = (loaded_tames_ver >= 2 && db.Header[2] > 0) ? (int)db.Header[2] : 0;
			}
		}
		else
			printf("tames loading failed\r\n");
	}

	if (gGenMode)
		gHerdMode = HERD_TAMES_GEN;
	else if (tames_loaded)
		gHerdMode = HERD_TAMES_SOLVE;
	else if (gSota2Mode || gUseTames) // if gUseTames was set, caller added x32 shift -> stay in SOTA2 if load failed
		gHerdMode = HERD_SOTA2;
	else
		gHerdMode = HERD_MOD12;

	printf("\r\nSolving point: Range %d bits, DP %d, start...\r\n", Range, DP);
	double base_K = (gHerdMode == HERD_MOD12) ? 1.026 : 1.15;
	double ops = base_K * pow(2.0, Range / 2.0);
	double dp_val = (double)(1ull << DP);
	double path_single_kang = ops / (double)total_kangs;
	double DPs_per_kang = path_single_kang / dp_val;
	printf("Estimated DPs per kangaroo (ideal): %.2f.%s\r\n", DPs_per_kang, (DPs_per_kang < 5) ? " DP overhead is big, use less DP value if possible!" : "");

	if (DPs_per_kang < 0.001)
		DPs_per_kang = 0.001;
	double K = base_K + (0.07 + 0.76 / sqrt(DPs_per_kang)) / (1 + 0.30 * DPs_per_kang); //real K with DP overhead. Empirical formula.
	printf("Estimated K with DP overhead: %.2f (DP overhead is about %d%%)\r\n", K, int(0.5 + 100 * (K / base_K - 1.0)) );
	ops = K * pow(2.0, Range / 2.0);

	double ram = (32 + 4 + 4) * ops / dp_val; //+4 for grow allocation and memory fragmentation
	ram += sizeof(TListRec) * 256 * 256 * 256; //3byte-prefix table
	ram /= (1024 * 1024 * 1024); //GB
	const char* mode_label = (gHerdMode == HERD_MOD12) ? "Balanced Mod-12 (c=0,1,3)" :
	                         (gHerdMode == HERD_TAMES_GEN) ? "Tames Gen (100% TAME)" :
	                         (gHerdMode == HERD_TAMES_SOLVE) ? "Tames Solve (100% WILD)" : "SOTA v2 (legacy)";
	printf("%s method, estimated ops: 2^%.3f, RAM for DPs: %.3f GB.\r\n", mode_label, log2(ops), ram);
	gIsOpsLimit = false;
	double MaxTotalOps = 0.0;
	if (gMax > 0)
	{
		MaxTotalOps = gMax * ops;
		double ram_max = (32 + 4 + 4) * MaxTotalOps / dp_val; //+4 for grow allocation and memory fragmentation
		ram_max += sizeof(TListRec) * 256 * 256 * 256; //3byte-prefix table
		ram_max /= (1024 * 1024 * 1024); //GB
		printf("Max allowed number of ops: 2^%.3f, max RAM for DPs: %.3f GB\r\n", log2(MaxTotalOps), ram_max);
	}

	int j2_bit;
	int j3_bit;
	bool legacy_j2 = gSota2Mode || (tames_loaded && loaded_tames_ver == 0);
	if (tames_loaded && loaded_j2_bit > 0)
	{
		j2_bit = loaded_j2_bit;
		j3_bit = std::max(Range / 2 + 4, j2_bit - 2);
	}
	else if (legacy_j2)
	{
		j2_bit = (Range > 10) ? (Range - 10) : 1;
		j3_bit = (Range > 12) ? (Range - 12) : 1;
	}
	else
	{
		j2_bit = CalcGoldilocksJ2Bit(Range, total_kangs);
		j3_bit = std::max(Range / 2 + 4, j2_bit - 2);
	}
	u32 jump_mod = (gHerdMode == HERD_MOD12) ? 12u : 2u;
	printf("Jump config: q=%u, J1=2^%d, J2=2^%d, J3=2^%d\r\n", jump_mod, Range / 2 + 3, j2_bit, j3_bit);

	SetRndSeed(0); //use same seed to make tames from file compatible
	PntTotalOps = 0;
	PntIndex = 0;
//prepare jumps
	auto RoundJumpMod = [jump_mod](EcInt& dist) {
		if (jump_mod == 2u)
		{
			dist.data[0] &= 0xFFFFFFFFFFFFFFFEull;
		}
		else
		{
			u32 rem = dist.ModU32(jump_mod);
			if (rem)
			{
				EcInt r;
				r.Set(rem);
				dist.Sub(r);
			}
		}
		if (dist.IsZero())
			dist.Set(jump_mod);
	};

	EcInt minjump, t;
	minjump.Set(1);
	minjump.ShiftLeft(Range / 2 + 3);
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps1[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps1[i].dist.Add(t);
		RoundJumpMod(EcJumps1[i].dist);
		EcJumps1[i].p = ec.MultiplyG(EcJumps1[i].dist);
	}

	minjump.Set(1);
	minjump.ShiftLeft(j2_bit);
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps2[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps2[i].dist.Add(t);
		RoundJumpMod(EcJumps2[i].dist);
		EcJumps2[i].p = ec.MultiplyG(EcJumps2[i].dist);
	}

	minjump.Set(1);
	minjump.ShiftLeft(j3_bit);
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps3[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps3[i].dist.Add(t);
		RoundJumpMod(EcJumps3[i].dist);
		EcJumps3[i].p = ec.MultiplyG(EcJumps3[i].dist);
	}
	SetRndSeed(GetTickCount64());

	Int_HalfRange.Set(1);
	Int_HalfRange.ShiftLeft(Range - 1);
	Pnt_HalfRange = ec.MultiplyG(Int_HalfRange);
	Pnt_NegHalfRange = Pnt_HalfRange;
	Pnt_NegHalfRange.y.NegModP();
	gPntToSolve = PntToSolve;

//prepare GPUs
	for (int i = 0; i < GpuCnt; i++)
	{
		GpuKangs[i]->HerdModeVal = gHerdMode;
		if (!GpuKangs[i]->Prepare(PntToSolve, Range, DP, EcJumps1, EcJumps2, EcJumps3))
		{
			GpuKangs[i]->Failed = true;
			printf("GPU %d Prepare failed\r\n", GpuKangs[i]->CudaIndex);
		}
	}

	u64 tm0 = GetTickCount64();
	printf("GPUs started...\r\n");

#ifdef _WIN32
	HANDLE thr_handles[MAX_GPU_CNT];
	u32 ThreadID;
#else
	pthread_t thr_handles[MAX_GPU_CNT];
#endif

	gSolved = false;
	ThrCnt = GpuCnt;
	for (int i = 0; i < GpuCnt; i++)
	{
#ifdef _WIN32
		thr_handles[i] = (HANDLE)_beginthreadex(NULL, 0, kang_thr_proc, (void*)GpuKangs[i], 0, &ThreadID);
#else
		pthread_create(&thr_handles[i], NULL, kang_thr_proc, (void*)GpuKangs[i]);
#endif
	}

	u64 tm_stats = GetTickCount64();
	while (!gSolved)
	{
		if (!CheckNewPoints())
			Sleep(1);
		if (GetTickCount64() - tm_stats > 10 * 1000)
		{
			ShowStats(tm0, ops, dp_val);
			tm_stats = GetTickCount64();
		}

		if ((MaxTotalOps > 0.0) && (PntTotalOps > MaxTotalOps))
		{
			gIsOpsLimit = true;
			printf("Operations limit reached\r\n");
			break;
		}
	}

	printf("Stopping work ...\r\n");
	for (int i = 0; i < GpuCnt; i++)
		GpuKangs[i]->Stop();
	while (ThrCnt)
		Sleep(10);
	for (int i = 0; i < GpuCnt; i++)
	{
#ifdef _WIN32
		CloseHandle(thr_handles[i]);
#else
		pthread_join(thr_handles[i], NULL);
#endif
	}

	if (gIsOpsLimit)
	{
		if (gGenMode)
		{
			printf("saving tames...\r\n");
			memset(db.Header, 0, sizeof(db.Header));
			db.Header[0] = (u8)Range;
			db.Header[1] = 2; // v2: 100%-tame Goldilocks format
			db.Header[2] = (u8)j2_bit;
			db.Header[3] = (u8)DP;
			u64 max_blocks = (gTameCapMB > 0.0) ? (u64)((gTameCapMB * 1024.0 * 1024.0) / 32.0) : 0ull;
			u64 saved = 0, merged = 0;
			u32 max_w = 0;
			if (db.SaveTamesToFile(gTamesFileName, max_blocks, &saved, &merged, &max_w))
				printf("tames saved (%llu/%llu DPs, merged hits: %llu, max Heavy-Tree weight: %u)\r\n",
				       saved, db.GetBlockCnt(), merged, max_w);
			else
				printf("tames saving failed\r\n");
		}
		db.Clear();
		return false;
	}

	K = (double)PntTotalOps / pow(2.0, Range / 2.0);
	printf("Point solved, K: %.3f (with DP and GPU overheads)\r\n\r\n", K);
	db.Clear();
	*pk_res = gPrivKey;
	return true;
}

bool ParseCommandLine(int argc, char* argv[])
{
	int ci = 1;
	while (ci < argc)
	{
		char* argument = argv[ci];
		ci++;
		if (strcmp(argument, "-gpu") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -gpu option\r\n");
				return false;
			}
			char* gpus = argv[ci];
			ci++;
			memset(gGPUs_Mask, 0, sizeof(gGPUs_Mask));
			for (int i = 0; i < (int)strlen(gpus); i++)
			{
				if ((gpus[i] < '0') || (gpus[i] > '9'))
				{
					printf("error: invalid value for -gpu option\r\n");
					return false;
				}
				gGPUs_Mask[gpus[i] - '0'] = 1;
			}
		}
		else
		if (strcmp(argument, "-dp") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -dp option\r\n");
				return false;
			}
			int val = atoi(argv[ci]);
			ci++;
			if ((val < 14) || (val > 60))
			{
				printf("error: invalid value for -dp option\r\n");
				return false;
			}
			gDP = val;
		}
		else
		if (strcmp(argument, "-range") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -range option\r\n");
				return false;
			}
			int val = atoi(argv[ci]);
			ci++;
			if ((val < 32) || (val > 170))
			{
				printf("error: invalid value for -range option\r\n");
				return false;
			}
			gRange = val;
		}
		else
		if (strcmp(argument, "-start") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -start option\r\n");
				return false;
			}
			if (!gStart.SetHexStr(argv[ci]))
			{
				printf("error: invalid value for -start option\r\n");
				return false;
			}
			ci++;
			gStartSet = true;
		}
		else
		if (strcmp(argument, "-pubkey") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -pubkey option\r\n");
				return false;
			}
			if (!gPubKey.SetHexStr(argv[ci]))
			{
				printf("error: invalid value for -pubkey option\r\n");
				return false;
			}
			ci++;
		}
		else
		if (strcmp(argument, "-tames") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -tames option\r\n");
				return false;
			}
			strncpy(gTamesFileName, argv[ci], sizeof(gTamesFileName) - 1);
			gTamesFileName[sizeof(gTamesFileName) - 1] = 0;
			ci++;
		}
		else
		if (strcmp(argument, "-max") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -max option\r\n");
				return false;
			}
			double val = atof(argv[ci]);
			ci++;
			if (val < 0.001)
			{
				printf("error: invalid value for -max option\r\n");
				return false;
			}
			gMax = val;
		}
		else
		if (strcmp(argument, "-tcap") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -tcap option\r\n");
				return false;
			}
			double val = atof(argv[ci]);
			ci++;
			if (val <= 0.0)
			{
				printf("error: invalid value for -tcap option\r\n");
				return false;
			}
			gTameCapMB = val;
		}
		else
		if (strcmp(argument, "-ptx") == 0)
		{
			gEngineMode = ENGINE_PTX;
		}
		else
		if (strcmp(argument, "-cpp") == 0)
		{
			gEngineMode = ENGINE_CPP;
		}
		else
		if (strcmp(argument, "-cubin") == 0)
		{
			gEngineMode = ENGINE_CUBIN;
		}
		else
		if (strcmp(argument, "-sota2") == 0)
		{
			gSota2Mode = true;
		}
		else
		{
			printf("error: unknown option %s\r\n", argument);
			return false;
		}
	}
	if (!gPubKey.x.IsZero())
		if (!gStartSet || !gRange || !gDP)
		{
			printf("error: you must also specify -dp, -range and -start options\r\n");
			return false;
		}
	if (gTamesFileName[0] && !IsFileExist(gTamesFileName))
	{
		if (gMax == 0.0)
		{
			printf("error: you must also specify -max option to generate tames\r\n");
			return false;
		}
		gGenMode = true;
	}
	return true;
}

int main(int argc, char* argv[])
{
#ifdef _DEBUG	
	_CrtSetDbgFlag(_CRTDBG_ALLOC_MEM_DF | _CRTDBG_LEAK_CHECK_DF);
#endif

	printf("********************************************************************************\r\n");
	printf("*                  RCKangaroo v4.0 (c) 2024-2026 RetiredCoder                  *\r\n");
	printf("********************************************************************************\r\n\r\n");

	printf("This software is free and open-source: https://github.com/RetiredC\r\n");
	printf("It demonstrates fast GPU implementation of SOTA v2 / Mod-12 Kangaroo method for solving ECDLP\r\n");
	printf("This version is optimized for 4xxx and 5xxx cards, for older cards use previous versions for best performance!\r\n");
#ifdef _WIN32
	printf("Windows version\r\n");
#else
	printf("Linux version\r\n");
#endif

#ifdef DEBUG_MODE
	printf("DEBUG MODE\r\n\r\n");
#endif

	InitEc();
	SetRndSeed(GetTickCount64());
	gDP = 0;
	gRange = 0;
	gStartSet = false;
	gTamesFileName[0] = 0;
	gMax = 0.0;
	gGenMode = false;
	gUseTames = false;
	gSota2Mode = false;
	gTameCapMB = 0.0;
	gEngineMode = ENGINE_AUTO;
	gHerdMode = HERD_MOD12;
	gIsOpsLimit = false;
	memset(gGPUs_Mask, 1, sizeof(gGPUs_Mask));
	if (!ParseCommandLine(argc, argv))
		return 0;

	gUseTames = (!gGenMode && gTamesFileName[0] != 0);

	InitGpus();

	if (!GpuCnt)
	{
		printf("No supported GPUs detected, exit\r\n");
		return 0;
	}

	pPntList = (u8*)malloc(MAX_CNT_LIST * GPU_DP_SIZE);
	pPntList2 = (u8*)malloc(MAX_CNT_LIST * GPU_DP_SIZE);
	TotalOps = 0;
	TotalSolved = 0;
	gTotalErrors = 0;
	IsBench = gPubKey.x.IsZero();
	const bool use_x32 = (gSota2Mode || gGenMode || gUseTames);

	if (!IsBench && !gGenMode)
	{
		printf("\r\nMAIN MODE\r\n\r\n");
		EcPoint PntToSolve, PntOfs;
		EcInt pk_found;

		PntToSolve = gPubKey;
		if (!gStart.IsZero())
		{
			PntOfs = ec.MultiplyG(gStart);
			PntOfs.y.NegModP();
			PntToSolve = ec.AddPoints(PntToSolve, PntOfs);
		}
		if (use_x32)
		{
			x32.Set(1);
			x32.ShiftLeft(gRange - 5);
			Pntx32 = ec.MultiplyG(x32);
			PntToSolve = ec.AddPoints(PntToSolve, Pntx32); //for smooth edges
		}

		char sx[100], sy[100];
		gPubKey.x.GetHexStr(sx);
		gPubKey.y.GetHexStr(sy);
		printf("Solving public key\r\nX: %s\r\nY: %s\r\n", sx, sy);
		gStart.GetHexStr(sx);
		printf("Offset: %s\r\n", sx);

		if (!SolvePoint(PntToSolve, gRange, gDP, &pk_found))
		{
			if (!gIsOpsLimit)
				printf("FATAL ERROR: SolvePoint failed\r\n");
			goto label_end;
		}
		pk_found.AddModP(gStart);
		if (use_x32)
			pk_found.Sub(x32);
		EcPoint tmp = ec.MultiplyG(pk_found);
		if (!tmp.IsEqual(gPubKey))
		{
			printf("FATAL ERROR: SolvePoint found incorrect key\r\n");
			goto label_end;
		}
		//happy end
		char s[100];
		pk_found.GetHexStr(s);
		printf("\r\nPRIVATE KEY: %s\r\n\r\n", s);
		FILE* fp = fopen("RESULTS.TXT", "a");
		if (fp)
		{
			fprintf(fp, "PRIVATE KEY: %s\n", s);
			fclose(fp);
		}
		else //we cannot save the key, show error and wait forever so the key is displayed
		{
			printf("WARNING: Cannot save the key to RESULTS.TXT!\r\n");
			while (1)
				Sleep(100);
		}
	}
	else
	{
		if (gGenMode)
			printf("\r\nTAMES GENERATION MODE\r\n");
		else
			printf("\r\nBENCHMARK MODE\r\n");

		//solve points, show K
		while (1)
		{
			EcInt pk, pk_found;
			EcPoint PntToSolve;

			if (!gRange)
				gRange = 78;
			if (!gDP)
				gDP = 16;

			x32.Set(1);
			x32.ShiftLeft(gRange - 5);
			//generate random pk
			pk.RndBits(gRange);
			if (pk.IsZero())
				pk.Set(1);
			if (use_x32)
				pk.Add(x32); //for smooth edges
			PntToSolve = ec.MultiplyG(pk);

			if (!SolvePoint(PntToSolve, gRange, gDP, &pk_found))
			{
				if (!gIsOpsLimit)
					printf("FATAL ERROR: SolvePoint failed\r\n");
				break;
			}
			if (use_x32)
			{
				pk.Sub(x32); //restore
				pk_found.Sub(x32);
			}
			if (!pk_found.IsEqual(pk))
			{
				printf("FATAL ERROR: Found key is wrong!\r\n");
				break;
			}
			TotalOps += PntTotalOps;
			TotalSolved++;
			u64 ops_per_pnt = TotalOps / TotalSolved;
			double K = (double)ops_per_pnt / pow(2.0, gRange / 2.0);
			printf("Points solved: %d, average K: %.3f (with DP and GPU overheads)\r\n", TotalSolved, K);
			//if (TotalSolved >= 100) break; //dbg
		}
	}
label_end:
	for (int i = 0; i < GpuCnt; i++)
		delete GpuKangs[i];
	DeInitEc();
	free(pPntList2);
	free(pPntList);
}

